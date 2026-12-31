"""`X-Treg-Topup-Link` on `/call/`: a caller who may top the team up can ask a balance refusal to
carry a Stripe Checkout link for one fixed pack. The link is an offer, never credit.

No network: `billing._sdk` is the single funnel every Stripe SDK call goes through.
"""
from __future__ import annotations

import time
from datetime import datetime

import pytest
from httpx import AsyncClient
from sqlmodel import select
from test_billing import WHSEC, _deliver, _member

from treg import audit
from treg.application import billing
from treg.config import get_settings
from treg.domain import money as ledger
from treg.infra.db import session_maker
from treg.models import CallRecord, EndUser

EP = "tikhub.tiktok.video.comments"   # $0.001 per call on treg's key
CALL = f"/call/{EP}?aweme_id=7"
URL = "https://checkout.stripe.com/c/pay/cs_402"
LINK_FIELDS = {"checkout_url", "checkout_amount_usd", "checkout_expires_at"}


@pytest.fixture
def stripe_calls(monkeypatch) -> list[tuple[str, dict]]:
    calls: list[tuple[str, dict]] = []

    async def fake_sdk(fn, /, **kw):
        calls.append((str(fn), kw))
        return {"id": "cus_402"} if "Customer" in str(fn) else {"id": "cs_402", "url": URL}

    monkeypatch.setattr(billing, "_sdk", fake_sdk)
    return calls


@pytest.fixture
async def broke(clients: AsyncClient, monkeypatch) -> int:
    """A team whose whole balance is held, on a deployment that sells top-ups."""
    monkeypatch.setenv("TREG_PLATFORM_KEY_TIKHUB", "PLATFORM-TIKHUB-KEY")
    monkeypatch.setenv("TREG_PLATFORM_PROVIDERS", "tikhub")
    monkeypatch.setenv("TREG_STRIPE_SECRET_KEY", "sk_test_suite")
    monkeypatch.setenv("TREG_STRIPE_WEBHOOK_SECRET", WHSEC)
    get_settings.cache_clear()
    org_id = (await clients.get("/orgs")).json()[0]["org_id"]
    async with session_maker() as db:
        await ledger.reserve(db, org_id, "drain", 1_000_000)
    yield org_id
    get_settings.cache_clear()


async def _refused(clients: AsyncClient, link: str | None = None, **headers: str) -> dict:
    if link is not None:
        headers["X-Treg-Topup-Link"] = link
    r = await clients.get(CALL, headers=headers)
    assert r.status_code == 402, r.text
    assert r.headers["X-Treg-Error-Code"] == "insufficient_balance" and "Retry-After" in r.headers
    detail = r.json()["detail"]
    assert detail["error"] == "insufficient_balance" and detail["topup_url"] == "/app#billing"
    return detail


@pytest.mark.parametrize("link", [None, "", "false", "0"])
async def test_no_link_unless_asked_for(clients, broke, stripe_calls, link):
    assert not LINK_FIELDS & set(await _refused(clients, link))
    assert stripe_calls == []


@pytest.mark.parametrize("link", ["true", "1"])
async def test_an_admin_who_asks_gets_a_short_lived_link(clients, broke, stripe_calls, link):
    plain = await _refused(clients)
    before = int(time.time())
    detail = await _refused(clients, link)
    after = int(time.time())

    assert set(detail) - set(plain) == LINK_FIELDS, "nothing else about the session is returned"
    assert {k: v for k, v in detail.items() if k not in LINK_FIELDS} == plain
    assert detail["checkout_url"] == URL
    assert detail["checkout_amount_usd"] == 10 and 10 in get_settings().topup_presets

    (session,) = [kw for name, kw in stripe_calls if "Session" in name]
    assert before + 1800 <= session["expires_at"] <= after + 1800
    expires = datetime.fromisoformat(detail["checkout_expires_at"])
    assert expires.utcoffset().total_seconds() == 0 and expires.timestamp() == session["expires_at"]
    assert session["line_items"][0]["price_data"]["unit_amount"] == 1_000
    assert session["metadata"]["checkout_source"] == "402_topup_link"


async def test_an_exact_preset_is_used_as_asked(clients, broke, stripe_calls):
    assert (await _refused(clients, "50"))["checkout_amount_usd"] == 50
    (session,) = [kw for name, kw in stripe_calls if "Session" in name]
    assert session["line_items"][0]["price_data"]["unit_amount"] == 5_000


@pytest.mark.parametrize("link", ["37", "50.0", "-10", "100000", "lots"])
async def test_anything_but_a_preset_makes_no_link(clients, broke, stripe_calls, link):
    assert not LINK_FIELDS & set(await _refused(clients, link))
    assert stripe_calls == []


@pytest.mark.parametrize("shortfall_usd, pack", [(0.001, 10), (10, 10), (10.5, 50), (150, 200), (900, 200)])
def test_a_plain_yes_takes_the_smallest_pack_that_covers_the_shortfall(shortfall_usd, pack):
    assert billing.topup_link_pack("true", round(shortfall_usd * 1_000_000)) == pack


def test_the_default_top_up_is_the_least_a_plain_yes_offers(monkeypatch):
    monkeypatch.setattr(get_settings(), "topup_default_usd", 40)
    assert billing.topup_link_pack("true", 1_000) == 50
    monkeypatch.setattr(get_settings(), "topup_presets", [])
    assert billing.topup_link_pack("true", 1_000) is None


@pytest.mark.parametrize("role, linked", [("viewer", False), ("member", False), ("admin", True)])
async def test_only_a_role_that_may_top_up_gets_a_link(clients, broke, stripe_calls, role, linked):
    token = await _member(clients, broke, clients.headers["X-Treg-Token"], f"{role}@superdesign.dev", role)
    detail = await _refused(clients, "true", **{"X-Treg-Token": token})
    assert ("checkout_url" in detail) is linked
    assert bool(stripe_calls) is linked


async def test_a_call_for_an_end_user_gets_no_link(clients, broke, stripe_calls):
    """The end user's own agent reads this refusal, whatever role the builder's token has."""
    async with session_maker() as db:
        db.add(EndUser(org_id=broke, external_id="u-1"))
        await db.commit()
    assert not LINK_FIELDS & set(await _refused(clients, "true", **{"X-Treg-End-User": "u-1"}))
    assert stripe_calls == []


async def test_no_link_where_top_ups_are_not_sold(clients, broke, stripe_calls, monkeypatch):
    monkeypatch.setattr(get_settings(), "stripe_secret_key", "")
    assert not LINK_FIELDS & set(await _refused(clients, "true"))
    assert stripe_calls == []


async def test_a_stripe_failure_leaves_the_plain_refusal(clients, broke, monkeypatch, caplog):
    async def down(fn, /, **kw):
        raise RuntimeError("stripe is down")

    plain = await _refused(clients)
    monkeypatch.setattr(billing, "_sdk", down)
    with caplog.at_level("WARNING"):
        assert await _refused(clients, "true") == plain
    assert "no top-up link on a balance refusal" in caplog.text


async def test_the_link_stays_out_of_the_call_record(clients, broke, stripe_calls):
    """Members read call records; only the caller who asked may have the payment page."""
    await _refused(clients, "true")
    await audit.drain()
    async with session_maker() as db:
        (row,) = (await db.execute(select(CallRecord))).scalars().all()
    assert row.status_code == 402 and row.refused_by == "balance"
    assert "insufficient_balance" in row.error_response and "checkout" not in row.error_response


async def test_only_the_webhook_credits_the_pack(clients, broke, stripe_calls):
    async def balance() -> int:
        return (await clients.get(f"/orgs/{broke}/balance")).json()["balance_micro"]

    before = await balance()
    assert (await _refused(clients, "true"))["checkout_url"] == URL
    assert await balance() == before
    await _refused(clients)

    (session,) = [kw for name, kw in stripe_calls if "Session" in name]
    paid = await _deliver(clients, {"id": "evt_402", "type": "payment_intent.succeeded", "data": {"object": {
        "id": "pi_402", "object": "payment_intent", "amount": 1_000, "amount_received": 1_000,
        "currency": "usd", "status": "succeeded", "payment_method": "pm_card_visa",
        "metadata": session["payment_intent_data"]["metadata"]}}})
    assert paid.json()["credited"] is True
    assert await balance() == before + 10_000_000
    assert (await clients.get(CALL)).status_code == 200
