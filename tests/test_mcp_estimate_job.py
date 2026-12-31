"""The `estimate_job` MCP tool: a read-only quote of a planned job against the team's balance."""
from __future__ import annotations

import pytest
from sqlmodel import select

from test_mcp import _call_tool, _rpc, mcp_session
from treg import mcp
from treg.config import get_settings
from treg.domain.catalog import store as catalog_store
from treg.infra.db import session_maker
from treg.models import Org
from treg.routers import call as call_router

FIXED = "hunter.people.email.find"
RANGED = "adyntel.google.ads.transparency"


def _unit_usd(endpoint_id: str) -> float:
    cat = catalog_store.load()
    ep = cat.by_id[endpoint_id]
    return cat.advertised_usd(cat.cost_view(ep.get("cost"), ep.get("provider")))


def _micro(usd: float, calls: int) -> int:
    return round(usd * calls * 1_000_000)


@pytest.fixture
def platform_keys(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "platform_providers", "hunter,adyntel")
    monkeypatch.setattr(settings, "platform_key_hunter", "test-key")
    monkeypatch.setattr(settings, "platform_key_adyntel", "test-key")


async def _set_balance(clients, micro: int) -> None:
    org_id = (await clients.get("/orgs")).json()[0]["org_id"]
    async with session_maker() as db:
        org = (await db.execute(select(Org).where(Org.id == org_id))).scalar_one()
        org.balance_micro = micro
        db.add(org)
        await db.commit()


async def _estimate(clients, items: list[dict]) -> dict:
    token = clients.headers["X-Treg-Token"]
    async with mcp_session(clients) as c:
        return await _call_tool(c, "estimate_job", {"items": items}, token)


def _access(monkeypatch, answer=None, *, fail: bool = False) -> None:
    async def fake(endpoint_ids, caller, reader, db, callers, *, offers):
        if fail:
            raise RuntimeError("access store down")
        return answer

    monkeypatch.setattr(call_router, "endpoints_access", fake)


async def test_fixed_price_rows_total_and_cover_the_balance(clients, platform_keys):
    price = _micro(_unit_usd(FIXED), 10)
    await _set_balance(clients, price + 5)
    out = await _estimate(clients, [{"endpoint_id": FIXED, "planned_calls": 10}])
    row, = out["items"]
    assert row["pricing_kind"] == "fixed" and row["planned_calls"] == 10
    assert row["usd_per_call"] == _unit_usd(FIXED)
    assert row["subtotal_micro"] == row["subtotal_min_micro"] == row["subtotal_max_micro"] == price
    assert row["runnable"] is True and row["charged_to_balance"] is True and row["own_key"] is False
    totals = out["totals"]
    assert totals["estimate_micro"] == totals["min_micro"] == totals["max_micro"] == price
    assert totals["complete"] is True and totals["unknown_endpoints"] == []
    assert out["balance_micro"] == price + 5 and out["holds_micro"] == 0
    assert out["covers"] is True and out["covers_max"] is True
    assert out["shortfall_micro"] == 0 and out["shortfall_usd"] == 0
    assert "reserves nothing" in out["covers_note"]


async def test_a_short_balance_reports_the_shortfall_and_reserves_nothing(clients, platform_keys):
    price = _micro(_unit_usd(FIXED), 40)
    token = clients.headers["X-Treg-Token"]
    await _set_balance(clients, 1_000)
    out = await _estimate(clients, [{"endpoint_id": FIXED, "planned_calls": 40}])
    assert out["covers"] is False and out["covers_max"] is False
    assert out["shortfall_micro"] == price - 1_000
    assert out["shortfall_usd"] == round((price - 1_000) / 1_000_000, 6)
    async with mcp_session(clients) as c:
        after = await _call_tool(c, "balance", {}, token)
    assert after["balance_micro"] == 1_000 and after["holds_micro"] == 0


async def test_a_price_range_gives_min_and_max_and_says_when_only_the_estimate_is_covered(clients, platform_keys):
    cat = catalog_store.load()
    ep = cat.by_id[RANGED]
    low, high = mcp._search_usd_range(ep, cat.cost_view(ep.get("cost"), ep.get("provider")))
    await _set_balance(clients, _micro(low, 4))
    out = await _estimate(clients, [{"endpoint_id": RANGED, "planned_calls": 4}])
    row, = out["items"]
    assert row["pricing_kind"] == "variable" and row["usd_range"] == [low, high]
    assert row["subtotal_min_micro"] == _micro(low, 4) and row["subtotal_max_micro"] == _micro(high, 4)
    assert row["subtotal_micro"] == _micro(_unit_usd(RANGED), 4)
    totals = out["totals"]
    assert totals["variable_endpoints"] == [RANGED] and totals["max_micro"] == _micro(high, 4)
    assert out["covers"] is True and out["covers_max"] is False
    assert "not the upper bound" in out["covers_note"]


def test_a_variable_price_without_a_bound_has_no_max():
    cat = catalog_store.load()
    ep = {"id": "x.metered", "provider": "x", "cost": {"type": "per_result", "value": 0.002, "currency": "USD"}}
    row, charge, notes = mcp._list_charge(cat, ep, 5)
    assert row["pricing_kind"] == "variable" and charge.high is None and charge.estimate == 10_000
    totals = mcp._estimate_totals([({"endpoint_id": "x.metered", "pricing_kind": "variable"}, charge)],
                                  checked=True)
    assert totals["max_micro"] is None and totals["complete"] is False
    assert "no stated upper bound" in mcp._covers_note(totals, 1_000_000, checked=True)


def test_a_row_with_no_usd_price_is_unknown_not_free():
    cat = catalog_store.load()
    row, charge, _ = mcp._list_charge(cat, {"id": "x.unpriced", "provider": "x", "cost": None}, 3)
    assert row["pricing_kind"] == "unknown" and row["usd_per_call"] is None
    assert charge.estimate is None and charge.high is None


async def test_unknown_endpoints_are_named_and_not_counted(clients, platform_keys):
    price = _micro(_unit_usd(FIXED), 2)
    await _set_balance(clients, price)
    out = await _estimate(clients, [{"endpoint_id": FIXED, "planned_calls": 2},
                                    {"endpoint_id": "no.such.endpoint", "planned_calls": 7}])
    known, unknown = out["items"]
    assert unknown["pricing_kind"] == "unknown" and unknown["subtotal_usd"] is None
    assert unknown["own_key"] is None and unknown["has_free_variant"] is None
    totals = out["totals"]
    assert totals["unknown_endpoints"] == ["no.such.endpoint"] and totals["complete"] is False
    assert totals["estimate_micro"] == price and totals["max_micro"] is None
    assert out["covers"] is True and out["covers_max"] is None
    assert "no.such.endpoint" in out["covers_note"] and "only the priced rows" in out["covers_note"]


async def test_own_key_and_free_variant_come_from_the_teams_access(clients, monkeypatch):
    fixed, ranged = _unit_usd(FIXED), _unit_usd(RANGED)
    _access(monkeypatch, {
        "results": {FIXED: {"tier": "credential", "metered": False},
                    RANGED: {"tier": "platform", "metered": True}},
        "daily_free": {RANGED: {"left": 3, "limit": 5, "sponsored_by": "Sponsor"}},
    })
    await _set_balance(clients, 1_000_000)
    out = await _estimate(clients, [{"endpoint_id": FIXED, "planned_calls": 10},
                                    {"endpoint_id": f"{RANGED}:free", "planned_calls": 5},
                                    {"endpoint_id": RANGED, "planned_calls": 1}])
    own, free, plain = out["items"]
    assert own["own_key"] is True and own["charged_to_balance"] is False
    assert own["subtotal_micro"] == own["subtotal_max_micro"] == 0 and own["usd_per_call"] == fixed
    assert own["has_free_variant"] is False and own["daily_free"] is None
    assert free["has_free_variant"] is True and free["daily_free"] == {"left": 3, "limit": 5, "sponsored_by": "Sponsor"}
    assert free["subtotal_micro"] == _micro(ranged, 2), "the 2 calls past the free ones are priced as the plain id"
    assert "covers 3 of these calls" in free["note"]
    assert plain["has_free_variant"] is True and f'"{RANGED}:free"' in plain["note"]
    assert out["totals"]["estimate_micro"] == _micro(ranged, 2) + _micro(ranged, 1)


async def test_free_calls_within_the_daily_allowance_cost_nothing(clients, monkeypatch):
    _access(monkeypatch, {"results": {RANGED: {"tier": "none", "metered": False}},
                          "daily_free": {RANGED: {"left": 5, "limit": 5}}})
    out = await _estimate(clients, [{"endpoint_id": f"{RANGED}:free", "planned_calls": 5}])
    row, = out["items"]
    assert row["pricing_kind"] == "free" and row["usd_per_call"] == 0 and row["subtotal_micro"] == 0
    assert row["runnable"] is True and row["charged_to_balance"] is False
    assert out["totals"]["complete"] is True


async def test_an_own_key_with_fallback_keeps_the_list_price_as_its_upper_bound(clients, monkeypatch):
    _access(monkeypatch, {"results": {FIXED: {"tier": "credential", "metered": False, "fallback": True}}})
    out = await _estimate(clients, [{"endpoint_id": FIXED, "planned_calls": 4}])
    row, = out["items"]
    assert row["own_key"] is True and row["own_key_fallback"] is True
    assert row["subtotal_micro"] == 0 and row["subtotal_max_micro"] == _micro(_unit_usd(FIXED), 4)
    assert "retries once" in row["note"]


async def test_a_row_nothing_can_serve_is_not_counted(clients, monkeypatch):
    _access(monkeypatch, {"results": {FIXED: {"tier": "none", "metered": False}}})
    out = await _estimate(clients, [{"endpoint_id": FIXED, "planned_calls": 4}])
    row, = out["items"]
    assert row["runnable"] is False and row["subtotal_micro"] is None
    assert out["totals"]["not_runnable_endpoints"] == [FIXED] and out["totals"]["estimate_micro"] == 0
    assert FIXED in out["covers_note"]


async def test_an_unreadable_access_lookup_prices_at_the_list_price(clients, monkeypatch):
    _access(monkeypatch, fail=True)
    out = await _estimate(clients, [{"endpoint_id": FIXED, "planned_calls": 3}])
    row, = out["items"]
    assert row["own_key"] is None and row["runnable"] is None and row["charged_to_balance"] is True
    assert row["subtotal_micro"] == _micro(_unit_usd(FIXED), 3)
    assert out["totals"]["complete"] is False and "could not be read" in out["covers_note"]


@pytest.mark.parametrize("items", [
    [],
    [{"endpoint_id": FIXED, "planned_calls": 0}],
    [{"endpoint_id": FIXED, "planned_calls": -2}],
    [{"endpoint_id": FIXED, "planned_calls": 1.5}],
    [{"endpoint_id": FIXED, "planned_calls": "3"}],
    [{"endpoint_id": FIXED, "planned_calls": True}],
    [{"endpoint_id": FIXED, "planned_calls": mcp.ESTIMATE_MAX_CALLS + 1}],
    [{"endpoint_id": "", "planned_calls": 1}],
    [{"endpoint_id": FIXED}],
    [{"endpoint_id": FIXED, "planned_calls": 1, "calls": 2}],
    [{"endpoint_id": FIXED, "planned_calls": 1}] * (mcp.ESTIMATE_MAX_ITEMS + 1),
])
async def test_invalid_plans_are_refused(clients, items):
    token = clients.headers["X-Treg-Token"]
    async with mcp_session(clients) as c:
        r = await _rpc(c, "tools/call", {"name": "estimate_job", "arguments": {"items": items}}, token)
    assert r.json()["result"]["isError"] is True, r.json()



async def test_a_free_public_route_is_free_for_the_team(clients, monkeypatch):
    _access(monkeypatch, {"results": {FIXED: {"tier": "anonymous", "metered": False}}})
    out = await _estimate(clients, [{"endpoint_id": FIXED, "planned_calls": 9}])
    row, = out["items"]
    assert row["pricing_kind"] == "free" and row["usd_per_call"] == 0 and row["subtotal_max_micro"] == 0
    assert row["charged_to_balance"] is False and row["own_key"] is False
    assert out["totals"]["complete"] is True and out["covers"] is True
