"""Battery model, bids, settlement, optimizer, naive forecasts and backtest."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from bess.backtest import run
from bess.battery import Battery, Fees
from bess.bids import band_offers, clear, price_taking
from bess.data.pubtime import market_time
from bess.forecast import naive
from bess.market_simulator import MarketData, settle
from bess.optim import STAGES, DayInput, solve_day
from bess.timeutils import QH, day_bounds_utc

TZ = "Europe/Madrid"
NO_FEES = Fees(0.0, 0.0, 0.0, 0.0)


def _idx(n=4):
    return pd.date_range("2025-11-20 00:00", periods=n, freq="15min", tz="UTC")


def test_clearing_price_taking_and_missing_session():
    idx = _idx()
    bids = price_taking("da", idx, np.array([2.0, -1.0, 0.0, 3.0]), {"min": -500.0, "max": 4000.0})
    prices = pd.Series([50.0, 60.0, 70.0, np.nan], index=idx)
    assert clear(bids, prices, "sell").tolist() == [2.0, 0.0, 0.0, 0.0]
    assert clear(bids, prices, "buy").tolist() == [0.0, 1.0, 0.0, 0.0]
    offers = band_offers("afrr_capacity", idx, np.array([1.0, 0, 0, 0]), np.array([0, 2.0, 0, 0]))
    assert clear(offers, pd.Series(5.0, index=idx), "down").tolist() == [0.0, 2.0, 0.0, 0.0]


def test_settlement_matches_afrr_worked_example(cfg):
    bat = Battery.from_config(cfg)
    act = pd.DataFrame({"da": 50.0, "ida1": np.nan, "ida2": np.nan, "ida3": np.nan, "cap_up": 10.0, "cap_dn": 6.0,
                        "share_up": 0.2, "share_dn": 0.15, "e_up": 150.0, "e_dn": 50.0}, index=_idx())
    out, soc = settle(act, {}, np.full(4, 2.0), np.full(4, 1.0), 5.0, bat, NO_FEES, 100.0)
    assert out["afrr_capacity"] == pytest.approx(26.0)
    assert out["afrr_energy"] == pytest.approx(52.5)
    assert out["degradation"] == pytest.approx(-1.65)
    assert out["profit"] == pytest.approx(76.85)
    assert soc[-1] - soc[0] == pytest.approx(-0.40 / 0.95 + 0.15 * 0.95)


def _day_input(n, da, groups=None, cap=np.nan, soc0=5.0):
    nan = np.full(n, np.nan)
    price = {st: nan for st in STAGES}
    price["da"] = da
    return DayInput(n=n, price=price, open={st: np.ones(n, bool) for st in STAGES}, groups=groups or {},
                    cap_up=np.full(n, cap), cap_dn=np.full(n, cap), share_up=np.zeros(n), share_dn=np.zeros(n),
                    e_up=np.zeros(n), e_dn=np.zeros(n), soc0=soc0)


def test_optimizer_arbitrage_respects_battery(cfg):
    bat = Battery.from_config(cfg)
    n = 96
    da = np.where(np.arange(n) < 48, 10.0, 100.0)
    plan = solve_day(_day_input(n, da), bat, NO_FEES)
    x = plan.position["ida3"]
    assert x[:48].min() < -4.9 and x[48:].max() > 4.9
    assert np.all(np.abs(x) <= bat.power + 1e-6)
    assert plan.soc.min() >= bat.soc_min - 1e-6 and plan.soc.max() <= bat.soc_max + 1e-6
    assert plan.soc[-1] == pytest.approx(bat.soc_target, abs=1e-6)
    assert plan.objective > 0


def test_daily_cycle_cap(cfg):
    bat = Battery.from_config(cfg)
    n = 96
    da = np.tile(np.r_[np.full(6, 10.0), np.full(6, 200.0)], 8)
    plan = solve_day(_day_input(n, da), bat, NO_FEES)
    x = plan.position["ida3"]
    assert np.maximum(x, 0).sum() * 0.25 <= bat.max_cycles * bat.energy + 1e-6


def test_hourly_products_trade_whole_hours(cfg):
    bat = Battery.from_config(cfg)
    n = 96
    da = 50 + 40 * np.sin(np.arange(n) / 7.0)
    groups = {"da": np.repeat(np.arange(24), 4)}
    plan = solve_day(_day_input(n, da, groups), bat, NO_FEES)
    t = plan.trade["da"].reshape(24, 4)
    assert np.allclose(t, t[:, :1], atol=1e-6)


def test_afrr_band_keeps_full_activation_headroom(cfg):
    bat = Battery.from_config(cfg)
    n = 96
    plan = solve_day(_day_input(n, np.full(n, 50.0), cap=20.0), bat, NO_FEES)
    assert plan.r_up.max() > 0 and plan.r_dn.max() > 0
    x = plan.position["ida3"]
    assert np.all(x + plan.r_up <= bat.power + 1e-6) and np.all(x - plan.r_dn >= -bat.power - 1e-6)
    assert np.all(plan.soc[1:] - plan.r_up * bat.reserve_h / bat.eta_d >= bat.soc_min - 1e-6)


def test_hourly_afrr_band(cfg):
    bat = Battery.from_config(cfg)
    n = 96
    inp = _day_input(n, 50 + 40 * np.sin(np.arange(n) / 7.0), {"afrr": np.repeat(np.arange(24), 4)},
                     cap=20.0)
    inp.cap_up = 20.0 + 10 * np.sin(np.arange(n) / 3.0)
    plan = solve_day(inp, bat, NO_FEES)
    for r in (plan.r_up, plan.r_dn):
        h = r.reshape(24, 4)
        assert np.allclose(h, h[:, :1], atol=1e-6)


def _records(cfg, days, series, market, price):
    rows = []
    for d in days:
        a, b = day_bounds_utc(d, TZ)
        t = pd.date_range(a, b, freq=QH, inclusive="left")
        rows.append(pd.DataFrame({
            "source": "test", "dataset": "test", "series": series, "delivery_start": t, "delivery_end": t + QH,
            "resolution_min": 15, "value": price(d, np.arange(len(t))), "unit": "EUR/MWh",
            "published_at": market_time(cfg, market, "results", d), "pub_source": "rule",
            "fetched_at": pd.Timestamp("2026-01-01", tz="UTC")}))
    return rows


DAYS = [date(2025, 11, 10) + timedelta(days=i) for i in range(6)]


def _market_store(cfg, store):
    da = lambda d, i: 40 + 60 * (i >= 72) + d.day
    ida = lambda d, i: 40 + 60 * (i >= 72) + d.day + 5 * np.sin(i)
    recs = _records(cfg, DAYS, "da_price_es", "da", da)
    for k in (1, 2, 3):
        recs += _records(cfg, DAYS, f"ida{k}_price_es", f"ida{k}", ida)
    store.write(pd.concat(recs, ignore_index=True))
    return store


def test_naive_forecast_uses_only_published_data(cfg, store):
    s = _market_store(cfg, store)
    md = MarketData(s, cfg, DAYS[0], DAYS[-1])
    d = DAYS[3]
    before = naive(md, d, market_time(cfg, "da", "gate", d))
    after = naive(md, d, market_time(cfg, "ida1", "gate", d))
    actual = md.day(d)["da"].to_numpy()
    prev = md.day(DAYS[2])["da"].to_numpy()
    assert np.allclose(before["da"], prev) and not np.allclose(before["da"], actual)
    assert np.allclose(after["da"], actual) and np.allclose(after["ida1"], actual)


def test_backtest_perfect_foresight_is_upper_bound(cfg, store):
    s = _market_store(cfg, store)
    pf = run(cfg, s, "pf", DAYS[1], DAYS[-1])
    det = run(cfg, s, "det", DAYS[1], DAYS[-1])
    assert len(pf) == len(det) == 5
    assert pf["profit"].sum() >= det["profit"].sum() - 1e-6
    assert pf["profit"].sum() > 0
    assert (pf["soc_end"].between(0, 10)).all() and (pf["shortfall_mwh"] < 1e-6).all()


def test_hourly_band_with_varying_ratio(cfg):
    bat = Battery.from_config(cfg)
    n = 96
    inp = _day_input(n, np.full(n, 50.0), {"afrr": np.repeat(np.arange(24), 4)}, cap=20.0)
    inp.ratio_up = 0.5 + 0.02 * np.tile([1, -1, 1, -1], 24)
    plan = solve_day(inp, bat, NO_FEES)
    assert plan.r_up.max() > 0.5


@pytest.mark.parametrize("gross,energy", [(False, 5.0), (True, 100.0)])
def test_ivpee_on_energy_and_afrr_income(cfg, gross, energy):
    bat = Battery.from_config(cfg)
    fees = Fees(0.0, 0.0, 0.0, 0.07, gross=gross)
    act = pd.DataFrame({"da": 100.0, "ida1": 95.0, "ida2": np.nan, "ida3": np.nan, "cap_up": 10.0, "cap_dn": 6.0,
                        "share_up": 0.0, "share_dn": 0.0, "e_up": 0.0, "e_dn": 0.0}, index=_idx())
    trades = {"da": np.full(4, 1.0), "ida1": np.full(4, -1.0)}
    out, _ = settle(act, trades, np.full(4, 2.0), np.full(4, 1.0), 5.0, bat, fees, 100.0)
    assert out["tax"] == pytest.approx(-0.07 * (4 * energy + 4 * 26.0) * 0.25)


def test_ivpee_schedule(cfg):
    f = Fees.from_config(cfg)
    assert f.on(date(2024, 2, 1)).ivpee == pytest.approx(0.035)
    assert f.on(date(2024, 5, 1)).ivpee == pytest.approx(0.0525)
    assert f.on(date(2025, 1, 1)).ivpee == pytest.approx(0.07)


def test_optimizer_tax_matches_settlement(cfg):
    bat = Battery.from_config(cfg)
    n = 96
    da = np.where(np.arange(n) < 48, 10.0, 100.0)
    fees = Fees(0.0, 0.0, 0.0, 0.07)
    free = solve_day(_day_input(n, da), bat, NO_FEES)
    taxed = solve_day(_day_input(n, da), bat, fees)
    x = taxed.position["ida3"]
    assert taxed.objective == pytest.approx(free.objective - 0.07 * (np.maximum(da * x, 0).sum() * 0.25), rel=1e-3)


def _stage_soc(x, soc0, dt=0.25, eta=0.95):
    soc = [soc0]
    for e in x:
        soc.append(soc[-1] - (e * dt / eta if e > 0 else e * dt * eta))
    return np.array(soc)


@pytest.mark.parametrize("exclusive", [False, True])
def test_interim_plans_do_not_charge_and_discharge_at_once(cfg, exclusive):
    bat = Battery.from_config(cfg)
    n = 8
    inp = _day_input(n, np.full(n, 50.0), soc0=8.0)
    inp.price["ida1"] = np.full(n, 0.0)
    inp.price["ida2"] = np.full(n, 40.0)
    inp.price["ida3"] = np.full(n, np.nan)
    inp.interim_exclusive = exclusive
    plan = solve_day(inp, bat, NO_FEES)
    soc = _stage_soc(plan.position["ida1"], 8.0)
    feasible = soc.min() >= bat.soc_min - 1e-6 and soc.max() <= bat.soc_max + 1e-6
    assert feasible == exclusive


def test_discharge_wear_and_no_cycle_limit(cfg):
    from bess.config import Config, _deep_merge
    c = Config(raw=_deep_merge(cfg.raw, {"battery": {"degradation_on": "discharge"}, "simulator": {"cycle_limit": "none"}}),
               base_dir=cfg.base_dir)
    bat = Battery.from_config(c)
    assert bat.deg_c == 0.0 and bat.deg_d == 3.0
    assert bat.max_cycles == float("inf")


def test_operator_fees_add_to_charge_and_discharge_tolls(cfg):
    f = Fees.from_config(cfg)
    assert f.toll_discharge == pytest.approx(0.5 + 0.18285)
    assert f.toll_charge == pytest.approx(0.0407 + 0.18285)


def test_final_plan_never_charges_and_discharges_at_negative_prices(cfg):
    bat = Battery.from_config(cfg)
    n = 8
    plan = solve_day(_day_input(n, np.full(n, -200.0), soc0=bat.soc_target), bat, NO_FEES)
    x = plan.position["ida3"]
    assert np.allclose(plan.soc, _stage_soc(x, bat.soc_target, eta=bat.eta_c), atol=1e-4)
    assert x.min() < -1.0


def test_price_impact_reduces_traded_volume(cfg):
    bat = Battery.from_config(cfg)
    n = 8
    da = np.r_[np.full(4, 10.0), np.full(4, 100.0)]
    free = solve_day(_day_input(n, da), bat, NO_FEES)
    inp = _day_input(n, da)
    inp.impact = {"da": (np.full(n, 10.0), np.full(n, 10.0))}
    hit = solve_day(inp, bat, NO_FEES)
    assert np.abs(hit.trade["da"]).sum() < np.abs(free.trade["da"]).sum()
    assert hit.objective < free.objective


def test_fill_robust_sales_need_charge_or_confirmed_purchases(cfg):
    from bess.optim import solve_scenarios
    bat = Battery.from_config(cfg)
    n = 24
    da = np.r_[np.full(12, 10.0), np.full(12, 100.0)]
    inps = [_day_input(n, da + d, soc0=bat.soc_min) for d in (0.0, 1.0)]
    free = solve_scenarios(inps, [0.5, 0.5], bat, NO_FEES, curve_stage="da")
    safe = solve_scenarios(inps, [0.5, 0.5], bat, NO_FEES, curve_stage="da", robust=True)
    assert free.scen_trade.max() > 1.0
    assert safe.scen_trade.max() < 1e-6


def test_continuous_limits_respect_the_value_kept_past_midnight():
    from bess.continuous import ContinuousTrader
    curve = (np.array([0.0, 20.0, 40.0]), np.array([0.0, 3000.0, 4000.0]))
    below, above = ContinuousTrader._marginal(curve, 20.0)
    assert below == pytest.approx(150.0) and above == pytest.approx(50.0)
    assert ContinuousTrader._marginal(None, 20.0) == (0.0, np.inf)


def test_continuous_reference_uses_only_auctions_published_before_the_session():
    from types import SimpleNamespace
    from bess.continuous import ContinuousTrader
    idx = pd.date_range("2026-08-10", periods=4, freq="15min", tz="UTC")
    vals = pd.DataFrame({"da": 50.0, "ida1": 60.0, "ida2": 70.0, "ida3": 90.0}, index=idx)
    t0 = pd.Timestamp("2026-08-09 12:00", tz="UTC")
    pubs = pd.DataFrame({"da": t0, "ida1": t0, "ida2": t0, "ida3": t0 + pd.Timedelta(hours=20)}, index=idx)
    tr = ContinuousTrader.__new__(ContinuousTrader)
    tr.md = SimpleNamespace(values=vals, pubs=pubs)
    assert (tr._auction(idx, t0 + pd.Timedelta(hours=1)) == 70.0).all()
    assert (tr._auction(idx) == 90.0).all()


@pytest.mark.parametrize("robust,robust_da,da,ida2", [(True, True, True, True), (True, False, False, True), (False, True, False, False)])
def test_fill_robust_day_ahead_switch(robust, robust_da, da, ida2):
    from bess.strategies.stochastic import Stochastic
    s = object.__new__(Stochastic)
    s.robust, s.robust_da = robust, robust_da
    assert s.robust_at("da") is da and s.robust_at("ida2") is ida2


def test_repair_undoes_what_the_battery_cannot_deliver(cfg):
    from bess.battery import Battery
    from bess.market_simulator import repair
    bat = Battery.from_config(cfg)
    x = np.array([bat.power, bat.power, bat.power, -bat.power, -bat.power, -bat.power, -bat.power, -bat.power, -bat.power])
    q = repair(x, bat.soc_min + 1.0, bat, np.ones(len(x), bool))
    y = x + q
    soc = np.cumsum(np.r_[bat.soc_min + 1.0, np.where(y > 0, -y / bat.eta_d, -y * bat.eta_c) * 0.25])
    assert np.all(np.abs(y) <= bat.power + 1e-9) and soc.min() >= bat.soc_min - 1e-6 and soc.max() <= bat.soc_max + 1e-6
    assert q[1] < 0 and q[0] > -bat.power
    assert np.all(repair(x, bat.soc_min + 1.0, bat, np.zeros(len(x), bool)) == 0)


def test_ivpee_off_by_default():
    from bess.battery import Fees
    from bess.config import load_config
    assert Fees.from_config(load_config()).on(date(2026, 8, 1)).ivpee == 0.0
