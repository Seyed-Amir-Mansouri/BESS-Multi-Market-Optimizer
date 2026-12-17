"""Gate features, walk-forward forecasts and the LightGBM strategy."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from bess.backtest import run
from bess.data.pubtime import market_time
from bess.features import NS, Panel
from bess.forecast import accuracy, walk_forward
from bess.market_simulator import MarketData
from bess.timeutils import QH, day_bounds_utc

DAYS = [date(2025, 11, 20) + timedelta(days=i) for i in range(24)]


def _write(cfg, store, days, shift=None):
    rows = []
    for d in days:
        a, b = day_bounds_utc(d, cfg.tz)
        t = pd.date_range(a, b, freq=QH, inclusive="left")
        i = np.arange(len(t))
        base = 40 + 60 * (i >= 72) + 3 * (d.weekday() >= 5) + (shift(d) if shift else 0.0)
        for series, market, v in (("da_price_es", "da", base), ("ida1_price_es", "ida1", base + 4 * np.sin(i / 5)),
                                  ("ida2_price_es", "ida2", base + 2), ("ida3_price_es", "ida3", base - 2)):
            rows.append(pd.DataFrame({
                "source": "test", "dataset": "test", "series": series, "delivery_start": t, "delivery_end": t + QH,
                "resolution_min": 15, "value": v, "unit": "EUR/MWh",
                "published_at": market_time(cfg, market, "results", d), "pub_source": "rule",
                "fetched_at": pd.Timestamp("2026-01-01", tz="UTC")}))
    store.write(pd.concat(rows, ignore_index=True))


def _small(cfg):
    cfg.raw["data"]["start"] = str(DAYS[0])
    cfg.raw["forecast"].update(min_train_days=5, retrain_months=1, lookback_days=10)
    cfg.raw["forecast"]["lgbm"].update(n_estimators=20, min_child_samples=5)
    return cfg


def test_gate_features_use_only_published_values(cfg, store):
    _write(cfg, store, DAYS)
    md = MarketData(store, cfg, DAYS[0], DAYS[-1])
    p = Panel(md, store, cfg)
    i = p.pos[DAYS[5]]
    at_da, at_ida1 = p.features("da"), p.features("ida1")
    rows = slice(i * NS, (i + 1) * NS)
    assert at_da["da_d0"].iloc[rows].isna().all()
    assert np.allclose(at_ida1["da_d0"].iloc[rows], p.val["da"][i])
    assert np.allclose(at_da["da_lag1"].iloc[rows], p.val["da"][i - 1])
    assert at_da["ida1_d0"].iloc[rows].isna().all() and at_ida1["ida1_d0"].iloc[rows].isna().all()


def test_walk_forward_ignores_future_values(cfg, store, tmp_path):
    cfg = _small(cfg)
    _write(cfg, store, DAYS)
    a = walk_forward(cfg, store, date(2025, 12, 1), DAYS[-1], ["da", "ida1"])
    assert set(a["day"]) == {str(d) for d in DAYS if d >= date(2025, 12, 1)}
    assert a["pred"].notna().any()
    from bess.data.store import Store
    other = Store(tmp_path / "other")
    _write(cfg, other, DAYS, shift=lambda d: 500.0 if d >= date(2025, 12, 3) else 0.0)
    b = walk_forward(cfg, other, date(2025, 12, 1), DAYS[-1], ["da", "ida1"])
    early = lambda x: x[x["day"] < "2025-12-03"].sort_values(["target", "gate", "day", "slot"])["pred"].to_numpy()
    assert np.allclose(early(a), early(b), equal_nan=True)
    acc = accuracy(a)
    assert {"mae_model", "mae_naive", "skill"} <= set(acc.columns)


def test_lightgbm_strategy_runs_in_backtest(cfg, store):
    cfg = _small(cfg)
    _write(cfg, store, DAYS)
    walk_forward(cfg, store, date(2025, 12, 1), DAYS[-1], ["da", "ida1", "ida2", "ida3"])
    ml = run(cfg, store, "ml", date(2025, 12, 2), DAYS[-1])
    pf = run(cfg, store, "pf", date(2025, 12, 2), DAYS[-1])
    assert len(ml) == len(pf) > 0
    assert pf["profit"].sum() >= ml["profit"].sum() - 1e-6


def test_shrink_keeps_only_gaps_above_margin():
    from bess.strategies.deterministic import shrink
    ref = np.array([100.0, 100.0, 100.0, np.nan])
    out = shrink(np.array([95.0, 88.0, 125.0, 80.0]), ref, 8.0)
    assert np.allclose(out, [100.0, 96.0, 117.0, 80.0])


def test_error_margins_use_past_days_only():
    from bess.strategies.deterministic import error_margins
    days = [str(date(2025, 12, 1) + timedelta(days=i)) for i in range(5)]
    p = pd.DataFrame({"target": "ida1", "gate": "ida1", "day": days, "slot": 0,
                      "actual": 100.0, "pred": [104.0, 106.0, 102.0, 200.0, 200.0], "naive": 100.0})
    m = error_margins(p, 28)[("ida1", "ida1")]
    assert m.asof(pd.Timestamp("2025-12-03")) == pytest.approx(4.0)


def test_model_edge_compares_with_naive_on_past_days():
    from bess.strategies.deterministic import model_edge
    days = [str(date(2025, 12, 1) + timedelta(days=i)) for i in range(4)]
    p = pd.DataFrame({"target": "da", "gate": "da", "day": days, "slot": 0, "actual": 100.0,
                      "pred": [102.0, 103.0, 120.0, 120.0], "naive": [110.0, 110.0, 101.0, 101.0]})
    e = model_edge(p, 56)[("da", "da")]
    assert e.asof(pd.Timestamp("2025-12-02")) == pytest.approx(7.5)
    assert e.asof(pd.Timestamp("2025-12-04")) < 0


def test_recent_error_uses_only_values_published_before_the_gate():
    from bess.features import NEVER, NS, Panel
    p = Panel.__new__(Panel)
    p.days = np.array([0, 1])
    a = np.full((2, NS), 10.0)
    f = np.full((2, NS), 4.0)
    a[1, :8] = 20.0
    pub = np.arange(2 * NS, dtype=np.int64).reshape(2, NS) * 100
    p.val = {"act": a, "fc": f}
    p.pub = {"act": pub, "fc": np.full((2, NS), 0, dtype=np.int64)}
    t = np.array([NEVER - 1, pub[1, 3]])
    out = p.recent_error("act", "fc", t, 8)
    assert out[1] == pytest.approx((5 * 6.0 + 3 * 16.0) / 8)
    assert out[0] == pytest.approx(6.0)


def test_hybrid_intraday_fallback_follows_the_actual_day_ahead_price(cfg, store):
    from bess.market_simulator import Context
    from bess.strategies.hybrid import Hybrid
    cfg = _small(cfg)
    cfg.raw["forecast"]["ida_fallback"] = "latest"
    cfg.raw["hybrid"] = {"perfect": ["da"]}
    _write(cfg, store, DAYS, shift=lambda d: 10.0 * d.day)
    md = MarketData(store, cfg, DAYS[0], DAYS[-1])
    day = DAYS[10]
    ctx = Context(day=day, gate="da", as_of=market_time(cfg, "da", "gate", day), index=md.index(day), soc0=5.0)
    v = Hybrid(md, cfg).forecasts(ctx)
    da = md.day(day)["da"].to_numpy(float)
    assert np.allclose(v["da"], da)
    assert np.allclose(v["ida1"], da)


def test_hybrid_sets_actual_values_only_at_chosen_gates(cfg, store):
    from bess.market_simulator import Context
    from bess.strategies.hybrid import Hybrid
    cfg = _small(cfg)
    cfg.raw["hybrid"] = {"perfect": ["ida2"], "gates": {"ida2": ["ida2"]}}
    _write(cfg, store, DAYS, shift=lambda d: 10.0 * d.day)
    md = MarketData(store, cfg, DAYS[0], DAYS[-1])
    day = DAYS[10]
    h = Hybrid(md, cfg)
    act = md.day(day)["ida2"].to_numpy(float)
    v = {g: h.forecasts(Context(day=day, gate=g, as_of=market_time(cfg, g, "gate", day), index=md.index(day), soc0=5.0))["ida2"] for g in ("da", "ida2")}
    assert np.allclose(v["ida2"], act)
    assert not np.allclose(v["da"], act)


def _write_band(cfg, store, days):
    rows = []
    for d in days:
        a, b = day_bounds_utc(d, cfg.tz)
        t = pd.date_range(a, b, freq=QH, inclusive="left")
        for series in ("afrr_band_price_up", "afrr_band_price_down"):
            rows.append(pd.DataFrame({
                "source": "test", "dataset": "test", "series": series, "delivery_start": t, "delivery_end": t + QH,
                "resolution_min": 15, "value": 30.0, "unit": "EUR/MW",
                "published_at": market_time(cfg, "afrr_capacity", "results", d), "pub_source": "rule",
                "fetched_at": pd.Timestamp("2026-01-01", tz="UTC")}))
    store.write(pd.concat(rows, ignore_index=True))


@pytest.mark.parametrize("enabled", [True, False])
def test_afrr_switch_controls_the_band(cfg, store, enabled):
    cfg.raw["participation"]["afrr"] = enabled
    _write(cfg, store, DAYS)
    _write_band(cfg, store, DAYS)
    res = run(cfg, store, "pf", DAYS[5], DAYS[6])
    assert (res["afrr_capacity"].sum() > 0) == enabled
    assert ((res["band_up_mw"] + res["band_dn_mw"]).sum() > 0) == enabled


@pytest.mark.parametrize("market", ["da", "ida1", "ida2", "ida3"])
def test_auction_switch_keeps_the_battery_out_of_that_market(cfg, store, market):
    cfg.raw["participation"][market] = False
    _write(cfg, store, DAYS)
    res = run(cfg, store, "pf", DAYS[5], DAYS[6])
    assert res[market].abs().sum() == 0
    assert res[[m for m in ("da", "ida1", "ida2", "ida3") if m != market]].abs().sum().sum() > 0


def test_participation_links_keep_combinations_realistic(cfg):
    p = cfg.raw["participation"]
    p["imbalance"] = True
    p["continuous"] = False
    assert not cfg.on("imbalance")
    p["continuous"] = True
    assert cfg.on("imbalance")
    with pytest.raises(KeyError):
        cfg.on("afrr_energy")


def test_unheld_auction_stays_in_plan_and_clears_nothing(cfg, store):
    from bess.bids import clear
    from bess.market_simulator import Context
    from bess.strategies.hybrid import Hybrid
    cfg = _small(cfg)
    _write(cfg, store, DAYS)
    day = DAYS[10]
    a, b = day_bounds_utc(day, cfg.tz)
    store.write(pd.DataFrame({
        "source": "test", "dataset": "test", "series": "ida1_price_es",
        "delivery_start": pd.date_range(a, b, freq=QH, inclusive="left"), "resolution_min": 15, "value": np.nan,
        "unit": "EUR/MWh", "published_at": market_time(cfg, "ida1", "results", day), "pub_source": "rule",
        "fetched_at": pd.Timestamp("2026-02-01", tz="UTC")}).assign(delivery_end=lambda x: x.delivery_start + QH))
    md = MarketData(store, cfg, DAYS[0], DAYS[-1])
    assert md.day(day)["ida1"].isna().all()
    h = Hybrid(md, cfg)
    h.gate_market_only = False
    ctx = Context(day=day, gate="da", as_of=market_time(cfg, "da", "gate", day), index=md.index(day), soc0=5.0)
    inp = h.day_input(ctx, h.forecasts(ctx))
    assert inp.open["ida1"].any()
    bids = pd.DataFrame({"market": "ida1", "delivery_start": md.index(day)[:4], "side": "sell", "price": -500.0,
                         "quantity_mw": 1.0})
    assert clear(bids, md.day(day)["ida1"], "sell").sum() == 0.0


def test_gate_sends_nothing_when_an_earlier_result_is_unpublished():
    from types import SimpleNamespace
    from bess.market_simulator import Simulator
    idx = pd.date_range("2026-01-01", periods=4, freq=QH, tz="UTC")
    gate = pd.Timestamp("2026-01-01 10:00", tz="UTC")
    sim = Simulator.__new__(Simulator)
    sim.md = SimpleNamespace(pubs=pd.DataFrame({"da": [gate - pd.Timedelta("1h")] * 4, "ida1": [gate] * 4}, index=idx))
    assert sim.confirmed(idx, {"da": np.ones(4)}, gate)
    assert not sim.confirmed(idx, {"da": np.ones(4), "ida1": np.ones(4)}, gate)
    assert sim.confirmed(idx, {"da": np.ones(4), "ida1": np.zeros(4)}, gate)


@pytest.mark.parametrize("gate", ["da", "ida1", "ida2", "ida3"])
def test_features_unchanged_when_later_publications_change(cfg, store, tmp_path, gate):
    from bess.data.store import Store
    _write(cfg, store, DAYS)
    day = DAYS[12]
    t = market_time(cfg, gate, "gate", day)
    other = Store(tmp_path / f"later_{gate}")
    rows = store.load()
    rows["value"] = np.where(rows["published_at"] >= t, rows["value"] + 1000.0, rows["value"])
    other.write(rows)
    fa = Panel(MarketData(store, cfg, DAYS[0], DAYS[-1]), store, cfg)
    fb = Panel(MarketData(other, cfg, DAYS[0], DAYS[-1]), other, cfg)
    i = fa.pos[day]
    rs = slice(i * NS, (i + 1) * NS)
    a, b = fa.features(gate).iloc[rs], fb.features(gate).iloc[rs]
    pd.testing.assert_frame_equal(a, b)
    nxt = slice((i + 2) * NS, (i + 3) * NS)
    assert not fa.features(gate).iloc[nxt].equals(fb.features(gate).iloc[nxt])


def test_compare_reports_gap_worst_days_months_and_dropped():
    from bess.backtest import compare, dropped, monthly
    days = [f"2026-0{m}-{d:02d}" for m in (7, 8) for d in range(1, 11)]
    pf = pd.DataFrame({"day": days, "excluded": False, "profit": 100.0, "penalty": 0.0, "shortfall_mwh": 0.0, "dropped": ""})
    st = pf.assign(profit=np.r_[np.full(19, 50.0), [-10.0]])
    st.loc[0, ["excluded", "dropped"]] = [True, "no day-ahead prices"]
    t = compare({"pf": pf, "sto": st}).set_index("strategy")
    assert t.loc["sto", "days"] == 19
    assert t.loc["sto", "gap_eur"] == pytest.approx(19 * 100 - (18 * 50 - 10))
    assert t.loc["sto", "worst10_day"] == pytest.approx((50 - 10) / 2)
    m = monthly({"pf": pf, "sto": st})
    assert m.loc["2026-07", "sto_pct_of_pf"] == pytest.approx(50.0)
    assert list(dropped({"pf": pf, "sto": st})["day"]) == [days[0]]


def test_dispatch_and_run_files_match_daily_results(cfg, store):
    import json
    from bess.backtest import results_path
    _write(cfg, store, DAYS)
    res = run(cfg, store, "pf", DAYS[5], DAYS[7], tag="d1")
    disp = pd.read_parquet(results_path(cfg, "pf", "dispatch", "d1"))
    by_day = disp.groupby("day")[["tax", "fees", "wear", "penalty"]].sum()
    for col, key in (("tax", "tax"), ("fees", "fees"), ("wear", "degradation"), ("penalty", "penalty")):
        assert np.allclose(by_day[col].to_numpy(), res.set_index("day")[key].to_numpy(), atol=0.005)
    orders = pd.read_parquet(results_path(cfg, "pf", "bids", "d1"))
    assert {"clearing_price", "accepted_mw", "forced"} <= set(orders.columns)
    info = json.loads(results_path(cfg, "pf", "run", "d1").with_suffix(".json").read_text())
    assert info["settings"]["battery"] and all(len(h) == 64 for h in info["inputs"].values())


def test_quantile_scores_report_pinball_and_coverage():
    from bess.forecast import quantile_scores
    rng = np.random.default_rng(0)
    a = rng.normal(size=4000)
    q = pd.DataFrame({"target": "da", "gate": "da", "actual": a, "q10": -1.2816, "q50": 0.0, "q90": 1.2816})
    s = quantile_scores(q).iloc[0]
    assert abs(s["below_q10"] - 0.1) < 0.02 and abs(s["inside_q10_q90"] - 0.8) < 0.03
    assert s["pinball_q50"] == pytest.approx(0.5 * np.abs(a).mean(), rel=1e-6)


def test_expected_imbalance_uses_days_three_to_thirty_one_before():
    from types import SimpleNamespace
    from bess.market_simulator import Context
    from bess.strategies.common import Strategy
    idx = pd.date_range("2026-06-01", "2026-07-15", freq=QH, tz="UTC", inclusive="left")
    day = pd.Timestamp("2026-07-10", tz="UTC")
    price = np.where(idx >= day - pd.Timedelta(days=2), 999.0, 50.0 + (idx.hour == 5) * 10.0)
    md = SimpleNamespace(imb=pd.DataFrame({"imb_short": price}, index=idx),
                         slot=pd.Series((idx.hour * 4 + idx.minute // 15), index=idx))
    s = Strategy.__new__(Strategy)
    s.md, s.perfect = md, False
    today = idx[(idx >= day) & (idx < day + pd.Timedelta(days=1))]
    e = s.expected_imbalance(Context(day=day.date(), gate="da", as_of=day, index=today, soc0=0.0))
    assert np.allclose(e[20:24], 60.0) and np.allclose(e[:20], 50.0)


def test_continuous_fill_needs_trades_two_euros_beyond_limit_and_one_percent_cap(cfg, store):
    from bess.battery import Battery, Fees
    from bess.continuous import ContinuousTrader
    idx = pd.date_range("2026-01-05 23:00", periods=96, freq=QH, tz="UTC")
    tr = []
    for k, a in enumerate(idx[:16]):
        tr.append((a, a + QH, idx[0] - pd.Timedelta(hours=2), 50.0 + 20 * (k >= 8), 100.0))
        tr.append((a, a + QH, idx[0] - pd.Timedelta(minutes=50), 50.0 + 20 * (k >= 8) + (5.0 if k >= 8 else -5.0), 300.0))
    tape = pd.DataFrame(tr, columns=["start", "end", "t", "price", "mwh"])
    t = ContinuousTrader(cfg, store, Battery.from_config(cfg), Fees(0.0, 0.0, 0.0, 0.0))
    t.tape.window = lambda a, b: tape[(tape["t"] >= a) & (tape["t"] < b)]
    mw, cash, orders = t.trade(idx[0].date(), idx, np.zeros(96), 5.0, idx[0] - pd.Timedelta(hours=1, minutes=30),
                               idx[0] - pd.Timedelta(hours=1))
    o = pd.DataFrame(orders)
    assert (o["quantity_mw"] <= 0.01 * 300.0 / 0.25 + 1e-9).all()
    sold = o[(o["side"] == "sell") & (o["quantity_mw"] > 0)]
    assert len(sold) and np.allclose(cash[mw > 0], (mw * 0.25 * o[o["quantity_mw"] > 0].set_index("delivery_start").reindex(idx)["price"].fillna(0).to_numpy())[mw > 0])


def test_gap_split_adds_up():
    from bess.backtest import gap_split
    f = lambda p: pd.DataFrame({"day": ["2026-08-01", "2026-08-02"], "excluded": False, "profit": p})
    r = gap_split(f([40.0, 40.0]), f([100.0, 100.0]), f([90.0, 90.0]), f([70.0, 70.0]))
    assert r["gap"] == 120.0 and r["day_ahead"] == 60.0 and r["continuous"] == 20.0 and r["intraday_auctions"] == 40.0


def test_next_day_forecast_ignores_the_next_day_at_every_gate(cfg, store, tmp_path):
    cfg = _small(cfg)
    cfg.raw["forecast"]["gates"]["da_next"] = ["da", "ida1", "ida2", "ida3"]
    _write(cfg, store, DAYS)
    a = walk_forward(cfg, store, date(2025, 12, 1), DAYS[-1], ["da_next"])
    assert set(a["gate"]) == {"da", "ida1", "ida2", "ida3"} and a["pred"].notna().any()
    from bess.data.store import Store
    other = Store(tmp_path / "other")
    cut = date(2025, 12, 5)
    _write(cfg, other, DAYS, shift=lambda d: 500.0 if d >= cut else 0.0)
    b = walk_forward(cfg, other, date(2025, 12, 1), DAYS[-1], ["da_next"])
    early = lambda x: x[x["day"] < str(cut)].sort_values(["gate", "day", "slot"])["pred"].to_numpy()
    assert np.allclose(early(a), early(b), equal_nan=True)
    late = lambda x: x[x["day"] == str(cut - timedelta(days=1))]["actual"].to_numpy()
    assert np.allclose(late(b) - late(a), 500.0)


def test_next_day_prices_are_known_only_after_their_publication(cfg, store):
    from bess.forecast import known_next
    _write(cfg, store, DAYS)
    md = MarketData(store, cfg, DAYS[0], DAYS[-1])
    d = DAYS[5]
    pub = market_time(cfg, "da", "results", d + timedelta(days=1))
    assert np.isnan(known_next(md, d, pub)).all()
    v = known_next(md, d, pub + pd.Timedelta(seconds=1))
    assert np.allclose(v, md.values.loc[md.index(d + timedelta(days=1)), "da"].to_numpy())
    for g in ("da", "ida1", "ida2", "ida3"):
        assert np.isnan(known_next(md, d, market_time(cfg, g, "gate", d))).all()
