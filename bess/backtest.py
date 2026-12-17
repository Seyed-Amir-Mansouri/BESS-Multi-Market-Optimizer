"""Chronological backtest loop."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .battery import Battery
from .config import Config
from .data.store import Store
from .market_simulator import MarketData, Simulator
from .strategies.deterministic import Deterministic, LightGBM
from .strategies.hybrid import Hybrid
from .strategies.perfect_foresight import PerfectForesight
from .strategies.stochastic import Stochastic
from .timeutils import daterange

log = logging.getLogger(__name__)

STRATEGIES = {"pf": PerfectForesight, "det": Deterministic, "ml": LightGBM, "sto": Stochastic, "hyb": Hybrid}


def end_cols(cfg: Config) -> list:
    """Series every simulated day needs given the enabled markets."""
    cols = ["da", "ida2"]
    if cfg.on("afrr"):
        cols.append("cap_dn")
    rb = cfg["simulator"].get("rebalance") or {}
    if cfg.on("continuous") and rb.get("price") == "mic":
        cols.append("mic")
    return cols


def excluded(cfg: Config, day: date) -> bool:
    return any(date.fromisoformat(e["from"]) <= day <= date.fromisoformat(e["to"]) for e in cfg["backtest"].get("exclude") or [])


def regime(cfg: Config, day: date) -> str:
    """Label of the regime period the day falls in."""
    dates = sorted((date.fromisoformat(v["date"]), k) for k, v in cfg["regimes"].items() if k != "ida_start")
    label = "start"
    for d, k in dates:
        if day >= d:
            label = k
    return label


def results_path(cfg: Config, strategy: str, kind: str = "daily", tag: str | None = None):
    p = cfg.path("backtest_dir")
    p.mkdir(parents=True, exist_ok=True)
    return p / (f"{strategy}_{tag}_{kind}.parquet" if tag else f"{strategy}_{kind}.parquet")


def test_set(cfg: Config, name: str) -> list[tuple[date, date]]:
    """Windows of a named test set from the config."""
    return [(date.fromisoformat(w["from"]), date.fromisoformat(w["to"])) for w in cfg["backtest"]["sets"][name]]


def simulate(cfg: Config, store: Store, strategy: str, start: date, end: date | None) -> tuple[pd.DataFrame, list]:
    """Daily results and bids of one continuous window starting at the target charge."""
    md = MarketData(store, cfg, start - timedelta(days=30), end or cfg.data_end())
    cols = end_cols(cfg)
    end = min(end or md.last_day(["da"]), md.last_day(["da"]))
    sim = Simulator(md, cfg)
    strat = STRATEGIES[strategy](md, cfg)
    soc_plan = soc_actual = Battery.from_config(cfg).soc_target
    rows, bids, disp = [], [], []
    t0 = time.time()
    for i, day in enumerate(daterange(start, end)):
        missing = [c for c in cols if md.day_count[c].get(day, 0) == 0]
        if "da" in missing:
            rows.append({"day": str(day), "excluded": True, "regime": regime(cfg, day), "dropped": "no day-ahead prices"})
            continue
        res, b, soc_actual, soc_plan = sim.run_day(day, strat, soc_plan, soc_actual)
        res["excluded"] = excluded(cfg, day)
        res["dropped"] = ""
        res["missing"] = ",".join(missing)
        disp.append(sim.dispatch)
        res["regime"] = regime(cfg, day)
        rows.append(res)
        if not b.empty:
            bids.append(b)
        if (i + 1) % 30 == 0:
            log.info("%s: %s done, %.0f s", strategy, day, time.time() - t0)
    return pd.DataFrame(rows), bids, disp


def run(cfg: Config, store: Store, strategy: str, start: date | None = None, end: date | None = None,
        windows: list | None = None, tag: str | None = None) -> pd.DataFrame:
    """Simulate every delivery day of the period or of each window and store daily results and bids."""
    windows = windows or [(start or date.fromisoformat(cfg["backtest"]["start"]), end)]
    rows, bids, disp = [], [], []
    for a, b in windows:
        r, bb, dd = simulate(cfg, store, strategy, a, b)
        rows.append(r)
        bids += bb
        disp += dd
    out = pd.concat(rows, ignore_index=True)
    out = out[["day", "regime", "excluded"] + [c for c in out.columns if c not in ("day", "regime", "excluded")]]
    out.to_parquet(results_path(cfg, strategy, tag=tag), index=False)
    if bids:
        b = pd.concat(bids, ignore_index=True)
        b["delivery_start"] = pd.to_datetime(b["delivery_start"], utc=True)
        b.to_parquet(results_path(cfg, strategy, "bids", tag), index=False)
    if disp:
        pd.concat(disp, ignore_index=True).to_parquet(results_path(cfg, strategy, "dispatch", tag), index=False)
    write_run(cfg, strategy, tag, windows, out)
    return out


def _sha256(path: Path, cache: dict) -> str:
    st = path.stat()
    key = str(path)
    hit = cache.get(key)
    if hit and hit[0] == st.st_size and hit[1] == st.st_mtime:
        return hit[2]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    cache[key] = (st.st_size, st.st_mtime, h.hexdigest())
    return cache[key][2]


def _rel(path: Path, root: Path) -> str:
    try:
        return os.path.relpath(path, root).replace(os.sep, "/")
    except ValueError:
        return path.name


def write_run(cfg: Config, strategy: str, tag: str | None, windows: list, out: pd.DataFrame | None = None) -> Path:
    """Settings, code version and SHA-256 of every input file of a run."""
    from .forecast import predictions_path
    root = cfg.base_dir
    files = sorted(p for p in Path(cfg.data_dir, "clean").rglob("*") if p.is_file())
    pred = predictions_path(cfg)
    if pred.exists():
        files.append(pred)
    cache_path = cfg.path("backtest_dir") / "_sha256_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    hashes = {_rel(p, root): _sha256(p, cache) for p in files}
    cache_path.write_text(json.dumps(cache))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                                    capture_output=True, text=True).stdout.strip())
    except OSError:
        commit, dirty = "", None
    info = {"strategy": strategy, "tag": tag, "windows": [[str(a), str(b) if b else None] for a, b in windows],
            "created": pd.Timestamp.now(tz="UTC").isoformat(), "commit": commit, "dirty": dirty,
            "settings": cfg.raw, "inputs": hashes}
    if out is not None and "fallback_gates" in out:
        g = [x for v in out["fallback_gates"].fillna("") for x in str(v).split(",") if x]
        info["fallbacks"] = {"total": len(g), "by_gate": pd.Series(g, dtype=str).value_counts().to_dict()}
    p = results_path(cfg, strategy, "run", tag).with_suffix(".json")
    p.write_text(json.dumps(info, indent=1, default=str))
    return p


def compare(results: dict) -> pd.DataFrame:
    """Profit of each strategy and its share of the perfect-foresight profit on common days."""
    days = None
    for r in results.values():
        d = set(r.loc[~r["excluded"], "day"].astype(str))
        days = d if days is None else days & d
    rows = []
    for name, r in results.items():
        k = r[r["day"].astype(str).isin(days)]
        rows.append({"strategy": name, "days": len(k), "profit": k["profit"].sum(), "penalty": k["penalty"].sum(),
                     "shortfall_mwh": k["shortfall_mwh"].sum()})
        daily = k["profit"].to_numpy()
        worst = max(int(round(0.1 * len(daily))), 1) if len(daily) else 0
        rows[-1]["worst10_day"] = float(pd.Series(daily).nsmallest(worst).mean()) if worst else float("nan")
    out = pd.DataFrame(rows)
    if "pf" in results:
        ref = out.loc[out["strategy"] == "pf", "profit"].iloc[0]
        out["pct_of_pf"] = 100 * out["profit"] / ref if ref else float("nan")
        out["gap_eur"] = ref - out["profit"]
    return out


def monthly(results: dict) -> pd.DataFrame:
    """Profit per month and strategy on common days, with the share of perfect foresight."""
    days = None
    for r in results.values():
        d = set(r.loc[~r["excluded"], "day"].astype(str))
        days = d if days is None else days & d
    out = pd.DataFrame({name: r[r["day"].astype(str).isin(days)].assign(month=lambda x: x["day"].astype(str).str[:7])
                        .groupby("month")["profit"].sum() for name, r in results.items()})
    if "pf" in out:
        for name in results:
            if name != "pf":
                out[f"{name}_pct_of_pf"] = 100 * out[name] / out["pf"]
    return out


def dropped(results: dict) -> pd.DataFrame:
    """Days left out of any strategy, with the reason."""
    rows = []
    for name, r in results.items():
        if "dropped" in r:
            d = r[r["dropped"].fillna("") != ""]
            rows += [{"strategy": name, "day": x.day, "reason": x.dropped} for x in d.itertuples()]
    return pd.DataFrame(rows, columns=["strategy", "day", "reason"])


def load_results(cfg: Config, strategy: str, tag: str | None = None) -> pd.DataFrame:
    p = results_path(cfg, strategy, tag=tag)
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def gap_split(strategy: pd.DataFrame, pf: pd.DataFrame, pf_auctions: pd.DataFrame, pf_da_fixed: pd.DataFrame) -> dict:
    """Split the gap to foresight into the day-ahead choice, the intraday auctions and continuous trading."""
    days = None
    for r in (strategy, pf, pf_auctions, pf_da_fixed):
        d = set(r.loc[~r["excluded"], "day"].astype(str))
        days = d if days is None else days & d
    tot = {k: float(r[r["day"].astype(str).isin(days)]["profit"].sum())
           for k, r in (("strategy", strategy), ("pf", pf), ("pf_auctions", pf_auctions), ("pf_da_fixed", pf_da_fixed))}
    cont = tot["pf"] - tot["pf_auctions"]
    da = tot["pf"] - tot["pf_da_fixed"]
    gap = tot["pf"] - tot["strategy"]
    return {**tot, "days": len(days), "gap": gap, "day_ahead": da, "continuous": cont, "intraday_auctions": gap - da - cont}
