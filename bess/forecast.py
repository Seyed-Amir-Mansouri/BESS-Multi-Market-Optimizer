"""Naive forecasts from data published before the gate."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from .market_simulator import MarketData


def known(md: MarketData, col: str, day, as_of: pd.Timestamp) -> np.ndarray:
    """Actual values of the day that were published by `as_of`; da_next reads the next day's day-ahead price by slot."""
    if col == "da_next":
        return known_next(md, day, as_of)
    idx = md.index(day)
    v = md.values.loc[idx, col].to_numpy(dtype=float)
    p = md.pubs.loc[idx, col]
    return np.where((p < as_of).to_numpy(), v, np.nan)


def known_next(md: MarketData, day, as_of: pd.Timestamp) -> np.ndarray:
    """Next day's day-ahead prices published by `as_of`, on the slots of the day."""
    slots = md.slot.loc[md.index(day)].to_numpy()
    nxt = md.index(day + timedelta(days=1))
    if not len(nxt):
        return np.full(len(slots), np.nan)
    v = md.values.loc[nxt, "da"].where((md.pubs.loc[nxt, "da"] < as_of).to_numpy())
    by = v.groupby(md.slot.loc[nxt].to_numpy()).mean()
    return by.reindex(slots).to_numpy(dtype=float)


def profile(md: MarketData, col: str, day, as_of: pd.Timestamp, n_days: int = 1, lookback: int = 21) -> np.ndarray:
    """Mean time-of-day profile of the last `n_days` days fully published by `as_of`."""
    idx = md.index(day)
    picked = []
    for i in range(1, lookback + 1):
        d = day - timedelta(days=i)
        if d not in md.day_count.index or md.day_count.at[d, col] == 0:
            continue
        if md.day_pub.at[d, col] > as_of:
            continue
        picked.append(d)
        if len(picked) == n_days:
            break
    if not picked:
        return np.full(len(idx), np.nan)
    mask = md.day_of.isin(picked).to_numpy()
    prof = md.values.loc[mask, col].groupby(md.slot[mask].to_numpy()).mean()
    out = prof.reindex(range(96)).ffill().bfill()
    return out.reindex(md.slot.loc[idx].to_numpy()).to_numpy(dtype=float)


def latest(md: MarketData, col: str, day, as_of: pd.Timestamp, n_days: int = 1) -> np.ndarray:
    """Published actual values of the day where available, otherwise the naive profile."""
    k = known(md, col, day, as_of)
    if not np.isnan(k).any():
        return k
    p = profile(md, col, day, as_of, n_days)
    return np.where(np.isnan(k), p, k)


def naive(md: MarketData, day, as_of: pd.Timestamp, activation_days: int = 7) -> dict:
    """Point forecasts for every input of the daily model."""
    da = latest(md, "da", day, as_of)
    nxt = known_next(md, day, as_of)
    out = {"da": da, "ida1": da.copy(), "ida2": da.copy(), "ida3": da.copy(), "da_next": np.where(np.isnan(nxt), da, nxt)}
    for c in ("cap_up", "cap_dn", "ratio_up"):
        out[c] = latest(md, c, day, as_of)
    for c in ("share_up", "share_dn", "e_up", "e_dn"):
        out[c] = profile(md, c, day, as_of, activation_days)
    return out


def predictions_path(cfg):
    p = cfg.path("forecast_dir")
    p.mkdir(parents=True, exist_ok=True)
    return p / str(cfg["forecast"].get("predictions") or "predictions.parquet")


def load_predictions(cfg, bias: bool = False) -> pd.DataFrame:
    p = predictions_path(cfg)
    out = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    return bias_corrected(cfg, out) if bias else out


def bias_corrected(cfg, pred: pd.DataFrame, cols: tuple = ("pred",), ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """Price forecasts at the chosen gates shifted by a share of the mean same-slot error of recent known days."""
    k = _bias(cfg, pred if ref is None else ref)
    if k is None or pred.empty:
        return pred
    out = pred.assign(day=pred["day"].astype(str)).merge(k, on=["target", "gate", "day", "slot"], how="left")
    for c in cols:
        if c in out:
            out[c] = out[c] + out["bias"].fillna(0.0)
    return out.drop(columns="bias")


def _bias(cfg, pred: pd.DataFrame) -> pd.DataFrame | None:
    """Shift per target, gate, day and slot from the point forecast errors of earlier days."""
    bc = cfg["forecast"].get("bias_correction") or {}
    if pred.empty or not bc.get("enabled", False):
        return None
    window, lag, share = int(bc.get("window_days", 14)), int(bc.get("lag_days", 1)), float(bc.get("share", 0.5))
    m = pred["target"].isin(bc.get("targets") or []) & pred["gate"].isin(bc.get("gates") or [])
    q = pred[m & pred["pred"].notna()]
    parts = []
    for (t, g), x in q.groupby(["target", "gate"]):
        e = (x["actual"] - x["pred"]).groupby([x["day"].astype(str), x["slot"]]).mean().unstack()
        e.index = pd.to_datetime(e.index)
        e = e.reindex(pd.date_range(e.index.min(), e.index.max()))
        b = e.shift(lag).rolling(window, min_periods=max(3, window // 2)).mean() * share
        b.index = b.index.strftime("%Y-%m-%d")
        k = b.stack().rename("bias").reset_index()
        k.columns = ["day", "slot", "bias"]
        parts.append(k.assign(target=t, gate=g))
    return pd.concat(parts) if parts else None


def quantiles_path(cfg):
    p = cfg.path("forecast_dir")
    p.mkdir(parents=True, exist_ok=True)
    return p / str(cfg["forecast"].get("quantile_predictions") or "quantiles.parquet")


def load_quantiles(cfg) -> pd.DataFrame:
    p = quantiles_path(cfg)
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def _folds(start, end, months: int) -> list:
    out = []
    a = pd.Timestamp(start).to_period("M").to_timestamp().date()
    while a <= end:
        b = (pd.Timestamp(a) + pd.DateOffset(months=months)).date()
        out.append((max(a, start), min(b, end + timedelta(days=1))))
        a = b
    return out


def _da_predictions(cfg, panel) -> np.ndarray:
    """Saved out-of-sample day-ahead predictions at the day-ahead gate aligned to the panel rows."""
    from .features import NS
    out = np.full(len(panel.days) * NS, np.nan)
    p = load_predictions(cfg)
    if p.empty:
        return out
    p = p[(p["target"] == "da") & (p["gate"] == "da") & p["pred"].notna()]
    pos = {str(d): i for i, d in enumerate(panel.days)}
    r = p["day"].astype(str).map(pos)
    ok = r.notna().to_numpy()
    out[(r[ok].astype(int) * NS + p["slot"][ok]).to_numpy(int)] = p["pred"][ok].to_numpy()
    return out


def walk_forward(cfg, store, start=None, end=None, targets=None, log=None, save=True, folds=None,
                 quantiles=None) -> pd.DataFrame:
    """Train LightGBM per target and gate on past days only and predict each following block."""
    from datetime import date

    from lightgbm import LGBMRegressor

    from .features import NEXT, NS, PRICES, Panel
    from .market_simulator import GATES

    fc = cfg["forecast"]
    start = start or date.fromisoformat(cfg["backtest"]["start"])
    end = end or cfg.data_end()
    md = MarketData(store, cfg, cfg.data_start(), end)
    panel = Panel(md, store, cfg)
    end = min(end, panel.days[-1])
    day_col = np.repeat(panel.days, NS)
    slot_col = np.tile(np.arange(NS), len(panel.days))
    folds = folds or _folds(start, end, int(fc["retrain_months"]))
    embargo = timedelta(days=int(fc["embargo_days"]))
    window = timedelta(days=int(fc["train_window_days"])) if fc.get("train_window_days") else None
    params = dict(fc["lgbm"])
    targets = targets or list(fc["gates"])
    if quantiles:
        targets = [t for t in targets if t in PRICES or t == NEXT]
    surprise = bool(fc.get("da_surprise"))
    gap = bool(fc.get("ida_gap_at_da"))
    da_pred = _da_predictions(cfg, panel) if surprise or gap else None
    rows = []
    for gate in GATES:
        pairs = sorted((t for t in targets if gate in fc["gates"][t]), key=lambda t: t != "da")
        if not pairs:
            continue
        full = panel.features(gate)
        if surprise and gate != "da":
            full["da_surprise"] = full["da_d0"].to_numpy() - da_pred
        X = full.loc[:, full.notna().any()]
        for target in pairs:
            y = panel.target(target)
            nv = panel.naive(target, full)
            base = base_tr = None
            if target == NEXT:
                base = base_tr = nv
            elif target in PRICES[1:] and gate != "da":
                base = base_tr = full["da_d0"].to_numpy()
            elif gap and not quantiles and target in PRICES[1:]:
                base, base_tr = da_pred, panel.val["da"].ravel()
            yt = y - base_tr if base_tr is not None else y
            lo, hi = (fc.get("bounds") or {}).get(target, [None, None])
            for f0, f1 in folds:
                te = (day_col >= f0) & (day_col < f1)
                if not te.any():
                    continue
                tr = (day_col < f0 - embargo - timedelta(days=int(target == NEXT))) & ~np.isnan(yt)
                if window is not None:
                    tr &= day_col >= f0 - embargo - window
                pred = np.full(te.sum(), np.nan)
                qs = {}
                if quantiles and len(np.unique(day_col[tr])) >= int(fc["min_train_days"]):
                    off = base[te] if base is not None else 0.0
                    for q in quantiles:
                        m = LGBMRegressor(**{**params, "objective": "quantile", "alpha": q}).fit(X.loc[tr], yt[tr])
                        qs[f"q{round(q * 100)}"] = m.predict(X.loc[te]) + off
                elif len(np.unique(day_col[tr])) >= int(fc["min_train_days"]):
                    m = LGBMRegressor(**params).fit(X.loc[tr], yt[tr])
                    pred = m.predict(X.loc[te])
                    if base is not None:
                        pred = pred + base[te]
                    pred = np.clip(pred, lo if lo is not None else -np.inf, hi if hi is not None else np.inf)
                    if da_pred is not None and target == "da" and gate == "da":
                        da_pred[te] = pred
                rows.append(pd.DataFrame({"target": target, "gate": gate, "day": day_col[te].astype(str),
                                          "slot": slot_col[te], "actual": y[te], "pred": pred, "naive": nv[te], **qs}))
            if log:
                log(f"{target} @ {gate} done")
    out = pd.concat(rows, ignore_index=True)
    if save:
        path = quantiles_path(cfg) if quantiles else predictions_path(cfg)
        old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        if not old.empty:
            k = ["target", "gate", "day"]
            hit = old[k].astype(str).merge(out[k].astype(str).drop_duplicates(), how="left", indicator=True)["_merge"] == "both"
            old = old[~hit.to_numpy()]
        pd.concat([old, out], ignore_index=True).to_parquet(path, index=False)
    return out


def quantile_scores(q: pd.DataFrame) -> pd.DataFrame:
    """Pinball loss per level, share of actuals below each level, and the q10 to q90 width and coverage."""
    cols = sorted((c for c in q.columns if c.startswith("q") and c[1:].isdigit()), key=lambda c: int(c[1:]))
    rows = []
    for (t, g), x in q.dropna(subset=["actual"]).groupby(["target", "gate"]):
        r = {"target": t, "gate": g}
        for c in cols:
            lv = int(c[1:]) / 100.0
            ok = x[c].notna()
            e = x.loc[ok, "actual"] - x.loc[ok, c]
            r[f"pinball_{c}"] = float(np.mean(np.maximum(lv * e, (lv - 1) * e))) if ok.any() else np.nan
            r[f"below_{c}"] = float((e < 0).mean()) if ok.any() else np.nan
        if {"q10", "q90"} <= set(cols):
            ok = x["q10"].notna() & x["q90"].notna()
            a, lo, hi = x.loc[ok, "actual"], x.loc[ok, "q10"], x.loc[ok, "q90"]
            r["width_q10_q90"] = float((hi - lo).mean())
            r["inside_q10_q90"] = float(((a >= lo) & (a <= hi)).mean())
            r["below_q10"] = float((a < lo).mean())
            r["above_q90"] = float((a > hi).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def train_once(cfg, store, start, end, log=None) -> tuple:
    """Models trained once on all days before `start` predict start to end; earlier days keep the walk-forward predictions."""
    from .config import Config, _deep_merge
    new = walk_forward(cfg, store, start, end, log=log, save=False, folds=[(start, end + timedelta(days=1))])
    old = load_predictions(cfg)
    if not old.empty:
        old = old[pd.to_datetime(old["day"]).dt.date < start]
    out = pd.concat([old, new], ignore_index=True)
    live = Config(raw=_deep_merge(cfg.raw, {"forecast": {"predictions": "predictions_live.parquet"}}), base_dir=cfg.base_dir)
    out.to_parquet(predictions_path(live), index=False)
    return out, live


def accuracy(pred: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute error of the model and the naive forecast on common rows."""
    p = pred.dropna(subset=["actual", "pred", "naive"])
    g = p.assign(e_m=(p["pred"] - p["actual"]).abs(), e_n=(p["naive"] - p["actual"]).abs()).groupby(["target", "gate"], sort=False)
    out = g.agg(days=("day", "nunique"), mae_naive=("e_n", "mean"), mae_model=("e_m", "mean"),
                rmse_naive=("e_n", lambda e: float(np.sqrt((e ** 2).mean()))),
                rmse_model=("e_m", lambda e: float(np.sqrt((e ** 2).mean())))).reset_index()
    out["skill"] = 1 - out["mae_model"] / out["mae_naive"]
    return out
