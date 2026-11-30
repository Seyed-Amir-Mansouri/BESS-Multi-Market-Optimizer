"""Bid curves with a limit on the number of lines per period."""
import numpy as np
import pandas as pd

from bess.bids import curve


def test_curve_keeps_step_limit_and_total_quantity():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2026-08-08", periods=4, freq="15min", tz="UTC")
    P = rng.uniform(50, 200, (30, 4))
    Q = np.argsort(np.argsort(P, axis=0), axis=0) / 29.0 * 10.0 - 5.0
    lim = {"min": -500.0, "max": 4000.0}
    full = curve("da", idx, P, Q, lim)
    cut = curve("ida2", idx, P, Q, lim, max_steps=10)
    assert full.groupby("delivery_start").size().max() > 10
    assert cut.groupby("delivery_start").size().max() <= 10
    net = lambda b: (b["quantity_mw"] * b["side"].map({"sell": 1.0, "buy": -1.0})).groupby(b["delivery_start"]).sum()
    assert np.allclose(net(full), net(cut))


def test_forced_volume_restores_feasibility(cfg):
    import numpy as np
    from bess.battery import Battery
    from bess.bids import forced_volume
    bat = Battery.from_config(cfg)
    f = forced_volume(np.full(8, -5.0), bat.soc_max - 1.0, bat)
    assert (f >= 0).all() and f.sum() > 0
    f = forced_volume(np.full(8, 5.0), bat.soc_min + 1.0, bat)
    assert (f <= 0).all() and f.sum() < 0
    assert not forced_volume(np.zeros(8), 5.0, bat).any()


def test_curve_gives_every_step_a_limit_and_forced_volume_is_flagged():
    import numpy as np
    import pandas as pd
    from bess.bids import curve, with_forced
    idx = pd.date_range("2026-01-01", periods=2, freq="15min", tz="UTC")
    lim = {"min": -500.0, "max": 4000.0}
    P = np.array([[40.0, 40.0], [60.0, 60.0], [80.0, 80.0]])
    Q = np.array([[2.0, -3.0], [4.0, -1.0], [6.0, 0.0]])
    b = curve("ida1", idx, P, Q, lim, taking=False)
    assert b["price"].between(39.0, 81.0).all()
    f = with_forced(b, np.array([3.0, 0.0]), "ida1", idx, lim)
    forced = f[f["forced"]]
    assert len(forced) == 1 and forced["price"].iloc[0] == -500.0 and forced["quantity_mw"].iloc[0] == 3.0
    assert f.loc[f["delivery_start"] == idx[0], "quantity_mw"].sum() == 6.0
