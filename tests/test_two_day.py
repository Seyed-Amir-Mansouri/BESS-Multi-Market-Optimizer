from dataclasses import replace

import numpy as np

from bess.battery import Battery, Fees
from bess.optim import LP, next_day_value


def test_next_day_curve_matches_a_two_day_solve(cfg):
    bat, fees = replace(Battery.from_config(cfg), max_cycles=np.inf), Fees(0.0, 0.0, 0.0, 0.0)
    rng = np.random.default_rng(1)
    p1, p2 = 60 + rng.normal(0, 30, 96), 60 + rng.normal(0, 30, 96)
    socs = np.linspace(bat.soc_min, bat.soc_max, 41)
    v = next_day_value(p2, bat, fees, socs)
    n, dt = 96, 0.25
    lp = LP()
    c = lp.var(n, 0.0, bat.power, cost=(p1 + bat.deg_c) * dt)
    d = lp.var(n, 0.0, bat.power, cost=(-p1 + bat.deg_d) * dt)
    soc = lp.var(n + 1, bat.soc_min, bat.soc_max)
    lp.con([(1.0, soc[:1])], bat.soc_target, bat.soc_target)
    lp.con([(1.0, soc[1:]), (-1.0, soc[:-1]), (-bat.eta_c * dt, c), (dt / bat.eta_d, d)], 0.0, 0.0)
    seg = lp.var(40, 0.0, np.diff(socs), cost=-np.diff(v) / np.diff(socs))
    lp.row([(1.0, soc[n:]), (-1.0, seg)], socs[0], socs[0])
    joint = next_day_value(np.r_[p1, p2], bat, fees, np.array([bat.soc_target]))[0]
    assert abs(-lp.solve()[1] + v[0] - joint) < 1e-3 * abs(joint)
