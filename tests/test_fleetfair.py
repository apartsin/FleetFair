"""Unit tests on synthetic fleets (no real data). Run: python -m pytest tests -q"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fleetfair import FleetFair, grid_segments
from fleetfair.demo import synthetic_fleet, drive_loans

V, A, TRUTH = synthetic_fleet(seed=0)
FS = FleetFair(tolerance=0.10).fit(V, A)


def test_outputs_shape():
    d = FS.drivers()
    assert len(d) == 40 and set(d.decision) <= {"flag", "clear", "open"}
    assert (d.lower <= d.estimate).all() and (d.estimate <= d.upper).all()
    assert len(FS.vehicles()) == 40 and len(FS.segments()) == 60


def test_no_wrong_flags_on_synthetic():
    d = FS.drivers().set_index("driver").join(TRUTH)
    flagged = d[d.decision == "flag"]
    assert (flagged.true_effect >= 0.10 - 0.05).all()   # flags land near or above the tolerance


def test_no_swaps_means_unlinked():
    v0, a0, _ = synthetic_fleet(seed=3, swap_rate=0.0)
    d = FleetFair().fit(v0, a0).drivers()
    assert (d.link == "unlinked").all()


def test_no_waste_no_flags():
    v0, a0, _ = synthetic_fleet(seed=4, wasteful_share=0.0)
    d = FleetFair().fit(v0, a0).drivers()
    assert (d.decision != "flag").all()


def test_fixed_road_scoring_reproduces_fit():
    """Scoring the original visits against the fixed road model must give the fitted trip residuals."""
    sub = V[V.trip < 200].copy()
    sc = FS._score_fixed(sub).set_index("trip").residual
    ref = FS.trips_.set_index("trip").residual.reindex(sc.index)
    assert np.abs(sc - ref).max() < 1e-12


def test_plan_and_update_narrow_intervals():
    fs = FleetFair(tolerance=0.10).fit(V, A)
    before = fs.drivers()
    plan = fs.plan_swaps(budget=20, block=5)
    assert len(plan) == 20
    homes = before.set_index("driver").home_vehicle
    assert all(homes[r.driver] != r.vehicle for r in plan.itertuples())   # never lends a driver its own vehicle
    fs.update(drive_loans(plan))
    after = fs.drivers()
    targeted = plan.driver.unique()
    sd0 = before.set_index("driver").sd[targeted].mean(); sd1 = after.set_index("driver").sd[targeted].mean()
    assert sd1 < sd0
    assert (after.decision == "open").sum() <= (before.decision == "open").sum()


def test_depots_respected():
    dep = {f"D{i:03d}": i % 4 for i in range(40)}; vdep = {f"V{i:03d}": i % 4 for i in range(40)}
    plan = FS.plan_swaps(budget=10, driver_depot=dep, vehicle_depot=vdep)
    assert all(dep[r.driver] == vdep[r.vehicle] for r in plan.itertuples())


def test_grid_segments_directions():
    s = grid_segments([42.3, 42.3, 42.3, 42.3], [-83.7] * 4, [0, 90, 180, 270])
    assert len(set(s)) == 4
    assert len(set(grid_segments([42.3, 42.3], [-83.7, -83.7]))) == 1
