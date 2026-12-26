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


def test_goals_lend_only_to_open_drivers_in_order():
    d = FS.drivers().set_index("driver"); op = d[d.decision == "open"]
    for goal, key in [("settle", op.sd), ("find", (op.estimate - 0.10) / op.sd)]:
        plan = FS.plan_swaps(budget=len(op), block=5, goal=goal)
        assert list(plan.driver) == list(key.sort_values(ascending=False, kind="stable").index)
        assert plan.vehicle.value_counts().max() <= 2
        assert all(d.home_vehicle[r.driver] != r.vehicle for r in plan.itertuples())


def test_rounds_drop_settled_drivers():
    fs = FleetFair(tolerance=0.10).fit(V, A)
    for k in range(3):
        d = fs.drivers().set_index("driver"); plan = fs.plan_swaps(budget=5, goal="settle")
        assert (d.decision[plan.driver] == "open").all()
        new = drive_loans(plan).copy(); new["trip"] = new.trip + 1_000_000 * (k + 1); fs.update(new)


def test_depots_respected():
    dep = {f"D{i:03d}": i % 4 for i in range(40)}; vdep = {f"V{i:03d}": i % 4 for i in range(40)}
    plan = FS.plan_swaps(budget=10, driver_depot=dep, vehicle_depot=vdep)
    assert all(dep[r.driver] == vdep[r.vehicle] for r in plan.itertuples())


def test_grid_segments_directions():
    s = grid_segments([42.3, 42.3, 42.3, 42.3], [-83.7] * 4, [0, 90, 180, 270])
    assert len(set(s)) == 4
    assert len(set(grid_segments([42.3, 42.3], [-83.7, -83.7]))) == 1


def _private_roads(drivers_per_segment, seed=0, n=20, segs=60):
    """Fleet with swaps where each segment is open to a fixed number of drivers; driver 0 wastes 30%."""
    rng = np.random.default_rng(seed); access = [rng.choice(n, drivers_per_segment, replace=False) for _ in range(segs)]
    road, veh = rng.normal(0, 0.2, segs), rng.normal(0, 0.1, n); rows = []; trip = 0
    for d in range(n):
        mine = [s for s in range(segs) if d in access[s]] or [segs + d]
        for k in range(30):
            v = d if rng.random() < 0.7 else int(rng.integers(n)); trip += 1; e = rng.normal(0, 0.08)
            for s in rng.choice(mine, 10):
                lf = (road[s] if s < segs else 0) + veh[v] + (np.log(1.3) if d == 0 else 0) + e + rng.normal(0, 0.2)
                rows.append((trip, d, v, k // 5, s, 0.2, 0.2 * np.exp(lf)))
    return pd.DataFrame(rows, columns=["trip", "driver", "vehicle", "week", "segment", "km", "fuel"])


def test_private_roads_never_clear():
    """Alone on their roads, a 30% wasteful driver looks average: the answer must be open, never clear."""
    for seed in range(3):
        fs = FleetFair(min_vehicles=1).fit(_private_roads(1, seed)); d = fs.drivers().set_index("driver")
        assert d.road_sharing.max() < 1e-9 and d.road_limited.all() and (d.decision == "open").all()
        assert fs.summary()["road_limited_drivers"] == len(d)
        raw = FleetFair(min_vehicles=1, min_road_sharing=0.0).fit(_private_roads(1, seed)).drivers().set_index("driver")
        assert raw.decision[0] == "clear"     # what the guard prevents


def test_shared_roads_unaffected():
    d = FS.drivers(); assert not d.road_limited.any()
    d = FleetFair().fit(_private_roads(20)).drivers().set_index("driver")
    assert d.decision[0] == "flag" and abs(d.road_sharing.mean() - 0.95) < 0.02


def test_guard_after_update():
    v = _private_roads(20); fs = FleetFair().fit(v[v.trip <= 500]); fs.update(v[v.trip > 500])
    assert fs.road_sharing().between(0, 1).all() and len(fs.drivers()) == len(fs.road_sharing())


def _spread_fleet(n=60, seed=0):
    """Drivers differ a lot (sd 0.30), vehicles little; driver 0 keeps vehicle 0 and nobody else drives it."""
    rng = np.random.default_rng(seed); dr = rng.normal(0, 0.30, n); dr[0] = 1.2; veh = rng.normal(0, 0.05, n); rows = []; t = 0
    for d in range(n):
        for k in range(20):
            v = d if d == 0 or rng.random() > 0.3 else int(rng.integers(1, n)); t += 1
            for s in rng.choice(40, 8, replace=False): rows.append((t, d, v, k // 5, int(s), 0.3, 0.3 * np.exp(dr[d] + veh[v] + rng.normal(0, 0.1))))
    return pd.DataFrame(rows, columns=["trip", "driver", "vehicle", "week", "segment", "km", "fuel"])


def test_unlinked_never_flagged():
    d = FleetFair().fit(_spread_fleet()).drivers().set_index("driver")
    assert d.link[0] == "unlinked" and d.lower[0] > 0.10     # the interval alone would flag this driver
    assert d.decision[0] == "open" and (d[d.link != "unlinked"].decision == "flag").any()
