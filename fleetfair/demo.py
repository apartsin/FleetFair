"""Synthetic fleet for examples and tests (no real data needed)."""
import numpy as np
import pandas as pd


def synthetic_fleet(n_vehicles=40, n_segments=60, weeks=26, trips_per_week=4, segments_per_trip=12, swap_rate=0.10,
                    wasteful_share=0.15, waste=0.15, seed=0):
    """Each driver d has a home vehicle d; in a share `swap_rate` of vehicle-weeks another driver takes the vehicle.
    Returns (visits, vehicle_attrs, truth) where truth holds each driver's true effect (log fuel per km, centred)."""
    rng = np.random.default_rng(seed)
    n = n_vehicles
    seg_cost = rng.normal(0, 0.25, n_segments)
    veh_type = pd.DataFrame({"weight_kg": rng.normal(1500, 200, n), "turbo": (rng.random(n) < 0.3).astype(float)},
                            index=[f"V{i:03d}" for i in range(n)])
    veh_dev = rng.normal(0, 0.05, n)
    veh_eff = 0.0004 * (veh_type.weight_kg.values - 1500) + 0.05 * veh_type.turbo.values + veh_dev
    style = rng.normal(0, 0.04, n) + waste * (rng.random(n) < wasteful_share)
    week_eff = rng.normal(0, 0.03, weeks)
    rows, tid = [], 0
    for v in range(n):
        for w in range(weeks):
            d = v
            if rng.random() < swap_rate:
                d = int(rng.integers(0, n - 1)); d += d >= v
            for _ in range(trips_per_week):
                segs = rng.choice(n_segments, segments_per_trip, replace=False)
                km = rng.uniform(0.1, 1.0, segments_per_trip)
                lf = np.log(0.08) + seg_cost[segs] + veh_eff[v] + style[d] + week_eff[w] + rng.normal(0, 0.15, segments_per_trip)
                for s, k, f in zip(segs, km, np.exp(lf) * km):
                    rows.append((tid, f"D{d:03d}", f"V{v:03d}", w, int(s), float(k), float(f)))
                tid += 1
    visits = pd.DataFrame(rows, columns=["trip", "driver", "vehicle", "week", "segment", "km", "fuel"])
    truth = pd.Series(style - style.mean(), index=[f"D{i:03d}" for i in range(n)], name="true_effect")
    return visits, veh_type, truth


def drive_loans(plan, n_segments=60, segments_per_trip=12, start_trip=10 ** 7, week=26, seed=1, **fleet_kw):
    """Simulate the trips of a loan plan in the same synthetic world (same seed as synthetic_fleet's default)."""
    base_seed = fleet_kw.pop("fleet_seed", 0)
    rng0 = np.random.default_rng(base_seed)
    n = fleet_kw.get("n_vehicles", 40)
    seg_cost = rng0.normal(0, 0.25, n_segments)
    wt = rng0.normal(1500, 200, n); tb = (rng0.random(n) < 0.3).astype(float); dev = rng0.normal(0, 0.05, n)
    veh_eff = 0.0004 * (wt - 1500) + 0.05 * tb + dev
    style = rng0.normal(0, 0.04, n) + fleet_kw.get("waste", 0.15) * (rng0.random(n) < fleet_kw.get("wasteful_share", 0.15))
    rng = np.random.default_rng(seed); rows = []; tid = start_trip
    for _, r in plan.iterrows():
        d, v = int(r.driver[1:]), int(r.vehicle[1:])
        for _ in range(int(r.trips)):
            segs = rng.choice(n_segments, segments_per_trip, replace=False); km = rng.uniform(0.1, 1.0, segments_per_trip)
            lf = np.log(0.08) + seg_cost[segs] + veh_eff[v] + style[d] + rng.normal(0, 0.15, segments_per_trip)
            for s, k, f in zip(segs, km, np.exp(lf) * km):
                rows.append((tid, r.driver, r.vehicle, week, int(s), float(k), float(f)))
            tid += 1
    return pd.DataFrame(rows, columns=["trip", "driver", "vehicle", "week", "segment", "km", "fuel"])
