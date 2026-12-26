"""High-level FleetFair interface: fit, report, plan swaps, update with new trips."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import (decide, expected_fuel, fit_split, plan_swaps, vehicles)

__all__ = ["FleetFair", "grid_segments"]


def grid_segments(lat, lon, heading_deg=None, cell_deg=0.0005):
    """Road-segment ids from GPS: a grid cell of `cell_deg` degrees (0.0005 deg is about 55 m x 41 m at 42 N),
    split into four heading directions when heading is given. Returns an int64 array."""
    la = np.floor(np.asarray(lat, float) / cell_deg).astype(np.int64)
    lo = np.floor(np.asarray(lon, float) / cell_deg).astype(np.int64)
    d = np.zeros_like(la) if heading_deg is None else (np.floor(((np.asarray(heading_deg, float) + 45) % 360) / 90)
                                                      .astype(np.int64) + 1)
    return la * 10_000_000_000 + (lo % 10_000_000) * 10 + d


class FleetFair:
    """Fair driver assessment from fleet telematics.

    fs = FleetFair(tolerance=0.10).fit(visits, vehicle_attrs)
    fs.drivers()        # flag / clear / open per driver with 90% interval
    fs.vehicles()       # vehicle effects (type + deviation)
    fs.segments()       # road-segment cost, from the expected-fuel model
    fs.plan_swaps(20)   # which loans to schedule next
    fs.update(new_visits)  # add the trips driven since (e.g. the planned loans) and refit

    visits columns: trip, driver, vehicle, week, segment, km, fuel (names configurable via `columns`).
    Effects are on log fuel per km; 0.10 is about 10.5% more fuel than the fleet-average driver.
    """

    def __init__(self, tolerance=0.10, level=0.90, mode="cautious", min_vehicles=5, min_visit_km=0.03,
                 columns=None, min_road_sharing=0.6):
        self.tolerance, self.level, self.mode = tolerance, level, mode
        self.min_vehicles, self.min_visit_km = min_vehicles, min_visit_km
        self.min_road_sharing = min_road_sharing
        self.columns = dict(trip="trip", driver="driver", vehicle="vehicle", week="week", segment="segment",
                            km="km", fuel="fuel")
        self.columns.update(columns or {})

    # ------------------------------------------------------------------------------------------------ fitting
    def fit(self, visits: pd.DataFrame, vehicle_attrs: pd.DataFrame | None = None):
        self.vehicle_attrs = vehicle_attrs
        self._visits = self._std(visits)
        self.trips_, self.segments_, self._model = expected_fuel(self._visits, min_visit_km=self.min_visit_km,
                                                                 min_vehicles=self.min_vehicles, return_model=True)
        self.fit_ = fit_split(self.trips_, vehicle_attrs)
        return self

    def update(self, new_visits: pd.DataFrame, refit_roads=False):
        """Add new trips and refit the driver/vehicle split. By default the road and week effects stay fixed
        (new trips are scored against the existing expected-fuel model; unseen segments are skipped, unseen weeks
        get effect 0). With refit_roads=True the expected-fuel model is refitted on all visits."""
        new = self._std(new_visits)
        if set(new.trip) & set(self._visits.trip):
            raise ValueError("new trips reuse existing trip ids")
        self._visits = pd.concat([self._visits, new], ignore_index=True)
        if refit_roads:
            self.trips_, self.segments_, self._model = expected_fuel(
                self._visits, min_visit_km=self.min_visit_km, min_vehicles=self.min_vehicles, return_model=True)
        else:
            self.trips_ = pd.concat([self.trips_, self._score_fixed(new)], ignore_index=True)
        self.fit_ = fit_split(self.trips_, self.vehicle_attrs)
        return self

    def _std(self, visits):
        c = self.columns
        V = visits.rename(columns={v: k for k, v in c.items()})
        miss = [k for k in c if k not in V.columns]
        if miss:
            raise ValueError(f"missing columns: {miss}")
        return V[list(c)].copy()

    def _score_fixed(self, new):
        """Trip residuals of new visits against the current road and week effects (no refit)."""
        V = new[(new.km >= self.min_visit_km) & (new.fuel > 0)].copy()
        seg, wk = self._model["segment"], self._model["week"]
        V = V[V.segment.isin(seg.index)]
        if V.empty:
            raise ValueError("none of the new visits is on a known road segment")
        y = np.log(V.fuel.values / V.km.values)
        z = y - seg.loc[V.segment].values - wk.reindex(V.week).fillna(0.0).values
        V["_wz"] = z * V.km.values
        T = V.groupby("trip", sort=True).agg(driver=("driver", "first"), vehicle=("vehicle", "first"),
                                             week=("week", "first"), km=("km", "sum"), _wz=("_wz", "sum")).reset_index()
        T["residual"] = T._wz / T.km
        return T.drop(columns="_wz")

    # ------------------------------------------------------------------------------------------------ outputs
    def road_sharing(self):
        """Per driver: the share of km driven by OTHER drivers on the segments this driver uses (km-weighted mean,
        0 to 1). At 0 the driver is alone on every segment: the road effects then absorb the driver's effect, and
        the estimate is near zero whatever the driver does. k equally active drivers per segment give 1 - 1/k."""
        V = self._visits
        V = V[(V.km >= self.min_visit_km) & (V.fuel > 0) & V.segment.isin(self._model["segment"].index)]
        g = V.groupby(["driver", "segment"], as_index=False).km.sum()
        others = 1.0 - g.km / g.groupby("segment").km.transform("sum")
        return (others * g.km).groupby(g.driver).sum() / g.groupby("driver").km.sum()

    def drivers(self):
        """One row per driver. A `clear` is changed to `open` when road_sharing is below min_road_sharing: too few
        other drivers use the same roads to tell a costly road from a wasteful driver. Flags are kept, because the
        road effects can only shrink a driver's excess this way."""
        d = decide(self.fit_, self.tolerance, self.level, self.mode)
        d["road_sharing"] = self.road_sharing().reindex(d.driver).values
        d["road_limited"] = ~(d.road_sharing >= self.min_road_sharing)
        d.loc[d.road_limited & (d.decision == "clear"), "decision"] = "open"
        return d

    def vehicles(self):
        return vehicles(self.fit_, self.mode, self.level)

    def segments(self):
        return self.segments_

    def plan_swaps(self, budget=20, block=5, goal="weighted", **kw):
        """goal="settle" (widest intervals first) or "find" (most likely above the tolerance first) lend only to the
        drivers that drivers() reports as open; repeat plan, drive, update in rounds. See core.plan_swaps."""
        if goal != "weighted" and "open_drivers" not in kw:
            kw["open_drivers"] = (self.drivers().set_index("driver").decision.reindex(self.fit_.driver_ids) == "open").values
        kw["goal"] = goal
        return plan_swaps(self.fit_, budget=budget, block=block, tolerance=self.tolerance, mode=self.mode, **kw)

    def summary(self):
        d = self.drivers()
        counts = d.decision.value_counts().reindex(["flag", "clear", "open"]).fillna(0).astype(int)
        return {"drivers": len(d), **counts.to_dict(), "settled_share": round(float((d.decision != "open").mean()), 3),
                "vehicles": self.fit_.n, "trips": len(self.trips_), "segments": len(self.segments_),
                "unlinked_drivers": int((d.link == "unlinked").sum()),
                "road_limited_drivers": int(d.road_limited.sum())}
