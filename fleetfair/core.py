"""FleetFair core: expected-fuel model, driver/vehicle split, three-way decisions and swap planning.

Stage 1 (expected fuel): log fuel per km of each road-segment visit = segment + vehicle + week effects, fitted by
km-weighted ridge regression (alternating updates). The trip residual is the km-weighted mean, over the trip's visits,
of (log fuel per km - segment effect - week effect); the vehicle part stays in the residual and is split from the
driver part in stage 2.

Stage 2 (driver/vehicle split): trip residual = intercept + vehicle-type effects + vehicle deviation + driver effect,
fitted with trip weights 1 / (a + b / km). Two modes:
  cautious  (default) crossed random effects: driver and vehicle-deviation variances both estimated by EM.
  sensitive vehicle-deviation variance by EM, near-flat driver prior; a driver is scored only if its interval is narrow
            (sd <= 0.05), it has at least one trip away from its home vehicle and its home vehicle has at least one
            visitor trip.
Driver effects are contrasts with the fleet-average driver.

Decisions: flag if the lower interval bound exceeds the tolerance, clear if the upper bound is below it, else open.
A driver without a swap link to another driver is never flagged: nothing in the data separates driver from vehicle.

Planner: greedy choice of vehicle loans (driver d drives vehicle c for a block of trips) that most reduce the
posterior variance of drivers near the tolerance, each driver weighted by exp(-((estimate - tolerance) / sd)^2 / 2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm

__all__ = ["expected_fuel", "vehicle_type_matrix", "fit_split", "decide", "plan_swaps", "link_groups"]


# ----------------------------------------------------------------------------------------------------------- stage 1
def _ridge_effects(y, groups, lams, wts, iters=30):
    sizes = [int(g.max()) + 1 for g in groups]
    eff = [np.zeros(s) for s in sizes]
    r = y - np.average(y, weights=wts)
    for _ in range(iters):
        for j, g in enumerate(groups):
            part = r + eff[j][g]
            new = np.bincount(g, part * wts, sizes[j]) / (np.bincount(g, wts, sizes[j]) + lams[j])
            r = part - new[g]
            eff[j] = new
    return eff


def expected_fuel(visits: pd.DataFrame, *, trip="trip", driver="driver", vehicle="vehicle", week="week",
                  segment="segment", km="km", fuel="fuel", min_visit_km=0.03, min_vehicles=5,
                  ridge=(0.2, 1.0, 1.0), iters=30, return_model=False):
    """Fit the expected-fuel model on road-segment visits and return (trips, segments).

    visits: one row per visit of a trip to a road segment, with columns for trip id, driver, vehicle, week (any
    hashable period label), segment id, distance in km and fuel used (any unit, e.g. litres).
    trips: one row per trip with driver, vehicle, week, km and `residual` (log fuel per km above the expected value
    for its segments and week; includes the vehicle part).
    segments: segment effect on log fuel per km (relative to the average segment), with percent and visit counts.
    """
    need = [trip, driver, vehicle, week, segment, km, fuel]
    miss = [c for c in need if c not in visits.columns]
    if miss:
        raise ValueError(f"missing columns: {miss}")
    V = visits[need].copy()
    V = V[(V[km] >= min_visit_km) & (V[fuel] > 0)]
    nveh = V.groupby(segment)[vehicle].nunique()
    V = V[V[segment].map(nveh) >= min_vehicles].reset_index(drop=True)
    if V.empty:
        raise ValueError(
            f"no visits left after filtering: no road segment was driven by at least {min_vehicles} vehicles. The "
            "method needs roads shared by several drivers; use coarser segments or more trips. Lowering min_vehicles "
            "makes the fit run, but where few drivers share a road the road effect hides a driver's waste, so "
            "FleetFair.drivers() reports such drivers as open, not clear.")
    per_trip = V.groupby(trip)[[driver, vehicle, week]].nunique()
    if (per_trip > 1).any().any():
        raise ValueError("each trip must have a single driver, vehicle and week")
    y = np.log(V[fuel].values / V[km].values)
    wv = V[km].values.astype(float)
    si, seg_lab = pd.factorize(V[segment])
    vi, _ = pd.factorize(V[vehicle])
    wi, week_lab = pd.factorize(V[week])
    es, _, ew = _ridge_effects(y, [si, vi, wi], list(ridge), wv, iters)
    z = y - es[si] - ew[wi]
    V["_wz"] = z * wv
    T = V.groupby(trip, sort=True).agg(driver=(driver, "first"), vehicle=(vehicle, "first"), week=(week, "first"),
                                       km=(km, "sum"), _wz=("_wz", "sum")).reset_index().rename(columns={trip: "trip"})
    T["residual"] = T["_wz"] / T["km"]
    T = T.drop(columns="_wz")
    S = pd.DataFrame({"segment": seg_lab, "effect": es - np.average(es, weights=np.bincount(si, wv))})
    S["percent"] = 100 * (np.exp(S["effect"]) - 1)
    S["visits"] = np.bincount(si); S["vehicles"] = V.groupby(si)[vehicle].nunique().values
    S["km"] = np.bincount(si, wv)
    S = S.sort_values("effect", ascending=False).reset_index(drop=True)
    if return_model:
        model = {"segment": pd.Series(es, index=seg_lab), "week": pd.Series(ew, index=week_lab)}
        return T, S, model
    return T, S


# ----------------------------------------------------------------------------------------------------------- stage 2
def vehicle_type_matrix(attrs: pd.DataFrame | None, vehicles) -> np.ndarray:
    """Vehicle-type design matrix. Continuous columns (more than two distinct values) are standardised and get a
    missing-value indicator; binary columns are used as given (missing -> 0); constant columns are dropped."""
    if attrs is None or attrs.shape[1] == 0:
        return np.zeros((len(vehicles), 0))
    A = attrs.reindex(vehicles).astype(float)
    cont = [c for c in A.columns if A[c].nunique(dropna=True) > 2]
    out = A.copy()
    for c in cont:
        out[c + "_na"] = A[c].isna().astype(float)
        out[c] = ((A[c] - A[c].mean()) / A[c].std()).fillna(0.0)
    out = out.fillna(0.0)
    out = out.loc[:, out.std() > 0]
    return out.values


class SplitFit:
    """Result of fit_split: index maps, posterior means/covariances for both modes and the design needed by the
    planner."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def drivers(self, mode="cautious"):
        est, sd = self.modes[mode]["est"], self.modes[mode]["sd"]
        return pd.DataFrame({"driver": self.driver_ids, "estimate": est, "sd": sd})


def fit_split(trips: pd.DataFrame, vehicle_attrs: pd.DataFrame | None = None, *, Z: np.ndarray | None = None,
              driver_ids=None, vehicle_ids=None, em_iters=15, driver_ridge=1.0) -> SplitFit:
    """Split trip residuals into vehicle and driver effects (both modes). trips needs driver, vehicle, km, residual.
    Z (optional) overrides the vehicle-type matrix built from vehicle_attrs; rows follow vehicle_ids."""
    vehicle_ids = np.sort(trips["vehicle"].unique()) if vehicle_ids is None else np.asarray(vehicle_ids)
    driver_ids = np.sort(trips["driver"].unique()) if driver_ids is None else np.asarray(driver_ids)
    vmap = pd.Series(np.arange(len(vehicle_ids)), index=vehicle_ids)
    dmap = pd.Series(np.arange(len(driver_ids)), index=driver_ids)
    tcar = vmap.loc[trips["vehicle"].values].values
    drv = dmap.loc[trips["driver"].values].values
    km_ = trips["km"].values.astype(float)
    z = trips["residual"].values.astype(float)
    Z = vehicle_type_matrix(vehicle_attrs, vehicle_ids) if Z is None else np.asarray(Z, float)
    n, nD, q = len(vehicle_ids), len(driver_ids), Z.shape[1]
    NT, p = len(z), 1 + q + n + nD
    fixed = np.r_[1e-6, np.full(q, 1e-6)]
    pid = tcar.astype(np.int64) * nD + drv
    up, inv = np.unique(pid, return_inverse=True)
    pc, pd_ = up // nD, up % nD
    nP = len(up)
    Xp = np.zeros((nP, p)); Xp[:, 0] = 1; Xp[:, 1:1 + q] = Z[pc]
    Xp[np.arange(nP), 1 + q + pc] = 1; Xp[np.arange(nP), 1 + q + n + pd_] = 1
    Ld = np.zeros((nD, p)); Ld[:, 1 + q + n:] = np.eye(nD) - 1.0 / nD

    def post(wt, prec):
        W = np.bincount(inv, wt, nP); WZ = np.bincount(inv, wt * z, nP)
        A = Xp.T @ (Xp * W[:, None]) + np.diag(prec)
        Vc = np.linalg.inv(A); b = Vc @ (Xp.T @ WZ)
        return b, Vc, (Xp @ b)[inv]

    b, Vc, pr = post(km_, np.r_[fixed, np.full(n + nD, driver_ridge)])
    res = z - pr
    ab = np.linalg.lstsq(np.c_[np.ones(NT), 1 / km_], res ** 2, rcond=None)[0]
    bw = 1 / np.clip(ab[0] + ab[1] / km_, 1e-6, None)
    modes = {}
    car_sl, drv_sl = slice(1 + q, 1 + q + n), slice(1 + q + n, p)
    # sensitive
    phi, tcv = 1.0, 0.05
    for _ in range(em_iters):
        b, Vc, pr = post(bw / phi, np.r_[fixed, np.full(n, 1 / tcv), np.full(nD, driver_ridge / phi)]); res = z - pr
        phi = float(np.sum(bw * res ** 2) / (NT - p)); dg = np.diag(Vc)
        tcv = max(float(np.mean(b[car_sl] ** 2 + dg[car_sl])), 1e-5)
    modes["sensitive"] = dict(b=b, V=Vc, phi=phi, tau_vehicle=tcv)
    # cautious
    phi, tcv, tdv = 1.0, 0.05, 0.01
    for _ in range(em_iters):
        b, Vc, pr = post(bw / phi, np.r_[fixed, np.full(n, 1 / tcv), np.full(nD, 1 / tdv)]); res = z - pr
        phi = float(np.sum(bw * res ** 2) / (NT - p)); dg = np.diag(Vc)
        tcv = max(float(np.mean(b[car_sl] ** 2 + dg[car_sl])), 1e-5)
        tdv = max(float(np.mean(b[drv_sl] ** 2 + dg[drv_sl])), 1e-5)
    modes["cautious"] = dict(b=b, V=Vc, phi=phi, tau_vehicle=tcv, tau_driver=tdv)
    # vehicle totals (type + deviation), centred on the fleet-average vehicle
    Lv = np.zeros((n, p)); Lv[:, 1:1 + q] = Z - Z.mean(0); Lv[:, car_sl] = np.eye(n) - 1.0 / n
    for m in modes.values():
        m["est"] = Ld @ m["b"]; m["sd"] = np.sqrt(np.einsum("ij,jk,ik->i", Ld, m["V"], Ld))
        m["veh_est"] = Lv @ m["b"]; m["veh_sd"] = np.sqrt(np.einsum("ij,jk,ik->i", Lv, m["V"], Lv))
    # home vehicle = the vehicle with the most km for each driver
    kmdv = np.zeros((nD, n)); np.add.at(kmdv, (drv, tcar), km_)
    home = kmdv.argmax(1)
    return SplitFit(modes=modes, driver_ids=driver_ids, vehicle_ids=vehicle_ids, drv=drv, tcar=tcar, km=km_, Z=Z,
                    n=n, nD=nD, q=q, p=p, ab=ab, Ld=Ld, home=home, kmdv=kmdv)


def link_groups(fit: SplitFit) -> np.ndarray:
    """How vehicle swaps link each driver: 'main' (largest connected group of drivers and vehicles), 'small'
    (a smaller group with other drivers), or 'unlinked' (no other driver shares a vehicle with this driver's group,
    so a verdict rests on the prior)."""
    n, nD = fit.n, fit.nD
    pairs = np.unique(np.c_[fit.drv, fit.tcar], axis=0)
    G = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], nD + pairs[:, 1])), shape=(nD + n, nD + n))
    _, lab = connected_components(G, directed=False)
    dl = lab[:nD]
    counts = np.bincount(dl, minlength=lab.max() + 1)
    main = counts.argmax()
    return np.where(counts[dl] <= 1, "unlinked", np.where(dl == main, "main", "small"))


def _zcrit(level):
    return round(float(norm.ppf(0.5 + level / 2)), 3)


def decide(fit: SplitFit, tolerance=0.10, level=0.90, mode="cautious") -> pd.DataFrame:
    """Three-way decision per driver: flag (lower bound > tolerance), clear (upper bound < tolerance) or open.
    A driver whose link is 'unlinked' is never flagged (open instead): no swap separates the driver from the vehicle.
    In sensitive mode, drivers that fail the scoring rule are left open."""
    m = fit.modes[mode]; zc = _zcrit(level)
    est, sd = m["est"], m["sd"]
    lo, hi = est - zc * sd, est + zc * sd
    if mode == "sensitive":
        nD = fit.nD
        away = np.bincount(fit.drv[fit.tcar != fit.home[fit.drv]], minlength=nD)
        visitors = np.array([((fit.tcar == fit.home[d]) & (fit.drv != d)).sum() for d in range(nD)])
        scored = (sd <= 0.05) & (away >= 1) & (visitors >= 1)
    else:
        scored = np.ones(fit.nD, bool)
    link = link_groups(fit); linked = link != "unlinked"
    dec = np.where(scored & linked & (lo > tolerance), "flag", np.where(scored & (hi < tolerance), "clear", "open"))
    out = pd.DataFrame({"driver": fit.driver_ids, "estimate": est, "lower": lo, "upper": hi, "sd": sd,
                        "decision": dec, "link": link,
                        "trips": np.bincount(fit.drv, minlength=fit.nD),
                        "km": np.bincount(fit.drv, fit.km, fit.nD), "home_vehicle": fit.vehicle_ids[fit.home]})
    out["percent"] = 100 * (np.exp(out["estimate"]) - 1)
    return out


def vehicles(fit: SplitFit, mode="cautious", level=0.90) -> pd.DataFrame:
    m = fit.modes[mode]; zc = _zcrit(level)
    out = pd.DataFrame({"vehicle": fit.vehicle_ids, "estimate": m["veh_est"], "sd": m["veh_sd"]})
    out["lower"] = out.estimate - zc * out.sd; out["upper"] = out.estimate + zc * out.sd
    out["percent"] = 100 * (np.exp(out.estimate) - 1)
    out["drivers"] = (fit.kmdv > 0).sum(0); out["km"] = fit.kmdv.sum(0)
    return out.sort_values("estimate", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------------------- planner
def plan_swaps(fit: SplitFit, budget=20, block=5, tolerance=0.10, mode="cautious", allowed=None,
               driver_depot=None, vehicle_depot=None, max_blocks_per_vehicle=None, block_km=None, goal="weighted",
               open_drivers=None) -> pd.DataFrame:
    """Greedy plan of `budget` loans; each loan = driver d drives vehicle c for `block` trips.

    allowed: optional boolean array (drivers x vehicles). By default every pair except a driver's own home vehicle.
    driver_depot / vehicle_depot: optional mappings (id -> depot); loans then stay inside a depot.
    goal: "weighted" (default) reduces the uncertainty that matters most near the tolerance, planned in one go;
      "settle" lends to open drivers with the widest intervals first; "find" lends to open drivers most likely to be
      above the tolerance first. For "settle" and "find" each driver gets the allowed vehicle whose effect is best
      known, at most two loans per vehicle unless max_blocks_per_vehicle says otherwise. Plan a part of the budget,
      drive it, update() and plan again: settled drivers then drop out.
    open_drivers: optional boolean array (drivers); by default the drivers whose 90% interval contains the tolerance.
    block_km: typical trip length used to value a planned trip (default: median trip km).
    Returns one row per loan with the planner's score (weighted variance reduction, or the driver's priority)."""
    if goal not in ("weighted", "settle", "find"):
        raise ValueError("goal must be 'weighted', 'settle' or 'find'")
    m = fit.modes[mode]; n, nD, q, p, Z = fit.n, fit.nD, fit.q, fit.p, fit.Z
    if allowed is None:
        allowed = np.ones((nD, n), bool); allowed[np.arange(nD), fit.home] = False
    allowed = np.asarray(allowed, bool).copy()
    if driver_depot is not None and vehicle_depot is not None:
        dd = pd.Series(driver_depot).reindex(fit.driver_ids).values
        vd = pd.Series(vehicle_depot).reindex(fit.vehicle_ids).values
        allowed &= dd[:, None] == vd[None, :]
    if goal != "weighted":
        return _plan_by_priority(fit, m, allowed, budget, block, tolerance, goal,
                                 2 if max_blocks_per_vehicle is None else max_blocks_per_vehicle, open_drivers)
    rem = np.full(n, np.inf if max_blocks_per_vehicle is None else max_blocks_per_vehicle * block, float)
    km0 = float(np.median(fit.km)) if block_km is None else float(block_km)
    ab, phi, Ld = fit.ab, m["phi"], fit.Ld
    wb = block / max(ab[0] + ab[1] / km0, 1e-6) / phi
    est, sd = m["est"], m["sd"]
    wts = np.exp(-0.5 * ((est - tolerance) / np.maximum(sd, 1e-6)) ** 2)
    sq = np.sqrt(wts)
    Ai = m["V"].copy(); xc = np.c_[np.ones(n), Z, np.eye(n)]; acts = []
    for step in range(budget):
        G = Ai[:, [0]] + Ai[:, 1:1 + q] @ Z.T + Ai[:, 1 + q:1 + q + n]; Dm = Ai[:, 1 + q + n:]
        LG = sq[:, None] * (Ld @ G); LD = sq[:, None] * (Ld @ Dm)
        num = (LG ** 2).sum(0)[None, :] + (LD ** 2).sum(0)[:, None] + 2 * LD.T @ LG
        qc = np.einsum("cj,jc->c", xc, G[:1 + q + n, :]); qd = 2 * G[1 + q + n:, :] + np.diag(Ai)[1 + q + n:][:, None]
        sc = num / (1 / wb + qc[None, :] + qd); sc[~allowed] = -1; sc[:, rem < block] = -1
        if sc.max() <= 0:
            break
        d, c = np.unravel_index(np.argmax(sc), sc.shape)
        acts.append((step + 1, fit.driver_ids[d], fit.vehicle_ids[c], block, float(sc[d, c])))
        rem[c] -= block
        x = np.zeros(p); x[0] = 1; x[1:1 + q] = Z[c]; x[1 + q + c] = 1; x[1 + q + n + d] = 1
        Ax = Ai @ x; Ai -= np.outer(Ax, Ax) * wb / (1 + wb * x @ Ax)
    return pd.DataFrame(acts, columns=["step", "driver", "vehicle", "trips", "score"])


def _plan_by_priority(fit, m, allowed, budget, block, tolerance, goal, max_blocks, open_drivers=None):
    """Open drivers in order of priority, one loan each per pass, each with the best-known allowed vehicle."""
    est, sd = m["est"], m["sd"]
    if open_drivers is None:
        open_drivers = ~(est - 1.645 * sd > tolerance) & ~(est + 1.645 * sd < tolerance)
    key = sd if goal == "settle" else (est - tolerance) / np.maximum(sd, 1e-9)
    ids = np.where(np.asarray(open_drivers, bool))[0]; order = ids[np.argsort(-key[ids], kind="stable")]
    known = np.diag(m["V"])[1 + fit.q:1 + fit.q + fit.n]
    left = np.broadcast_to(np.asarray(max_blocks), (fit.n,)).copy(); acts = []; i = stalled = 0
    while len(order) and len(acts) < budget and stalled < len(order):
        d = order[i % len(order)]; i += 1
        cand = np.where(allowed[d] & (left >= 1))[0]
        if len(cand) == 0:
            stalled += 1; continue
        c = cand[np.argmin(known[cand])]; left[c] -= 1; stalled = 0
        acts.append((len(acts) + 1, fit.driver_ids[d], fit.vehicle_ids[c], block, float(key[d])))
    return pd.DataFrame(acts, columns=["step", "driver", "vehicle", "trips", "score"])
