"""Reproduction check: the toolkit must give the paper's numbers on the Vehicle Energy Dataset.

Needs the paper repository (its scripts/ and data/processed/ from the paper pipeline). Point to it with the
FUELANOMALIES_ROOT environment variable:
    FUELANOMALIES_ROOT=/path/to/FuelAnomalies python examples/reproduce_paper.py [n_runs]

Checks (stated in advance):
  1. Stage 1: toolkit trip residuals equal the paper pipeline's (scripts/dcr_core.py) to 1e-9.
  2. Stage 2: toolkit driver estimates and sds equal dcr_core.fit in both modes to 1e-9 (seed 0, base world).
  3. Planner: toolkit plan equals the paper's DECISION planner (scripts/p147_planner_heldout.greedy) for 40 loans.
  4. Headline: over 100 runs of the base world (10% of weeks with swaps), the toolkit's cautious decisions total
     243 flags with 0 wrong and 16163 clears with 95 wrong (paper Section 6, P157 invariant).
"""
import os, sys, time
import numpy as np, pandas as pd

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("FUELANOMALIES_ROOT")
if not ROOT or not os.path.exists(os.path.join(ROOT, "scripts", "dcr_core.py")):
    sys.exit("set FUELANOMALIES_ROOT to the paper repository (with scripts/dcr_core.py and data/processed/)")
sys.path[:0] = [PKG, os.path.join(ROOT, "scripts")]
import fleetfair as F
import dcr_core as DC
import p157_decision_bands as P157
import p147_planner_heldout as P147

ok = True
def check(name, cond, detail=""):
    global ok; ok &= bool(cond); print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)

# 1. stage 1 on the real visits (each vehicle driven by its own driver here; drivers do not enter stage 1)
C = DC.C
visits = pd.DataFrame({"trip": list(zip(C.v, C.t)), "driver": C.v.values, "vehicle": C.v.values, "week": C.week.values,
                       "segment": C.cell.values, "km": C.km.values, "fuel": C.fuel.values})
visits["trip"] = C.v.values.astype(np.int64) * 1_000_000 + C.t.values.astype(np.int64)
trips, segs = F.expected_fuel(visits, min_vehicles=1)  # visits are already filtered by the paper pipeline
ref = DC.Tr.assign(trip=DC.Tr.v.astype(np.int64) * 1_000_000 + DC.Tr.t.astype(np.int64)).set_index("trip")
d1 = np.abs(trips.set_index("trip").residual - ref.z0.reindex(trips.trip).values).max()
check("stage 1 residuals equal", d1 < 1e-9 and len(trips) == DC.NT, f"max diff {d1:.2e}, trips {len(trips)} vs {DC.NT}")

# 2. stage 2 on a planted world
def toolkit_fit(drv, z, nD):
    T = pd.DataFrame({"driver": drv, "vehicle": DC.tcar, "km": DC.km, "residual": z})
    return F.fit_split(T, Z=DC.Z, vehicle_ids=np.arange(DC.n), driver_ids=np.arange(nD))
drv, nD, z, th = P157.truth_of(0)
fr = toolkit_fit(drv, z, nD); rr = DC.fit(drv, z, nD)
for mode, key in [("cautious", "CAUT"), ("sensitive", "SENS")]:
    de = np.abs(fr.modes[mode]["est"] - rr[key][0]).max(); ds = np.abs(fr.modes[mode]["sd"] - rr[key][1]).max()
    check(f"stage 2 {mode} equal", de < 1e-9 and ds < 1e-9, f"est {de:.2e}, sd {ds:.2e}")

# 3. planner
rp = DC.fit(drv, z, nD, keep=True); pc = rp["post_CAUT"]; est, sd = rp["CAUT"]
allowed = ~np.eye(DC.n, dtype=bool)
ref_plan = P147.greedy(pc["V"], pc["phi"], pc["ab"], pc["Ld"], 40,
                       lambda Ai: np.exp(-0.5 * ((est - DC.Tol) / np.maximum(sd, 1e-6)) ** 2), allowed, np.full(DC.n, 10 ** 6))
tk_plan = F.plan_swaps(fr, budget=40, block=5, allowed=allowed, block_km=float(np.median(DC.km)))
same = [tuple(x) for x in tk_plan[["driver", "vehicle"]].values] == ref_plan
check("planner plan equal", same, f"{len(tk_plan)} loans")

# 4. headline over n runs
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
tot = dict(flags=0, wrong_flags=0, clears=0, wrong_clears=0, drivers=0); t0 = time.time()
for seed in range(N):
    drv, nD, z, th = P157.truth_of(seed)
    D = F.decide(toolkit_fit(drv, z, nD), tolerance=0.10, level=0.90)
    f, c = (D.decision == "flag").values, (D.decision == "clear").values
    tot["flags"] += f.sum(); tot["wrong_flags"] += (f & (th < 0.10)).sum()
    tot["clears"] += c.sum(); tot["wrong_clears"] += (c & (th >= 0.10)).sum(); tot["drivers"] += nD
    if seed % 20 == 19: print(f"  run {seed + 1}/{N} ({time.time() - t0:.0f}s) {tot}", flush=True)
tot = {k: int(v) for k, v in tot.items()}
print("totals", tot, "settled share", round((tot["flags"] + tot["clears"]) / tot["drivers"], 3))
if N == 100:
    check("headline 243/0/16163/95", [tot[k] for k in ["flags", "wrong_flags", "clears", "wrong_clears"]] == [243, 0, 16163, 95])
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
