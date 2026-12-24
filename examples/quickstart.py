"""Quickstart on a synthetic fleet: fit, report, plan swaps, drive them, update.
Run: python examples/quickstart.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fleetfair import FleetFair
from fleetfair.demo import synthetic_fleet, drive_loans

visits, vehicle_attrs, truth = synthetic_fleet(seed=0)          # replace with your own visits table
print(visits.head(), "\n")

fs = FleetFair(tolerance=0.10).fit(visits, vehicle_attrs)
print("before swaps:", fs.summary())
print(fs.drivers().sort_values("estimate", ascending=False).head(8).round(3).to_string(index=False), "\n")

plan = fs.plan_swaps(budget=20, block=5)                         # 20 loans of 5 trips each
print("planned loans:\n", plan.head(10).to_string(index=False), "\n")

fs.update(drive_loans(plan))                                     # in practice: the trips actually driven on the loans
print("after swaps: ", fs.summary())
d = fs.drivers().set_index("driver").join(truth)
print("flagged drivers with their true effect:\n", d[d.decision == "flag"][["estimate", "lower", "true_effect"]].round(3))

fs.drivers().to_csv("fleetfair_drivers.csv", index=False)
print("\nwrote fleetfair_drivers.csv")
