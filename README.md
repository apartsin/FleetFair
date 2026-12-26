# FleetFair

Find drivers who waste fuel without blaming them for their vehicles or routes, and plan which vehicle swaps would
settle the cases the data cannot yet decide.

Companion code to *Driver, Vehicle or Route? FleetFair, an Open-Source Toolkit for Deciding When to Flag High Fuel Use* (Apartsin and Aperstein).

## What it does

1. **Expected fuel.** Fits the usual fuel use of every road segment, vehicle and week from all trips, so a driver on
   hard roads is not blamed for the roads.
2. **Driver or vehicle.** Uses the weeks in which vehicles change hands to separate each driver's effect from the
   vehicle's, with a 90% interval.
3. **Three answers per driver.** `flag` (uses more fuel than the tolerance you set), `clear`, or `open` (not yet
   decided). Each driver also gets a link label: `main`, `small` or `unlinked` (no swap connects this driver to
   others). An `unlinked` driver is never flagged, since nothing separates the driver from the vehicle; a `clear` for
   such a driver rests on the prior.
4. **Swap plan.** Lists which driver should drive which vehicle for a few trips. Choose a goal: `settle` as many open
   drivers as possible, or `find` drivers above the tolerance first. Plan in rounds: settled drivers then drop out.
5. **Update.** Add the trips driven since (for example the planned loans) and refit.

Effects are on log fuel per km: a tolerance of 0.10 is about 10.5% more fuel than the fleet-average driver.

## Input

One table with a row per visit of a trip to a road segment:

| column | meaning |
|---|---|
| `trip` | trip id |
| `driver` | driver id (any label) |
| `vehicle` | vehicle id (any label) |
| `week` | period label (week number, ISO week, ...) |
| `segment` | road segment id (map-matched link id, or `grid_segments(lat, lon, heading)`) |
| `km` | distance of the visit |
| `fuel` | fuel used on the visit (litres or any fixed unit) |

Optional: a vehicle table indexed by vehicle id with numeric columns (weight, engine size, turbo 0/1, ...).
Column names can be remapped with `FleetFair(columns={"driver": "driver_id", ...})`.

If you only have GPS points, `grid_segments(lat, lon, heading_deg)` gives segment ids on a 0.0005 degree grid
(about 55 m) split into four directions, as in the paper.

## Use

```python
from fleetfair import FleetFair

fs = FleetFair(tolerance=0.10).fit(visits, vehicle_attrs)   # vehicle_attrs optional
fs.summary()              # counts of flag / clear / open
fs.drivers()              # one row per driver: estimate, 90% interval, decision, link, home vehicle
fs.vehicles()             # vehicle effects (type + deviation)
fs.segments()             # road-segment cost relative to the average segment
for round in range(4):    # e.g. four rounds of 20 loans
    plan = fs.plan_swaps(budget=20, block=5, goal="settle")   # or goal="find"; depots: driver_depot=..., vehicle_depot=...
    # ... drive the loans, collect the new visits ...
    fs.update(new_visits) # road model kept fixed by default; refit_roads=True refits it
fs.drivers().to_csv("drivers.csv", index=False)
```

Options: `mode="cautious"` (default; crossed random effects, fewer wrong flags) or `mode="sensitive"` (flags more,
scores only drivers with narrow intervals and away/visitor trips); `level=0.90`; `min_vehicles=5` (segments driven by
fewer vehicles are dropped);
`min_road_sharing=0.6` (see Limits).

## Try it

```bash
pip install git+https://github.com/apartsin/FleetFair
# or, from a clone:
pip install -e .
python examples/quickstart.py        # synthetic fleet: fit, plan, drive, update
python -m pytest tests -q            # unit tests on synthetic fleets
```

Requires Python 3.9+, NumPy, pandas and SciPy.

`examples/reproduce_paper.py` checks that FleetFair matches the paper's analysis code exactly on the Vehicle Energy
Dataset: trip residuals, driver estimates in both modes, the swap plan, and the 100-run headline (243 flags, none
wrong; 16,163 clears, 95 wrong). It needs the paper's analysis scripts and processed data
(`FUELANOMALIES_ROOT=/path/to/paper/repo python examples/reproduce_paper.py`).

## Limits

- Batch tool: it reads a trip table and writes reports; no streaming or route planning.
- Drivers need some shared vehicles: a driver whose vehicle no one else drives is `unlinked`. They are never flagged,
  and a `clear` rests on the fleet prior.
- Drivers need shared roads: if a driver is alone on most of their road segments, the road estimates absorb the
  driver's waste and the estimate falls towards zero. `drivers()` reports `road_sharing`, the share of km driven by
  others on the driver's segments (k equally active drivers per segment give 1 - 1/k). Below `min_road_sharing`
  (default 0.6, so two drivers per segment are not enough) a `clear` becomes `open` and `road_limited` is true.
  Vehicle swaps do not fix this; more drivers on the same roads or coarser segments do. The calls `decide` and
  `fit_split` work on trip residuals and do not make this check.
- Assumes a driver's effect is the same in every vehicle and on every road; the paper tests departures from this.

## License

MIT, see [LICENSE](LICENSE).

## Citation

If you use FleetFair, please cite: A. Apartsin and Y. Aperstein, *Driver, Vehicle or Route? FleetFair, an Open-Source Toolkit
for Deciding When to Flag High Fuel Use* (2026).
