"""FleetFair: fair driver fuel assessment and planned vehicle swaps from fleet telematics."""
from .api import FleetFair, grid_segments
from .core import decide, expected_fuel, fit_split, link_groups, plan_swaps, vehicles

__version__ = "0.1.0"
__all__ = ["FleetFair", "grid_segments", "expected_fuel", "fit_split", "decide", "plan_swaps", "vehicles", "link_groups"]
