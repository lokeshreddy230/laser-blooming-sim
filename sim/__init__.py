"""Physics core for ground-to-UAV optical power beaming simulation.

NumPy/SciPy only. No machine learning in this package -- /ai depends on /sim,
never the other way round, so the physics can be validated in isolation.
"""

from .constants import Atmosphere
from .grid import Grid
from .metrics import ReceiverSpec, receiver_metrics, summarise
from .propagation import BeamConfig, SimConfig, propagate, save_result

__all__ = [
    "Atmosphere", "Grid", "ReceiverSpec", "receiver_metrics", "summarise",
    "BeamConfig", "SimConfig", "propagate", "save_result",
]
