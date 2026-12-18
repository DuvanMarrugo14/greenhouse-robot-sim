from greenhouse_sim.control import DifferentialDrive, TrackingResult, follow_path, go_to_pose
from greenhouse_sim.grid import OccupancyGrid
from greenhouse_sim.planning import PlanningError, astar, path_length, resample, rrt, shortcut
from greenhouse_sim.world import Box, Cylinder, Greenhouse

__all__ = [
    "Box",
    "Cylinder",
    "DifferentialDrive",
    "Greenhouse",
    "OccupancyGrid",
    "PlanningError",
    "Simulator",
    "TrackingResult",
    "astar",
    "follow_path",
    "go_to_pose",
    "path_length",
    "resample",
    "rrt",
    "shortcut",
]


def __getattr__(name: str):
    if name == "Simulator":
        from greenhouse_sim.viewer import Simulator

        return Simulator
    raise AttributeError(name)
