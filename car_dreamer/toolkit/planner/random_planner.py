import carla
import numpy as np

from ..carla_manager import get_vehicle_orientation, get_vehicle_pos
from .base_planner import BasePlanner


class RandomPlanner(BasePlanner):
    """Generate random routes based on map topology"""

    def __init__(self, vehicle: carla.Actor, sampling_radius=0.8):
        super().__init__(vehicle)
        self._sampling_radius = sampling_radius

    def init_route(self):
        pos = get_vehicle_pos(self._vehicle)
        orientation = get_vehicle_orientation(self._vehicle)
        self.add_waypoint((pos[0], pos[1], orientation))
        # Chained from the road waypoint itself. Upstream re-projected (x, y) at z=0, which
        # jumps to the road under a bridge or loops in place (an empty queue in Town05).
        self._last_waypoint = self._map.get_waypoint(self._vehicle.get_location())

    def extend_route(self):
        while self.get_waypoint_num() < 100:
            next_waypoints = list(self._last_waypoint.next(self._sampling_radius))
            if not next_waypoints:
                return  # dead end
            self._last_waypoint = np.random.choice(next_waypoints)
            self.add_waypoint(self._last_waypoint)
