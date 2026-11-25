import numpy as np

import carla

from .carla_wpt_fixed_env import CarlaWptFixedEnv
from .toolkit import FixedPathPlanner, get_location_distance, get_vehicle_pos


class CarlaRightTurnRandomEnv(CarlaWptFixedEnv):
    """
    Vehicle passes the crossing (random turn right) and avoid collision.

    **Provided Tasks**: ``carla_right_turn_random``, ``carla_right_turn_random_hard``

    Besides the :class:`CarlaWptFixedEnv` parameters, ``lane_start_point`` and
    ``ego_path`` are lists with one entry per path (a start point may add a 5th
    element, pitch, for spawning on a slope), and:

    * ``path_indices``: Optional; the paths sampled from, e.g. a train / eval split. Default: all.
    * ``flow_spawn_points``: Optional; one car-flow spawn point per path. Without it, no flow.
    * ``flow_sink_dist``: Flow cars further than this from their spawn point are removed.
    """

    def on_reset(self) -> None:
        indices = list(self._config.path_indices) if "path_indices" in self._config else range(len(self._config.ego_path))
        self.path_index = int(np.random.choice(indices))
        print(f"[CARLA] Path: {self.path_index}")
        self.ego_src = self._config.lane_start_point[self.path_index]
        pitch = self.ego_src[4] if len(self.ego_src) > 4 else 0.0  # optional; ramps roll back without it
        ego_transform = carla.Transform(carla.Location(*self.ego_src[:3]), carla.Rotation(pitch=pitch, yaw=self.ego_src[3]))
        self.ego = self._world.spawn_actor(transform=ego_transform)
        self.ego_path = self._config.ego_path[self.path_index]
        self.use_road_waypoints = self._config.use_road_waypoints
        self.ego_planner = FixedPathPlanner(vehicle=self.ego, vehicle_path=self.ego_path, use_road_waypoints=self.use_road_waypoints)
        self.waypoints, self.planner_stats = self.ego_planner.run_step()
        self.num_completed = self.planner_stats["num_completed"]
        self._start_route_progress()
        if "flow_spawn_points" in self._config:
            self._start_flow(self._config.flow_spawn_points[self.path_index])
        else:
            self.actor_flow = []

    def on_step(self) -> None:
        if len(self.actor_flow) > 0:
            vehicle = self.actor_flow[0]
            if get_location_distance(get_vehicle_pos(vehicle), self.flow_spawn_point[:2]) > self._config.flow_sink_dist:
                self._world.destroy_actor(vehicle.id)
                self.actor_flow.popleft()
        super().on_step()
