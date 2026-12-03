from .carla_wpt_env import CarlaWptEnv
from .toolkit import RandomPlanner


class CarlaNavigationEnv(CarlaWptEnv):
    """
    In this task, the ego vehicle needs to navigate through a set of random waypoints.

    **Provided Tasks**: ``carla_navigation``

    Available config parameters:

    * ``num_vehicles``: Number of vehicles to spawn in the environment

    """

    SUCCESS_DISTANCE_THRESHOLD = 200.0

    def on_reset(self) -> None:
        self.ego = self._world.spawn_actor()
        self._world.spawn_auto_actors(self._config.num_vehicles)
        self.ego_planner = RandomPlanner(vehicle=self.ego)
        self.waypoints, self.planner_stats = self.ego_planner.run_step()
        self.num_completed = self.planner_stats["num_completed"]
        self.sum_travel_distance = self.planner_stats["travel_distance"]
        # The route is open-ended: its first SUCCESS_DISTANCE_THRESHOLD metres count as the route.
        self._route_total = self.SUCCESS_DISTANCE_THRESHOLD
        self._route_done = 0.0
        self.route_progress = 0.0

    def on_step(self) -> None:
        super().on_step()
        self.sum_travel_distance += self.planner_stats["travel_distance"]
        done = min(self.sum_travel_distance, self._route_total)
        self.route_progress = (done - self._route_done) / self._route_total
        self._route_done = done

    def _update_route_progress(self) -> None:
        """Done in ``on_step``, from the distance travelled."""

    def is_destination_reached(self):
        return self.sum_travel_distance >= self.SUCCESS_DISTANCE_THRESHOLD
