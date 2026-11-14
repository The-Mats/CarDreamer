from abc import abstractmethod

import numpy as np
from gym import spaces

from .carla_base_env import CarlaBaseEnv
from .toolkit import BasePlanner, TTCCalculator, get_location_distance, get_vehicle_pos, get_vehicle_velocity


def route_vector(ego_xy, ego_yaw, waypoints, num_waypoints, stride, speed):
    """Every ``stride``-th upcoming waypoint in the ego frame (x forward, y
    right, metres), padded with the last one, then the ego speed: the target
    points and speedometer that Bench2Drive / Leaderboard 2.0 agents receive.
    """
    yaw = np.deg2rad(ego_yaw)
    picked = list(waypoints)[stride - 1 :: stride][:num_waypoints] or list(waypoints)[-1:]
    xy = np.array([w[:2] for w in picked], dtype=np.float64).reshape(-1, 2)
    if len(xy) == 0:
        xy = np.array([ego_xy], dtype=np.float64)
    xy = np.concatenate([xy, np.repeat(xy[-1:], num_waypoints - len(xy), 0)])
    d = xy - np.asarray(ego_xy, dtype=np.float64)
    forward = d[:, 0] * np.cos(yaw) + d[:, 1] * np.sin(yaw)
    right = -d[:, 0] * np.sin(yaw) + d[:, 1] * np.cos(yaw)
    return np.concatenate([np.stack([forward, right], 1).ravel(), [speed]]).astype(np.float32)


def carl_reward(progress, factors, terminal_penalty):
    """CaRL (Jaeger et al., CoRL 2025): r_t = RC_t * prod(p_t) - T, with RC_t the
    route completed this step in percent (100 per route) and p_t in [0, 1]."""
    return 100.0 * progress * float(np.prod(factors)) - terminal_penalty


def lane_factor(dist, half_width):
    """1 on the route, falling linearly to 0 at ``half_width`` metres off it."""
    return float(np.clip(1.0 - dist / half_width, 0.0, 1.0))


def speeding_factor(speed_kmh, limit_kmh, margin_kmh):
    """1 up to the limit, falling linearly to 0 at ``margin_kmh`` over it."""
    return float(np.clip(1.0 - (speed_kmh - limit_kmh) / margin_kmh, 0.0, 1.0))


class CarlaWptEnv(CarlaBaseEnv):
    """
    This is the base env for all waypoint following tasks.
    An ``ego_planner`` is required to provide waypoints for the ego vehicle.
    **DO NOT** instantiate this class directly.

    All envs that inherit from this class also inherits the following config parameters:

    * ``reward``: Reward configuration.

        * ``desired_speed``: Desired speed for the ego vehicle.
        * ``scales``: Dictionary of reward scales.

            * ``waypoint``: Reward for reaching waypoints.
            * ``speed``: Reward for speed.
            * ``collision``: Penalty for collision.
            * ``out_of_lane``: Penalty for going out of lane.
            * ``time``: Penalty for each time step.

    * ``terminal``: Terminal condition configuration.

        * ``time_limit``: Maximum number of time steps.
        * ``out_lane_thres``: Distance threshold for going out of lane.

    * ``route_obs``: Optional; adds a ``route`` observation (see :func:`route_vector`).

        * ``num_waypoints``: Number of target points.
        * ``stride``: Planner waypoints (0.8 m apart) between two target points.

    * ``reward.type``: Optional; ``cardreamer`` (default, the shaped reward above)
      or ``carl`` (:func:`carl_reward`: route progress times lane-centre and
      speeding factors, minus ``reward.carl_collision_penalty`` on a collision).
      CaRL's TTC and comfort factors are not implemented. Needs a fixed route.

    """

    def __init__(self, config):
        super().__init__(config)
        rc = self._config.reward
        self._reward_type = rc.type if "type" in rc else "cardreamer"
        if self._reward_type not in ("cardreamer", "carl"):
            raise ValueError(f"reward.type must be 'cardreamer' or 'carl', got {self._reward_type!r}")
        if self._reward_type == "carl" and type(self).reward is not CarlaWptEnv.reward:
            raise ValueError(f"reward.type=carl: {type(self).__name__} adjusts CarDreamer's reward terms")
        if "route_obs" in self._config:
            n = int(self._config.route_obs.num_waypoints)
            space = spaces.Box(-np.inf, np.inf, (2 * n + 1,), dtype=np.float32)
            self._observer.register_simple_handler("route", self._route_obs, space)
            self.observation_space = self._get_observation_space()

    def _route_obs(self, env_state):
        ego = self.get_ego_vehicle()
        speed = float(np.linalg.norm(get_vehicle_velocity(ego)))
        cfg = self._config.route_obs
        yaw = ego.get_transform().rotation.yaw
        return route_vector(get_vehicle_pos(ego), yaw, self.waypoints, int(cfg.num_waypoints), int(cfg.stride), speed)

    @abstractmethod
    def get_ego_planner(self) -> BasePlanner:
        """
        Override this method to return the ego vehicle planner.
        The default behavior is to return self.ego_planner.
        """
        return self.ego_planner

    def get_state(self):
        return {"ego_waypoints": self.waypoints, "timesteps": self._time_step}

    def apply_control(self, action) -> None:
        control = self.get_vehicle_control(action)
        self.get_ego_vehicle().apply_control(control)

    def on_step(self) -> None:
        self.waypoints, self.planner_stats = self.get_ego_planner().run_step()
        self.num_completed = self.planner_stats["num_completed"]
        if hasattr(self, "_route_total"):
            self._update_route_progress()

    def _start_route_progress(self) -> None:
        """Call in ``on_reset`` once a fixed route is planned; ``info["route_progress"]``
        is then the share completed per step, summing to the Leaderboard's route completion."""
        self._route_total = max(self.get_ego_planner().get_waypoint_num(), 1)
        self._route_left = self._route_total
        self.route_progress = 0.0

    def _update_route_progress(self) -> None:
        # Reaching the destination (<= 3 waypoints left) completes the route.
        left = 0 if self.is_destination_reached() else self.get_ego_planner().get_waypoint_num()
        self.route_progress = max(self._route_left - left, 0) / self._route_total
        self._route_left = min(self._route_left, left)

    def reward(self):
        reward_scales = self._config.reward.scales
        ego = self.get_ego_vehicle()
        ego_location = np.array([*get_vehicle_pos(ego)])
        ego_velocity = np.array([*get_vehicle_velocity(ego)])
        speed_norm = np.linalg.norm(ego_velocity)

        # Reward for reaching waypoints
        r_waypoints = 0.0
        if self.num_completed > 0:
            r_waypoints = reward_scales["waypoint"]

        # Reward for speed
        r_speed = 0.0
        speed_parallel = 0.0
        speed_perpendicular = 0.0
        if len(self.waypoints) > 0:
            # compute the wpt line direction
            next_waypoint = self.waypoints[0]
            next_location = np.array([next_waypoint[0], next_waypoint[1]])
            yaw_radius = next_waypoint[2] * np.pi / 180
            waypoint_direction = np.array([np.cos(yaw_radius), np.sin(yaw_radius)])

            # compute the perpendicular direction
            goal_offset = next_location - ego_location
            perp_direction = goal_offset - np.dot(goal_offset, waypoint_direction) * waypoint_direction
            perp_direction_norm = np.linalg.norm(perp_direction)
            if perp_direction_norm > 0.05:
                perp_direction = perp_direction / perp_direction_norm
            else:
                perp_direction = np.array([0.0, 0.0])

            # compute the speed reward
            desired_speed = self._config.reward.desired_speed
            speed_parallel = np.dot(ego_velocity, waypoint_direction)
            speed_perpendicular = np.abs(np.dot(ego_velocity, perp_direction))
            r_speed = (desired_speed - np.abs(speed_parallel - desired_speed) - 2 * min(speed_perpendicular, 0.5)) * reward_scales["speed"]

        # Reward for collision
        r_collision = 0.0
        if reward_scales["collision"] > 0 and self.is_collision():
            r_collision = -reward_scales["collision"] * np.abs(speed_norm)

        # Reward for going out of lane
        r_out_of_lane = 0.0
        if len(self.waypoints) > 0:
            dist = perp_direction_norm
            if dist > 0.5:
                r_out_of_lane = -reward_scales["out_of_lane"] * (dist - 0.5)

        # Reward for reaching the destination
        r_destination = 0.0
        if self.is_destination_reached():
            r_destination = reward_scales["destination_reached"]

        # Time penalty
        time_penalty = -reward_scales["time"]

        # Total reward
        total_reward = r_waypoints + r_speed + r_collision + r_out_of_lane + r_destination + time_penalty

        ttc = TTCCalculator.get_ttc(ego, self._world.carla_world, self._world.carla_map)

        info = {
            **self.planner_stats,
            **({"route_progress": self.route_progress} if hasattr(self, "_route_total") else {}),
            "ego_x": ego_location[0],
            "ego_y": ego_location[1],
            "speed_parallel": speed_parallel,
            "speed_perpendicular": speed_perpendicular,
            "speed_norm": speed_norm,
            "wpt_dis": self.get_wpt_dist(ego_location),
            "r_waypoints": r_waypoints,
            "r_speed": r_speed,
            "r_collision": r_collision,
            "r_out_of_lane": r_out_of_lane,
            "ttc": ttc,
        }

        if self._reward_type == "carl":
            total_reward = self._carl_reward(ego, ego_location, speed_norm, info)
        return total_reward, info

    def _carl_reward(self, ego, ego_location, speed_norm, info):
        if not hasattr(self, "_route_total"):
            raise ValueError(f"reward.type=carl needs a fixed route (route_progress); {type(self).__name__} has none")
        rc = self._config.reward
        get = lambda k, d: float(rc[k]) if k in rc else d  # noqa: E731
        # lateral offset from the route; CaRL skips it inside junctions
        p_lane = 1.0
        if len(self.waypoints) > 0:
            loc = ego.get_location()
            if not self._world.carla_map.get_waypoint(loc).is_junction:
                nxt = np.array(self.waypoints[0][:2])
                yaw = np.deg2rad(self.waypoints[0][2])
                d = nxt - ego_location
                p_lane = lane_factor(abs(-d[0] * np.sin(yaw) + d[1] * np.cos(yaw)), get("carl_lane_half_width", 1.75))
        p_speed = speeding_factor(3.6 * speed_norm, ego.get_speed_limit(), get("carl_speeding_margin", 8.0))
        penalty = get("carl_collision_penalty", 1.0) if self.is_collision() else 0.0
        info.update(r_carl_progress=100.0 * self.route_progress, p_lane=p_lane, p_speed=p_speed)
        return carl_reward(self.route_progress, [p_lane, p_speed], penalty)

    def is_destination_reached(self):
        return len(self.waypoints) <= 3

    def get_terminal_conditions(self):
        terminal_config = self._config.terminal
        ego_location = get_vehicle_pos(self.get_ego_vehicle())
        conds = {
            "is_collision": self.is_collision(),
            "time_exceeded": self._time_step > terminal_config.time_limit,
            "out_of_lane": self.get_wpt_dist(ego_location) > terminal_config.out_lane_thres,
            "destination_reached": self.is_destination_reached(),
        }
        return conds

    def get_wpt_dist(self, ego_location):
        if len(self.waypoints) == 0:
            return 0
        else:
            return get_location_distance(ego_location, self.waypoints[0])
