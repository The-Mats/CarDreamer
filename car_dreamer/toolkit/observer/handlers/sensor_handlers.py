import threading
from abc import abstractmethod
from typing import Dict, Tuple

import carla
import numpy as np
from gym import spaces

from ...carla_manager import WorldManager
from .base_handler import BaseHandler


class SensorHandler(BaseHandler):
    """
    Base handler for sensor data endpoints.

    Streaming sensors (camera, LiDAR) deliver every frame on a CARLA callback
    thread, possibly after ``world.tick()`` returns; their observation waits
    for the current frame's data, so it is never one frame old.
    """

    _streaming = True
    _wait_timeout = 1.0  # seconds

    def __init__(self, world: WorldManager, config):
        super().__init__(world, config)
        blueprint = self._world.get_blueprint(config.blueprint)
        location = carla.Location(**config.transform) if "transform" in config else carla.Location()
        # Optional pitch / yaw / roll in degrees; yaw 90 faces right, 180 back.
        rotation = carla.Rotation(**config.rotation) if "rotation" in config else carla.Rotation()
        self._transform = carla.Transform(location, rotation)
        if "attributes" in config:
            for attr_name, attr_value in config.attributes.items():
                blueprint.set_attribute(attr_name, str(attr_value))
        self._blueprint = blueprint
        self._sensor = None
        self._data = None
        self._data_frame = -1
        self._arrived = threading.Condition()

    def _on_data(self, data) -> None:
        self._update_data(data)
        with self._arrived:
            self._data_frame = data.frame
            self._arrived.notify_all()

    def _wait_for_current_frame(self) -> None:
        frame = self._world.frame
        if not self._streaming or frame is None:
            return
        with self._arrived:
            if not self._arrived.wait_for(lambda: self._data_frame >= frame, self._wait_timeout):
                print(f"[CARLA] {self._config.key}: no data for frame {frame}, using frame {self._data_frame}")

    @property
    def _default_obs_type(self) -> np.dtype:
        obs_space = self._get_observation_space()
        if isinstance(obs_space, spaces.Box):
            return obs_space.dtype
        return np.uint8

    @property
    def _default_obs(self) -> np.ndarray:
        return np.zeros(self._config.shape, dtype=self._default_obs_type)

    @abstractmethod
    def _get_observation_space(self) -> spaces.Space:
        pass

    @abstractmethod
    def _update_data(self, data) -> None:
        pass

    def get_observation_space(self) -> Dict:
        return {self._config.key: self._get_observation_space()}

    def get_observation(self, env_state: Dict) -> Tuple[Dict, Dict]:
        self._wait_for_current_frame()
        obs = {self._config.key: (self._data if self._data is not None else self._default_obs)}
        info = {}
        return obs, info

    def destroy(self) -> None:
        self._data = None
        self._data_frame = -1
        if self._sensor is not None:
            # stop() before destroy(): a sensor destroyed while still listening
            # keeps delivering into a stale actor map, which throws
            # std::out_of_range on a CARLA callback thread and aborts.
            self._sensor.stop()
            self._sensor.destroy()
            self._sensor = None

    def reset(self, ego: carla.Actor) -> None:
        self._sensor = self._world.spawn_unmanaged_actor(self._transform, self._blueprint, attach_to=ego)
        self._sensor.listen(self._on_data)


class CameraHandler(SensorHandler):
    def _get_observation_space(self) -> spaces.Space:
        return spaces.Box(low=0, high=255, shape=self._config.shape, dtype=np.uint8)

    def _update_data(self, data) -> None:
        camera_data = np.frombuffer(data.raw_data, dtype=np.uint8)
        camera_data = np.reshape(camera_data, (data.height, data.width, 4))
        camera_data = camera_data[:, :, :3]
        camera_data = camera_data[:, :, ::-1]
        self._data = camera_data


class LidarHandler(SensorHandler):
    def __init__(self, world: WorldManager, config):
        super().__init__(world, config)
        self._obs_range = config.attributes.range
        self._lidar_z = config.transform.z
        self._lidar_bin = config.lidar_bin
        self._ego_offset = config.ego_offset

    def _update_data(self, data) -> None:
        self._data = data

    def _get_observation_space(self) -> spaces.Space:
        return spaces.Box(low=0, high=255, shape=self._config.shape, dtype=np.uint8)

    def get_observation(self, env_state: Dict) -> Tuple[Dict]:
        self._wait_for_current_frame()
        if self._data is None:
            return {self._config.key: self._default_obs}, {}

        points = np.frombuffer(self._data.raw_data, dtype=np.dtype("f4")).reshape(-1, 4)
        points = points[np.linalg.norm(points[:, :3], axis=1) <= self._obs_range]
        points[1, :] = -points[1, :]

        intensities = np.interp(points[:, 3], (points[:, 3].min(), points[:, 3].max()), (0, 1))
        colors = (intensities[:, np.newaxis] * np.array([[255, 0, 0]])).astype(np.uint8)

        y_bins = np.arange(
            -(self._obs_range - self._ego_offset),
            self._ego_offset + self._lidar_bin,
            self._lidar_bin,
        )
        x_bins = np.arange(-self._obs_range / 2, self._obs_range / 2 + self._lidar_bin, self._lidar_bin)
        z_bins = [-self._lidar_z - 1, -self._lidar_z + 0.25, 1]
        lidar, _ = np.histogramdd(points[:, :3], bins=(x_bins, y_bins, z_bins))

        lidar = lidar[: self._config.shape[0], : self._config.shape[1], :2]
        ground_mask = lidar[:, :, 0] > 0
        obstacle_mask = lidar[:, :, 1] > 0

        image = np.zeros((lidar.shape[0], lidar.shape[1], 3), dtype=np.uint8)
        image[ground_mask] = colors[: ground_mask.sum()]
        image[obstacle_mask] = np.array([0, 255, 0], dtype=np.uint8)
        image = np.flip(image, axis=0)

        obs = {self._config.key: image}
        info = {}
        return obs, info


class CollisionHandler(SensorHandler):
    _streaming = False  # delivers only on impact

    def __init__(self, world: WorldManager, config):
        super().__init__(world, config)
        self._other = ""  # type_id of the actor hit

    def _get_observation_space(self) -> spaces.Space:
        return spaces.Box(low=0, high=np.inf, shape=self._config.shape, dtype=np.float32)

    def _update_data(self, data) -> None:
        impulse = data.normal_impulse
        collision_intensity = np.sqrt(impulse.x**2 + impulse.y**2 + impulse.z**2)
        self._data = collision_intensity * np.ones(self._config.shape)
        self._other = data.other_actor.type_id if data.other_actor is not None else ""

    def get_observation(self, env_state: Dict) -> Tuple[Dict, Dict]:
        # What was hit, for the Leaderboard's per-type collision penalties.
        obs, _ = super().get_observation(env_state)
        hit = self._data is not None and float(np.max(self._data)) > 0
        other = self._other if hit else ""
        vehicle, walker = other.startswith("vehicle."), other.startswith("walker.")
        info = {
            "collision_vehicle": float(vehicle),
            "collision_walker": float(walker),
            "collision_static": float(hit and not vehicle and not walker),
        }
        return obs, info

    def destroy(self) -> None:
        super().destroy()
        self._other = ""
