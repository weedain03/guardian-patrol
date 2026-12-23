from __future__ import annotations

from pathlib import Path

import yaml

from .controller import Gains
from .localization import ArucoLocalizer
from .patrol import Patrol


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def make_localizer(config: dict) -> ArucoLocalizer:
    camera = config["camera"]
    return ArucoLocalizer(
        camera["image_points"],
        camera["world_points"],
        camera["robot_marker_id"],
        camera.get("matrix"),
        camera.get("distortion"),
    )


def make_patrol(config: dict, gains: Gains | None = None) -> Patrol:
    patrol = config["patrol"]
    return Patrol([tuple(p) for p in patrol["waypoints"]], patrol["laps"], patrol["goal_radius"], gains=gains)
