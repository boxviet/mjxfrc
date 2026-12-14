"""Coral docking and display geometry shared by the solo and alliance fields."""

from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np

ASSET = Path(__file__).resolve().parents[1] / "assets" / "reefscape_solo.xml"
ALLIANCE_ASSET = ASSET.with_name("reefscape_alliance.xml")
ALLIANCE_PREFIXES = ("b0_", "b1_", "b2_")
ALLIANCE_CAMERA = "alliance_overview"
REEF_COLUMNS = 12
REEF_LEVELS = 4
HELD_SITE = "fed_coral_held"
SCORE_SITE_PREFIX = "fed_coral_reef_"
CORAL_CAMERA = "coral_follow"
DOCK_STANDOFF = .68


class CoralScene(NamedTuple):
    model: mujoco.MjModel
    stations: np.ndarray
    reef: np.ndarray


def axes(quat: np.ndarray) -> np.ndarray:
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def load_coral_scene(*, alliance: bool = False) -> CoralScene:
    spec = mujoco.MjSpec.from_file(str(ALLIANCE_ASSET if alliance else ASSET))
    for body in list(spec.bodies):
        if "_coral" in body.name or "_algae" in body.name:
            spec.delete(body)
    model = spec.compile()

    stations = []
    for name, sign in (("coral_station_low0", 1), ("coral_station_high0", -1)):
        wall = model.geom(name)
        inward = sign * axes(wall.quat)[:2, 1]
        center = wall.pos[:2] + (wall.size[1] + DOCK_STANDOFF) * inward
        stations.append([*center, np.arctan2(-inward[1], -inward[0])])

    reef = []
    for face in range(6):
        wall = model.geom(f"reef_face{face}0")
        rotation = axes(wall.quat)
        outward, tangent = rotation[:2, 0], rotation[:2, 1]
        yaw = np.arctan2(-outward[1], -outward[0])
        for side in (-1, 1):
            column = len(reef)
            face_center = wall.pos[:2] + (side * .165) * tangent
            dock = face_center + (wall.size[0] + DOCK_STANDOFF) * outward
            reef.append([*dock, yaw])
            for level, (radial_offset, z) in enumerate(((-.02, .52), (-.05, .79), (-.05, 1.19), (.00, 1.73))):
                xy = face_center + radial_offset * outward
                spec.worldbody.add_site(
                    name=f"{SCORE_SITE_PREFIX}{level * REEF_COLUMNS + column}",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[*xy, z], size=[.057, .15, 0], rgba=[1, .93, .61, 0],
                )

    prefixes = ALLIANCE_PREFIXES if alliance else ("robot_",)
    for prefix in prefixes:
        chassis = spec.body(prefix + "chassis")
        chassis.add_site(
            name=prefix + HELD_SITE if alliance else HELD_SITE, type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0, 0, .25], quat=[.707107, 0, .707107, 0],
            size=[.057, .15, 0], rgba=[1, .93, .61, 0],
        )
    if not alliance:
        spec.body("robot_chassis").add_camera(
            name=CORAL_CAMERA, mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK, pos=[0, -2.2, 5.6],
            xyaxes=[1, 0, 0, 0, .93, .365], fovy=43,
        )
    return CoralScene(spec.compile(), np.asarray(stations, dtype=np.float32), np.asarray(reef, dtype=np.float32))
