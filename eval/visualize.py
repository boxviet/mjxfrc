# vibe coded visualizer 
"""View REEFSCAPE scenes and saved robot or alliance episodes."""

import argparse
from pathlib import Path
import struct
import time
from typing import NamedTuple
import zlib

import mujoco
import numpy as np

from env.coral_scene import (
    ALLIANCE_CAMERA, ALLIANCE_PREFIXES, CORAL_CAMERA, HELD_SITE, REEF_COLUMNS, REEF_LEVELS,
    SCORE_SITE_PREFIX, load_coral_scene,
)
from eval.swerve import Swerve, rotate, wrap

ASSETS = Path(__file__).resolve().parents[1] / "assets"
FRAME_INTERVAL = 0.020
DEMO_RATE = np.pi / 4
SCENES = {
    "solo": ("reefscape_solo.xml", "robot_follow", "robot_"),
    "coral": (None, CORAL_CAMERA, "robot_"),
    "coral_alliance": (None, ALLIANCE_CAMERA, None),
    "swerve": ("swerve.xml", "top", ""),
    "field": ("frc_field.xml", "overview", None),
}


class Replay(NamedTuple):
    qpos: np.ndarray
    timestep: float
    cargo: np.ndarray | None = None
    occupied: np.ndarray | None = None

    def seek(self, data: mujoco.MjData, frame: int) -> None:
        data.qpos[:] = self.qpos[frame]
        data.time = frame * self.timestep


class CoralMarkers(NamedTuple):
    held: int | np.ndarray
    reef: np.ndarray

    def show(self, model: mujoco.MjModel, replay: Replay, frame: int) -> None:
        model.site_rgba[self.held, 3] = replay.cargo[frame] > 0
        model.site_rgba[self.reef, 3] = replay.occupied[frame].reshape(-1)


def coral_markers(model: mujoco.MjModel, *, alliance: bool = False) -> CoralMarkers:
    held = (np.array([model.site(prefix + HELD_SITE).id for prefix in ALLIANCE_PREFIXES])
            if alliance else model.site(HELD_SITE).id)
    return CoralMarkers(
        held,
        np.array([model.site(f"{SCORE_SITE_PREFIX}{i}").id for i in range(REEF_LEVELS * REEF_COLUMNS)]),
    )


def load_replay(path: Path, nq: int) -> Replay:
    with np.load(path, allow_pickle=False) as payload:
        if "qpos" not in payload and "actor_weights" in payload:
            raise ValueError("this is a policy checkpoint. Pass the episode file from recordings/ to --replay.")
        qpos = payload["qpos"]
        timestep = float(payload["timestep"].item())
        scene = payload["scene"].item() if "scene" in payload else "solo"
        coral = scene in ("coral", "coral_alliance")
        cargo = payload["cargo"] if coral else None
        occupied = payload["occupied"] if coral else None
    if qpos.ndim != 2 or qpos.shape[1] != nq or not len(qpos) or not np.isfinite(qpos).all():
        raise ValueError("recorded positions do not match the selected scene")
    if not np.isfinite(timestep) or timestep <= 0:
        raise ValueError("invalid recording timestep")
    cargo_shape = (len(qpos), len(ALLIANCE_PREFIXES)) if scene == "coral_alliance" else (len(qpos),)
    if coral and (cargo.shape != cargo_shape or occupied.shape != (len(qpos), REEF_LEVELS, REEF_COLUMNS)):
        raise ValueError("coral replay mechanism state does not match the recorded frames")
    return Replay(qpos, timestep, cargo, occupied)


def load_scene(scene: str) -> tuple[mujoco.MjModel, mujoco.MjData, Swerve | None]:
    filename, _, prefix = SCENES[scene]
    model = (load_coral_scene(alliance=scene == "coral_alliance").model if filename is None
             else mujoco.MjModel.from_xml_path(str(ASSETS / filename)))
    data = mujoco.MjData(model)
    robot = Swerve.from_model(model, prefix) if prefix is not None else None
    mujoco.mj_forward(model, data)
    return model, data, robot


def advance(model: mujoco.MjModel, data: mujoco.MjData, robot: Swerve | None, steps: int = 1) -> None:
    if steps == 0:
        return
    if robot is None:
        mujoco.mj_step(model, data, nstep=steps)
        return

    for _ in range(steps):
        phase = data.time * DEMO_RATE
        sine, cosine = np.sin(phase), np.cos(phase)
        pose = data.qpos[robot.pose]
        error = np.array([.72 * (1 - cosine), .50 * sine, .54 * sine]) - pose
        error[2:] = wrap(error[2:])
        feedforward = DEMO_RATE * np.array([.72 * sine, .50 * cosine, .54 * cosine])
        command = feedforward + 3.0 * error
        command[:2] = rotate(command[:2], -pose[2])
        robot.drive(data, command)
        mujoco.mj_step(model, data)


def save_png(path: Path, pixels: np.ndarray) -> None:
    """Write the renderer's RGB pixels with the standard-library PNG primitives."""
    height, width, _ = pixels.shape

    def chunk(kind: bytes, payload: bytes) -> bytes:
        length = struct.pack(">I", len(payload))
        crc = struct.pack(">I", zlib.crc32(kind + payload))
        return length + kind + payload + crc

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    scanlines = b"".join(b"\0" + row.tobytes() for row in pixels)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(scanlines))
        + chunk(b"IEND", b"")
    )


def disable_render_effects(scene: mujoco.MjvScene) -> None:
    scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False


def render_frame(
    model: mujoco.MjModel, data: mujoco.MjData, camera: str, output: Path, hide_bumpers: bool,
) -> None:
    mujoco.mj_forward(model, data)
    options = mujoco.MjvOption()
    options.geomgroup[2] = not hide_bumpers
    with mujoco.Renderer(model, height=900, width=1440) as renderer:
        renderer.update_scene(data, camera=camera, scene_option=options)
        disable_render_effects(renderer.scene)
        save_png(output, renderer.render())


def view(
    model: mujoco.MjModel, data: mujoco.MjData, robot: Swerve | None, camera: str,
    hide_bumpers: bool, replay: Replay | None = None,
) -> None:
    import mujoco.viewer as viewer

    reset_requested = False
    steps_per_frame = max(1, round(FRAME_INTERVAL / model.opt.timestep))
    frame_interval = steps_per_frame * model.opt.timestep
    replay_frame = 0
    marker_frame = 0
    markers = None
    if replay is not None and replay.cargo is not None:
        markers = coral_markers(model, alliance=replay.cargo.ndim == 2)
    if replay is not None:
        frame_interval = replay.timestep
        replay.seek(data, replay_frame)
        if markers is not None:
            markers.show(model, replay, replay_frame)
        mujoco.mj_forward(model, data)

    def key_callback(key: int) -> None:
        nonlocal reset_requested
        if key == ord("R"):
            reset_requested = True

    with viewer.launch_passive(
        model, data, key_callback=key_callback, show_left_ui=False, show_right_ui=False,
    ) as window:
        with window.lock():
            window.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            window.cam.fixedcamid = model.camera(camera).id
            window.opt.geomgroup[2] = not hide_bumpers
            disable_render_effects(window.user_scn)
        window.sync()
        while window.is_running():
            start = time.monotonic()
            markers_changed = False
            with window.lock():
                if reset_requested:
                    if replay is None:
                        mujoco.mj_resetData(model, data)
                        mujoco.mj_forward(model, data)
                    replay_frame = 0
                    reset_requested = False
                if replay is None:
                    advance(model, data, robot, steps_per_frame)
                else:
                    replay.seek(data, replay_frame)
                    if markers is not None:
                        markers_changed = (
                            not np.array_equal(replay.cargo[marker_frame], replay.cargo[replay_frame])
                            or not np.array_equal(replay.occupied[marker_frame], replay.occupied[replay_frame])
                        )
                        if markers_changed:
                            markers.show(model, replay, replay_frame)
                            marker_frame = replay_frame
                    replay_frame = min(replay_frame + 1, len(replay.qpos) - 1)
            window.sync(state_only=not markers_changed)
            time.sleep(max(0.0, frame_interval - (time.monotonic() - start)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, help="Defaults to the recorded scene or solo.")
    parser.add_argument("--camera", help="Named MJCF camera. Defaults to the scene's main view.")
    parser.add_argument("--output", type=Path, help="Render one PNG instead of opening the viewer.")
    parser.add_argument("--at", type=float, default=0.0, help="Simulation or replay time in seconds for a PNG.")
    parser.add_argument("--replay", type=Path, help="Play a saved robot or alliance episode.")
    parser.add_argument("--hide-bumpers", action="store_true", help="Hide the rendered chassis outline.")
    args = parser.parse_args()
    if not np.isfinite(args.at) or args.at < 0:
        parser.error("--at must be a finite, nonnegative number")
    if args.at and args.output is None:
        parser.error("--at requires --output")
    if args.output is not None and args.output.suffix.lower() != ".png":
        parser.error("--output must have a .png extension")
    scene = args.scene or "solo"
    replay = None
    if args.replay is not None:
        try:
            with np.load(args.replay, allow_pickle=False) as payload:
                recorded_scene = payload["scene"].item() if "scene" in payload else "solo"
            if recorded_scene not in ("solo", "coral", "coral_alliance") or args.scene not in (None, recorded_scene):
                raise ValueError("the replay was captured in a different scene")
            scene = recorded_scene
        except (OSError, TypeError, ValueError, KeyError) as error:
            parser.error(f"could not load replay {args.replay}: {error}")
    model, data, robot = load_scene(scene)
    if args.replay is not None:
        try:
            replay = load_replay(args.replay, model.nq)
        except (OSError, TypeError, ValueError, KeyError) as error:
            parser.error(f"could not load replay {args.replay}: {error}")
    camera = args.camera or SCENES[scene][1]
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
        cameras = ", ".join(model.camera(i).name for i in range(model.ncam))
        parser.error(f"unknown camera {camera!r}; available cameras are {cameras}")
    if args.output is None:
        view(model, data, robot, camera, args.hide_bumpers, replay)
    else:
        if replay is None:
            advance(model, data, robot, round(args.at / model.opt.timestep))
        else:
            frame = round(args.at / replay.timestep)
            if frame >= len(replay.qpos):
                parser.error("--at is past the end of the replay")
            replay.seek(data, frame)
            if replay.cargo is not None:
                coral_markers(model, alliance=replay.cargo.ndim == 2).show(model, replay, frame)
        render_frame(model, data, camera, args.output, args.hide_bumpers)
        print(args.output)


if __name__ == "__main__":
    main()
