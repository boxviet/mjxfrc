
from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.intp]


def wrap(angle: FloatArray, *, xp=np) -> FloatArray:
    return (angle + xp.pi) % (2 * xp.pi) - xp.pi


def perpendicular(vectors: FloatArray, *, xp=np) -> FloatArray:
    return xp.stack((-vectors[..., 1], vectors[..., 0]), axis=-1)


def rotate(vectors: FloatArray, angle: float, *, xp=np) -> FloatArray:
    return xp.cos(angle) * vectors + xp.sin(angle) * perpendicular(vectors, xp=xp)


@dataclass(frozen=True)
class Swerve:
    pose: IndexArray
    chassis_dofs: IndexArray
    steer_angles: IndexArray
    wheel_dofs: IndexArray
    steer_motors: IndexArray
    drive_motors: IndexArray
    wheel_offsets: FloatArray
    mount_angles: FloatArray
    radii: FloatArray
    max_drive_speed: FloatArray
    max_wheel_force: float

    #pulled from other mujocosims
    @classmethod
    def from_model(cls, model: mujoco.MjModel, prefix: str) -> "Swerve":
        modules = range(4)
        chassis = [model.joint(prefix + name) for name in ("x", "y", "yaw")]
        pods = [model.body(f"{prefix}pod{i}") for i in modules]
        motors = np.array([model.actuator(f"{prefix}drive_motor{i}").id for i in modules])
        return cls(
            pose=np.array([joint.qposadr[0] for joint in chassis]),
            chassis_dofs=np.array([joint.dofadr[0] for joint in chassis]),
            steer_angles=np.array([model.joint(f"{prefix}steer{i}").qposadr[0] for i in modules]),
            wheel_dofs=np.array([model.joint(f"{prefix}spin{i}").dofadr[0] for i in modules]),
            steer_motors=np.array([model.actuator(f"{prefix}steer_motor{i}").id for i in modules]),
            drive_motors=motors,
            wheel_offsets=np.array([pod.pos[:2] for pod in pods]),
            mount_angles=np.array([2 * np.arctan2(pod.quat[3], pod.quat[0]) for pod in pods]),
            radii=np.array([pod.pos[2] for pod in pods]),
            max_drive_speed=model.actuator_ctrlrange[motors, 1],
            max_wheel_force=float(1.15 * model.body_subtreemass[model.body(prefix + "chassis").id] * 9.81 / 4),
        )

    def drive(self, data: mujoco.MjData, command: FloatArray) -> None:
        steering, drive, chassis, wheels = self.drive_inputs(data.qpos, data.qvel, command)
        data.ctrl[self.steer_motors] = steering
        data.ctrl[self.drive_motors] = drive
        data.qfrc_applied[self.chassis_dofs] = chassis
        data.qfrc_applied[self.wheel_dofs] = wheels

    def drive_inputs(self, qpos, qvel, command, *, xp=np):
        """Calculate actuator targets and traction forces with NumPy or JAX."""
        target_velocity = command[:2] + command[2] * perpendicular(self.wheel_offsets, xp=xp)
        speed = xp.linalg.norm(target_velocity, axis=1)
        steer_angle = qpos[self.steer_angles] + self.mount_angles
        error = wrap(xp.arctan2(target_velocity[:, 1], target_velocity[:, 0]) - steer_angle, xp=xp)

        reverse = xp.abs(error) > xp.pi / 2
        error = wrap(error + xp.pi * reverse, xp=xp)
        wheel_rate = speed / self.radii
        wheel_rate = wheel_rate / xp.maximum(1, xp.max(wheel_rate / self.max_drive_speed))
        steering = xp.where(speed > .01, 15 * error, 0)
        drive = wheel_rate * xp.where(reverse, -1, 1) * xp.cos(error)

        # simulate rotation
        yaw = qpos[self.pose[2]]
        direction = xp.column_stack((xp.cos(yaw + steer_angle), xp.sin(yaw + steer_angle)))
        sideways = perpendicular(direction, xp=xp)
        offsets = rotate(self.wheel_offsets, yaw, xp=xp)
        tangents = perpendicular(offsets, xp=xp)
        velocity = qvel[self.chassis_dofs]
        contact_velocity = velocity[:2] + velocity[2] * tangents
        rolling_slip = qvel[self.wheel_dofs] * self.radii - xp.sum(contact_velocity * direction, axis=1)
        lateral_slip = -xp.sum(contact_velocity * sideways, axis=1)

        # limits
        force = 140 * rolling_slip[:, None] * direction + 240 * lateral_slip[:, None] * sideways
        scale = xp.maximum(1, xp.linalg.norm(force, axis=1) / self.max_wheel_force)
        force = force / scale[:, None]
        yaw_force = xp.sum(tangents * force).reshape(1)
        chassis = xp.concatenate((force.sum(axis=0), yaw_force))
        wheels = -xp.sum(force * direction, axis=1) * self.radii
        return steering, drive, chassis, wheels
