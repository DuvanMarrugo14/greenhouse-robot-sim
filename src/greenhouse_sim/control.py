from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenhouse_sim.planning import resample

Pose = tuple[float, float, float]


@dataclass(frozen=True)
class DifferentialDrive:
    """Unicycle model of a differential-drive robot.

    `offset` is the distance from the wheel axle to the point being
    controlled, `wheel_radius` and `track` (distance between wheels) are only
    used to convert body velocities into wheel speeds.
    """

    offset: float = 0.07
    wheel_radius: float = 0.15
    track: float = 0.4
    length: float = 0.45
    width: float = 0.32

    def control_point(self, pose: np.ndarray) -> np.ndarray:
        x, y, phi = pose[..., 0], pose[..., 1], pose[..., 2]
        return np.stack([x + self.offset * np.cos(phi), y + self.offset * np.sin(phi)], axis=-1)

    def wheel_speeds(self, u: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Left and right wheel angular speeds in rad/s."""
        left = (u - self.track * w / 2) / self.wheel_radius
        right = (u + self.track * w / 2) / self.wheel_radius
        return left, right

    def step(self, pose: np.ndarray, u: float, w: float, dt: float) -> np.ndarray:
        phi = pose[2] + dt * w
        return np.array([pose[0] + dt * u * np.cos(phi), pose[1] + dt * u * np.sin(phi), phi])


@dataclass
class TrackingResult:
    """Simulation output. `pose` and `point` have one more row than the control signals."""

    robot: DifferentialDrive
    dt: float
    pose: np.ndarray
    point: np.ndarray
    reference: np.ndarray
    u: np.ndarray
    w: np.ndarray
    reached: bool

    @property
    def t(self) -> np.ndarray:
        return np.arange(len(self.pose)) * self.dt

    @property
    def error(self) -> np.ndarray:
        return self.reference - self.point[:-1]

    @property
    def wheel_speeds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.robot.wheel_speeds(self.u, self.w)

    @property
    def mse(self) -> float:
        """Mean squared position error in m²."""
        return float(np.mean(np.sum(self.error**2, axis=1)))

    @property
    def iae(self) -> float:
        """Integral of the absolute position error in m·s."""
        return float(np.sum(np.hypot(*self.error.T)) * self.dt)


def follow_path(
    path: np.ndarray,
    robot: DifferentialDrive | None = None,
    start: Pose | None = None,
    speed: float = 0.5,
    gains: tuple[float, float] = (0.5, 0.5),
    dt: float = 0.1,
    max_time: float = 300.0,
    tolerance: float = 0.03,
) -> TrackingResult:
    """Drives the robot's control point along `path` at about `speed` m/s.

    At every step the closest point of the path ahead of the robot becomes
    the reference. The commands come from the inverse kinematics of the
    control point plus a proportional correction of the position error:

        [u, w] = J(phi)^-1 (v_ref + K e)

    which makes the tracking error decay exponentially (Lyapunov stable)
    when the velocities are applied exactly. The reference speed drops near
    the end so the robot stops on the last waypoint.
    """
    robot = robot or DifferentialDrive()
    reference = resample(path, spacing=0.01)
    heading = np.arctan2(np.gradient(reference[:, 1]), np.gradient(reference[:, 0]))
    remaining = np.concatenate([np.cumsum(np.hypot(*np.diff(reference, axis=0).T)[::-1])[::-1], [0.0]])

    if start is None:
        pose = np.array([*reference[0], heading[0]], dtype=float)
        pose[:2] -= robot.offset * np.array([np.cos(heading[0]), np.sin(heading[0])])
    else:
        pose = np.array(start, dtype=float)

    K = np.diag(gains)
    window = int(1.0 / 0.01)
    index = 0
    poses, refs, us, ws = [pose], [], [], []
    reached = False
    for _ in range(int(max_time / dt)):
        point = robot.control_point(pose)
        ahead = reference[index : index + window]
        index += int(np.argmin(np.hypot(*(ahead - point).T)))
        error = reference[index] - point
        if index == len(reference) - 1 and np.hypot(*error) < tolerance:
            reached = True
            break

        v = min(speed, remaining[index] + np.hypot(*error))
        desired = v * np.array([np.cos(heading[index]), np.sin(heading[index])])
        if index == len(reference) - 1:
            desired = np.zeros(2)
        phi = pose[2]
        J = np.array([[np.cos(phi), -robot.offset * np.sin(phi)], [np.sin(phi), robot.offset * np.cos(phi)]])
        u, w = np.linalg.solve(J, desired + K @ error)

        pose = robot.step(pose, u, w, dt)
        poses.append(pose)
        refs.append(reference[index])
        us.append(u)
        ws.append(w)

    poses_arr = np.array(poses)
    return TrackingResult(
        robot=robot,
        dt=dt,
        pose=poses_arr,
        point=robot.control_point(poses_arr),
        reference=np.array(refs).reshape(-1, 2),
        u=np.array(us),
        w=np.array(ws),
        reached=reached,
    )


def go_to_pose(
    goal: Pose,
    start: Pose = (0.0, 0.0, 0.0),
    robot: DifferentialDrive | None = None,
    gains: tuple[float, float] = (0.2, 0.2),
    dt: float = 0.1,
    max_time: float = 120.0,
    tolerance: float = 0.02,
) -> TrackingResult:
    """Moves the robot's axle center to (x, y) and turns it to heading phi.

    Uses a polar-coordinate law: with distance l, the bearing to the goal
    relative to the robot (alpha) and relative to the goal heading (theta),

        u = k1 cos(alpha) l
        w = k2 alpha + k1 cos(alpha) sin(alpha) (alpha + theta) / alpha
    """
    robot = robot or DifferentialDrive()
    k1, k2 = gains
    pose = np.array(start, dtype=float)
    target = np.asarray(goal[:2], dtype=float)
    poses, us, ws = [pose], [], []
    reached = False
    for _ in range(int(max_time / dt)):
        delta = target - pose[:2]
        distance = float(np.hypot(*delta))
        if distance < tolerance:
            reached = True
            break
        bearing = np.arctan2(delta[1], delta[0])
        alpha = _wrap(bearing - pose[2])
        theta = _wrap(bearing - goal[2])
        u = k1 * np.cos(alpha) * distance
        if abs(alpha) < 1e-6:
            w = k2 * alpha + k1 * (alpha + theta)
        else:
            w = k2 * alpha + k1 * np.cos(alpha) * np.sin(alpha) * (alpha + theta) / alpha
        pose = robot.step(pose, u, w, dt)
        poses.append(pose)
        us.append(u)
        ws.append(w)

    poses_arr = np.array(poses)
    return TrackingResult(
        robot=robot,
        dt=dt,
        pose=poses_arr,
        point=poses_arr[:, :2].copy(),
        reference=np.tile(target, (len(us), 1)),
        u=np.array(us),
        w=np.array(ws),
        reached=reached,
    )


def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)
