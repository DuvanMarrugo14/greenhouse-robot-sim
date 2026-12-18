from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from greenhouse_sim.planning import resample

Pose = tuple[float, float, float]


@dataclass(frozen=True)
class DifferentialDrive:
    """Unicycle model of a differential-drive robot.

    `offset` is the distance from the wheel axle to the point being
    controlled. `wheel_radius` and `track` (distance between wheels) convert
    body velocities into wheel speeds. Commands are clipped to `max_speed`
    (m/s) and `max_turn_rate` (rad/s).
    """

    offset: float = 0.07
    wheel_radius: float = 0.15
    track: float = 0.4
    max_speed: float = 1.0
    max_turn_rate: float = 2.5
    length: float = 0.5
    width: float = 0.33

    def control_point(self, pose: np.ndarray) -> np.ndarray:
        x, y, phi = pose[..., 0], pose[..., 1], pose[..., 2]
        return np.stack([x + self.offset * np.cos(phi), y + self.offset * np.sin(phi)], axis=-1)

    def wheel_speeds(self, u: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Left and right wheel angular speeds in rad/s."""
        left = (u - self.track * w / 2) / self.wheel_radius
        right = (u + self.track * w / 2) / self.wheel_radius
        return left, right

    def limit(self, u: float, w: float) -> tuple[float, float]:
        return (
            float(np.clip(u, -self.max_speed, self.max_speed)),
            float(np.clip(w, -self.max_turn_rate, self.max_turn_rate)),
        )

    def step(self, pose: np.ndarray, u: float, w: float, dt: float) -> np.ndarray:
        phi = pose[2] + dt * w
        return np.array([pose[0] + dt * u * np.cos(phi), pose[1] + dt * u * np.sin(phi), phi])


class PathReference:
    """A path resampled every `spacing` meters, with the heading and remaining length at each point."""

    def __init__(self, path: np.ndarray, spacing: float = 0.01):
        self.spacing = spacing
        self.points = resample(np.asarray(path, dtype=float), spacing)
        d = np.gradient(self.points, axis=0)
        self.heading = np.arctan2(d[:, 1], d[:, 0])
        steps = np.hypot(*np.diff(self.points, axis=0).T)
        self.remaining = np.concatenate([np.cumsum(steps[::-1])[::-1], [0.0]])
        self.index = 0

    @property
    def last(self) -> int:
        return len(self.points) - 1

    def advance(self, point: np.ndarray, window: float = 1.0) -> int:
        """Moves to the closest path point within `window` meters ahead and returns its index."""
        ahead = self.points[self.index : self.index + int(window / self.spacing) + 1]
        self.index += int(np.argmin(np.hypot(*(ahead - point).T)))
        return self.index

    def ahead(self, distance: float) -> int:
        return min(self.last, self.index + int(round(distance / self.spacing)))


class Controller:
    """Base class. `reset` receives the target (a path or a goal pose) before each run."""

    name = "controller"
    tolerance = 0.03

    def reset(self, target) -> None:
        raise NotImplementedError

    def initial_pose(self, robot: DifferentialDrive) -> np.ndarray:
        raise NotImplementedError

    def tracked_point(self, pose: np.ndarray, robot: DifferentialDrive) -> np.ndarray:
        return robot.control_point(pose)

    def command(self, pose: np.ndarray, robot: DifferentialDrive, dt: float) -> tuple[float, float, np.ndarray, bool]:
        """Returns (u, w, reference point, finished)."""
        raise NotImplementedError


class PathController(Controller):
    """Common logic for controllers that follow a path at a reference speed."""

    def __init__(self, speed: float = 0.5):
        self.speed = speed
        self.ref: PathReference | None = None

    def reset(self, target) -> None:
        self.ref = PathReference(target)

    def initial_pose(self, robot: DifferentialDrive) -> np.ndarray:
        phi = self.ref.heading[0]
        start = self.ref.points[0] - robot.offset * np.array([np.cos(phi), np.sin(phi)])
        return np.array([start[0], start[1], phi])

    def _progress(self, pose: np.ndarray, robot: DifferentialDrive) -> tuple[int, np.ndarray, np.ndarray, bool]:
        point = robot.control_point(pose)
        i = self.ref.advance(point)
        error = self.ref.points[i] - point
        near_end = self.ref.remaining[i] < 0.1 and np.hypot(*(self.ref.points[-1] - point)) < self.tolerance
        return i, point, error, bool(near_end)

    def _reference_speed(self, i: int, error: np.ndarray) -> float:
        return min(self.speed, self.ref.remaining[i] + float(np.hypot(*error)))


class Lyapunov(PathController):
    """Inverse kinematics of the control point plus proportional error feedback.

        [u, w] = J(phi)^-1 (v_ref + K e),   K = diag(kx, ky)

    With the velocities applied exactly the error obeys e' = -K e, so it
    decays exponentially (Lyapunov function V = e'e / 2).
    """

    name = "Lyapunov"

    def __init__(self, kx: float = 0.5, ky: float = 0.5, speed: float = 0.5):
        super().__init__(speed)
        self.kx, self.ky = kx, ky

    def command(self, pose, robot, dt):
        i, _, error, finished = self._progress(pose, robot)
        if finished:
            return 0.0, 0.0, self.ref.points[i], True
        v = self._reference_speed(i, error)
        desired = np.zeros(2) if i == self.ref.last else v * np.array([np.cos(self.ref.heading[i]), np.sin(self.ref.heading[i])])
        phi, a = pose[2], robot.offset
        J = np.array([[np.cos(phi), -a * np.sin(phi)], [np.sin(phi), a * np.cos(phi)]])
        u, w = np.linalg.solve(J, desired + np.array([self.kx, self.ky]) * error)
        return float(u), float(w), self.ref.points[i], False


class PurePursuit(PathController):
    """Steers towards the path point `lookahead` meters ahead: w = 2 v sin(alpha) / d."""

    name = "Pure pursuit"

    def __init__(self, lookahead: float = 0.4, speed: float = 0.5):
        super().__init__(speed)
        self.lookahead = lookahead

    def command(self, pose, robot, dt):
        i, point, error, finished = self._progress(pose, robot)
        if finished:
            return 0.0, 0.0, self.ref.points[i], True
        target = self.ref.points[self.ref.ahead(self.lookahead)]
        delta = target - point
        distance = float(np.hypot(*delta))
        if distance < 1e-6:
            return 0.0, 0.0, self.ref.points[i], False
        alpha = _wrap(np.arctan2(delta[1], delta[0]) - pose[2])
        v = min(self._reference_speed(i, error), distance)
        u = v * np.cos(alpha)
        w = 2.0 * v * np.sin(alpha) / max(distance, 1e-3)
        return float(u), float(w), self.ref.points[i], False


class MPC(PathController):
    """Model predictive control over `horizon` steps.

    Minimizes q * sum |p_k - r_k|^2 + r * sum |du_k|^2, where p_k is the
    predicted control point and r_k the path point the robot should reach
    at step k when moving at the reference speed. Solved with a few
    Gauss-Newton iterations, warm-started with the previous solution.
    """

    name = "MPC"

    def __init__(self, horizon: int = 10, q: float = 5.0, r: float = 0.5, speed: float = 0.5, iterations: int = 3):
        super().__init__(speed)
        self.horizon, self.q, self.r, self.iterations = horizon, q, r, iterations
        self._plan: np.ndarray | None = None
        self._last = np.zeros(2)

    def reset(self, target) -> None:
        super().reset(target)
        self._plan = None
        self._last = np.zeros(2)

    def command(self, pose, robot, dt):
        i, _, error, finished = self._progress(pose, robot)
        if finished:
            return 0.0, 0.0, self.ref.points[i], True
        n = max(1, int(self.horizon))
        idx = [min(self.ref.last, i + int(round(self.speed * dt * (k + 1) / self.ref.spacing))) for k in range(n)]
        v = self._reference_speed(i, error)
        targets = self.ref.points[idx]

        plan = self._plan
        if plan is None or len(plan) != n:
            plan = np.tile([v, 0.0], (n, 1))
        else:
            plan = np.vstack([plan[1:], plan[-1:]])

        sq, sr = np.sqrt(self.q), np.sqrt(self.r)

        def residuals(flat: np.ndarray) -> np.ndarray:
            controls = flat.reshape(n, 2)
            state = pose.copy()
            out = []
            for k in range(n):
                state = robot.step(state, controls[k, 0], controls[k, 1], dt)
                out.append(sq * (robot.control_point(state) - targets[k]))
            previous = np.vstack([self._last, controls[:-1]])
            out.append(sr * (controls - previous).ravel())
            return np.concatenate([np.ravel(o) for o in out])

        x = plan.ravel().astype(float)
        bounds = np.tile([robot.max_speed, robot.max_turn_rate], n)
        for _ in range(self.iterations):
            res = residuals(x)
            jac = np.empty((len(res), len(x)))
            for j in range(len(x)):
                dx = np.zeros_like(x)
                dx[j] = 1e-5
                jac[:, j] = (residuals(x + dx) - res) / 1e-5
            step = np.linalg.solve(jac.T @ jac + 1e-6 * np.eye(len(x)), -jac.T @ res)
            x = np.clip(x + step, -bounds, bounds)

        self._plan = x.reshape(n, 2)
        u, w = self._plan[0]
        self._last = np.array([u, w])
        return float(u), float(w), self.ref.points[i], False


class PoseControl(Controller):
    """Moves the axle center to (x, y) with heading phi using polar coordinates.

        u = k1 cos(alpha) l
        w = k2 alpha + k1 cos(alpha) sin(alpha) (alpha + theta) / alpha
    """

    name = "Pose"
    tolerance = 0.02

    def __init__(self, k1: float = 0.2, k2: float = 0.2, start: Pose = (0.0, 0.0, 0.0)):
        self.k1, self.k2 = k1, k2
        self.start = np.array(start, dtype=float)
        self.goal = np.zeros(3)

    def reset(self, target) -> None:
        self.goal = np.array(target, dtype=float)

    def initial_pose(self, robot):
        return self.start.copy()

    def tracked_point(self, pose, robot):
        return pose[:2].copy()

    def command(self, pose, robot, dt):
        delta = self.goal[:2] - pose[:2]
        distance = float(np.hypot(*delta))
        if distance < self.tolerance:
            return 0.0, 0.0, self.goal[:2], True
        bearing = np.arctan2(delta[1], delta[0])
        alpha = _wrap(bearing - pose[2])
        theta = _wrap(bearing - self.goal[2])
        u = self.k1 * np.cos(alpha) * distance
        if abs(alpha) < 1e-6:
            w = self.k2 * alpha + self.k1 * (alpha + theta)
        else:
            w = self.k2 * alpha + self.k1 * np.cos(alpha) * np.sin(alpha) * (alpha + theta) / alpha
        return float(u), float(w), self.goal[:2], False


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
        return float(np.mean(np.sum(self.error**2, axis=1))) if len(self.u) else 0.0

    @property
    def iae(self) -> float:
        """Integral of the absolute position error in m·s."""
        return float(np.sum(np.hypot(*self.error.T)) * self.dt)


@dataclass
class Simulation:
    """Runs a controller one step at a time, so parameters can change while it runs."""

    controller: Controller
    target: object
    robot: DifferentialDrive = field(default_factory=DifferentialDrive)
    dt: float = 0.1
    start: Pose | None = None
    max_time: float = 300.0

    def __post_init__(self):
        self.reset()

    def reset(self) -> None:
        self.controller.reset(self.target)
        self.pose = np.array(self.start, dtype=float) if self.start is not None else self.controller.initial_pose(self.robot)
        self.poses = [self.pose]
        self.points = [self.controller.tracked_point(self.pose, self.robot)]
        self.references: list[np.ndarray] = []
        self.us: list[float] = []
        self.ws: list[float] = []
        self.finished = False
        self.reached = False

    @property
    def time(self) -> float:
        return len(self.us) * self.dt

    def step(self) -> bool:
        """Advances one time step. Returns False once the run is over."""
        if self.finished:
            return False
        if self.time >= self.max_time:
            self.finished = True
            return False
        u, w, ref, done = self.controller.command(self.pose, self.robot, self.dt)
        if done:
            self.finished = self.reached = True
            return False
        u, w = self.robot.limit(u, w)
        self.pose = self.robot.step(self.pose, u, w, self.dt)
        self.poses.append(self.pose)
        self.points.append(self.controller.tracked_point(self.pose, self.robot))
        self.references.append(np.asarray(ref, dtype=float))
        self.us.append(u)
        self.ws.append(w)
        return True

    def run(self) -> TrackingResult:
        while self.step():
            pass
        return self.result()

    def result(self) -> TrackingResult:
        return TrackingResult(
            robot=self.robot,
            dt=self.dt,
            pose=np.array(self.poses),
            point=np.array(self.points),
            reference=np.array(self.references).reshape(-1, 2),
            u=np.array(self.us),
            w=np.array(self.ws),
            reached=self.reached,
        )


def follow_path(
    path: np.ndarray,
    robot: DifferentialDrive | None = None,
    start: Pose | None = None,
    speed: float = 0.5,
    gains: tuple[float, float] = (0.5, 0.5),
    dt: float = 0.1,
    max_time: float = 300.0,
    controller: Controller | None = None,
) -> TrackingResult:
    """Follows `path` with the Lyapunov controller, or with `controller` if given."""
    controller = controller or Lyapunov(gains[0], gains[1], speed)
    sim = Simulation(controller, path, robot or DifferentialDrive(), dt=dt, start=start, max_time=max_time)
    return sim.run()


def go_to_pose(
    goal: Pose,
    start: Pose = (0.0, 0.0, 0.0),
    robot: DifferentialDrive | None = None,
    gains: tuple[float, float] = (0.2, 0.2),
    dt: float = 0.1,
    max_time: float = 120.0,
) -> TrackingResult:
    """Moves the robot's axle center to (x, y) and turns it to heading phi."""
    controller = PoseControl(gains[0], gains[1], start)
    sim = Simulation(controller, goal, robot or DifferentialDrive(), dt=dt, max_time=max_time)
    return sim.run()


def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)
