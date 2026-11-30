"""The skills output mode: every 0.4 s the model chooses a skill, and code turns the choice into motion at the 10 Hz of the input series.

- walk: toward the goal at the chosen speed, avoiding both other agents with the pass's velocity obstacle and no side (vo_pass_substeps
  with side None), each inflated by WALK_MARGIN_M, the speed capped at the chosen speed, inside the walls. With no agent on a collision
  course it is the plain walk (walk_substeps), a straight line once the walker heads at the goal, with two exceptions: a walk entered above
  the chosen speed slows as fast as the bound allows (candidate_velocities drops faster candidates), and near a wall the walk brakes for it
  (can_stop_inside).
- pass: toward the goal at the chosen speed, avoiding both other agents with a velocity obstacle, on the chosen side of the named one
  (vo_pass_substeps), inside the walls. It lasts until another skill is chosen.
- wait: slow to a stop and stand.
- continue: keep the current skill with its agent, side and speed.

The pass picks, at every 0.1 s sub-step, the velocity closest to the preferred velocity (straight to the goal at the chosen speed, slowing
to stop at it) among candidates sampled from the admissible set around the walker's current velocity (a change of at most
VO_MAX_ACCEL_M_S2 * SUB_DT) that keep every other agent's velocity obstacle clear for VO_HORIZON_S, and, for the named agent, that keep it
on the chosen side. Inside a 0.4 s decision the other agents are read from the trip's 10 Hz input series at every sub-step (position,
and velocity as the observation defines it), never from their future in the text. The walker's 10 Hz velocity carries over from one
decision to the next, and it is the walker's velocity at the end of the last sub-step. Every skill changes that velocity by at most
VO_MAX_ACCEL_M_S2 * SUB_DT per sub-step, so a switch between skills turns and changes speed smoothly.

The social-force pass (SidedSocialForce, pass_substeps, FORCE_CONFIG) stays in this file only for comparison on this branch. It is not
used by SkillPlanner.

Sides. "left" / "right" keep the agent on the walker's left or right, judged along d, the walker's direction to its goal. "in front" /
"behind" cross ahead of or behind a moving agent's direction of travel. They are offered when the agent moves at CROSSING_MIN_SPEED_M_S
or more and its direction is within CROSSING_ANGLES_DEG of d, and the others get "left" / "right". A side is offered only when the walls
leave room to pass there (side_is_free).
"""

import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from preprocessing.bi3_derived import INPUT_HZ, SCORED_STEP
from traj_gen.agents import PERSON_BODY_RADIUS_M, SPEED_CAP_M_S, agent_kind, pair_distances, room_half_side
from traj_gen.observation import load_prompt
from traj_gen.observation.scene import DT, Scene, person_name, series_velocity
from traj_gen.outputs.planner import QueryPlanner

# Importing pysocialforce sets the root logger to DEBUG, adds a stderr handler and opens file.log in the working directory
# (pysocialforce/utils/logging.py). Both are undone right after the import.
_root_logger = logging.getLogger()
_root_level, _log_file_existed = _root_logger.level, Path("file.log").exists()
from pysocialforce.forces import DesiredForce, ObstacleForce, SocialForce  # noqa: E402
from pysocialforce.scene import EnvState, PedState  # noqa: E402
from pysocialforce.utils import Config, stateutils  # noqa: E402
from pysocialforce.utils import logging as pysocialforce_logging  # noqa: E402

for _handler in (pysocialforce_logging.c_handler, pysocialforce_logging.f_handler):
    _root_logger.removeHandler(_handler)
    _handler.close()
_root_logger.setLevel(_root_level)
_log_file = Path(pysocialforce_logging.f_handler.baseFilename)
if not _log_file_existed:
    try:
        if _log_file.stat().st_size == 0:
            _log_file.unlink()
    except FileNotFoundError:  # another process importing this module from the same working directory removed it first
        pass


SUB_DT = 1 / INPUT_HZ  # s per sub-step of a skill. SCORED_STEP sub-steps make one 0.4 s decision
CROSSING_MIN_SPEED_M_S = 0.15     # an agent at least this fast can be crossed in front of or behind
CROSSING_ANGLES_DEG = (45.0, 135.0)  # ... when its direction of travel is within this range of the walker's direction to its goal
PASS_CAP_MULTIPLIER = 1.3  # the walker's speed in a pass is capped at this times the chosen speed (the package's max_speed_multiplier)
# Velocity obstacle pass.
# Time horizon: a convention, not a measurement. The RVO2 library examples use 5 s (Blocks, Roadmap) and 10 s (Circle) (github.com/snape/RVO2 examples).
VO_HORIZON_S = 5.0
# Edge-to-edge margin added to the contact distance, by the other agent's kind. A convention within the 0.2 to 0.4 m lateral distances tested by
# Pacchierotti, Christensen and Jensfelt 2006 (RO-MAN, "Evaluation of passing distance for social robots") and above the 0.2 m discomfort distance of
# Chen, Liu, Kreiss and Alahi 2019 (ICRA, CrowdNav). Not a measured pedestrian gap.
VO_MARGIN_M = {"robot": 0.3, "human": 0.3}
# Edge-to-edge margin added to the contact distance in walk, for both kinds of agent. The coordinator's choice from an open-loop replay test of
# the recorded replies, not a published value: /persistent/projects/HRI/scratchpad/bi3_skill_gen/full_study/contact_cause/FINDINGS.md, section
# "Walk with avoidance".
WALK_MARGIN_M = 0.1
# s * m/s. van den Berg, Lin and Manocha 2008 give the penalty form w / tc + |v_pref - v| but no value for w.
VO_PENALTY_WEIGHT = 1.0
# The penalty is infinite for a candidate that closes on an agent whose inflated radius the walker is already inside (time to collision 0),
# and the source does not rank such candidates. Adjustment: vo_select ranks them after every other candidate by the same penalty form
# against the contact radius, and those already inside the contact radius last, by their speed toward the agent's centre.
# Maximum acceleration (m/s^2) of the walker in a pass, the bound of the admissible set of van den Berg, Lin and Manocha 2008 (Sec. IV-B):
# AV(v) = {v' : |v'| < v_max and |v' - v| < a_max dt}, with v the walker's current velocity and dt = SUB_DT. The value is a convention, not a
# measured limit for passing: above the mean start-up acceleration of pedestrians at signal-controlled crosswalks, 0.14 g (about 1.4 m/s^2)
# (SAE paper 2001-01-0896, "Pedestrian Behavior at Signal-Controlled Crosswalks", abstract), and below the social-force goal force's
# acceleration from rest, (1.3 m/s) / (0.5 s) = 2.6 m/s^2 (Helbing and Molnar 1995's relaxation time).
VO_MAX_ACCEL_M_S2 = 2.0
VO_SPEEDS = 11    # speeds of the unbounded grid (grid_velocities), evenly from cap / VO_SPEEDS to the cap
VO_HEADINGS = 72  # headings of the unbounded grid, evenly spaced over the circle
VO_LATTICE_STEPS = 8  # candidates: a square lattice of spacing VO_MAX_ACCEL_M_S2 * SUB_DT / VO_LATTICE_STEPS over the admissible disc (about 200
                      # points; the paper samples 250 velocities evenly over the admissible set)
# Social-force pass (kept for comparison on this branch, not used by SkillPlanner): force parameters. Goal force and pedestrian force: the package's DefaultConfig (the configuration its Simulator runs). Wall force: the
# fallbacks of ObstacleForce._get_force, since DefaultConfig's (factor 10, threshold 3.0 m) push harder than the goal force at every
# station's standing point. Keyed by the forces' snake-case class names, as Force.init looks them up.
FORCE_CONFIG = Config({"desired_force": {"factor": 1.0, "relaxation_time": 0.5, "goal_threshold": 0.2},
                       "sided_social_force": {"factor": 5.1, "lambda_importance": 2.0, "gamma": 0.35, "n": 2, "n_prime": 3},
                       "obstacle_force": {"factor": 1.0, "sigma": 0.2, "threshold": 0.2}})
WALL_POINTS_PER_M = 10  # wall sampling of the package's EnvState (its default resolution)
SIDE_ROOM_M = PERSON_BODY_RADIUS_M  # a side is free when the wall is at least the contact distance plus this beyond the agent's centre
SIDES = {"crossing": ("in front", "behind"), "beside": ("left", "right")}
REPLY_AGENTS = {"robot": "robot", "human": "person"}  # an other agent's kind -> its name in the reply's agent field


# Kept for comparison on this branch: SidedSocialForce and pass_substeps are not used by SkillPlanner.
class SidedSocialForce(SocialForce):
    """The pedestrian force of PySocialForce 1.1.2 (forces.SocialForce, MIT licence, github.com/yuxiang-gao/PySocialForce), the model of
    Moussaid, Helbing, Garnier, Johansson, Combe and Theraulaz 2009, "Experimental study of the behavioural mechanisms underlying
    self-organization in human crowds", Proc. R. Soc. B 276:2755. The distance is the gap between body edges, the form of Helbing, Farkas
    and Vicsek 2000, "Simulating dynamical features of escape panic", Nature 407:487 (Eq. 2, A exp((r_ij - d_ij) / B)) and of Johansson,
    Helbing and Shukla 2007, Advances in Complex Systems 10:271 (Eq. 6). Moussaid's parameters (lambda 2.0, gamma 0.35, n 2, n' 3, factor
    5.1) were fitted to the centre distance of point-like walkers and are used here unchanged, not refit for the edge gap. Per pair, with the interaction vector D = lambda (v_other - v_self)
    + e (e: unit vector from the other to self), t = D / |D|, theta the angle from e to t and B = gamma |D|:
        f = exp(-d / B - (n' B theta)^2) t + s exp(-d / B - (n B theta)^2) left_normal(t)
    Three edits to the package's computation:
    - the turning side s is the given side (+1 keeps the other on self's left, -1 on its right) instead of -sign(theta).
    - d is the centre distance minus delta, at least 0, where delta is the pair's contact distance (the sum of the two body radii), so d
      is the gap between the body edges. Both terms are multiplied by exp(delta / B) relative to the centre-distance form, and the force
      inside contact is bounded by its value at d = 0.
    - theta is wrapped to (-pi, pi]. The package takes the difference of two arctan2 angles unwrapped, so a pair whose t and e lie on
      either side of the -x axis gets a theta near 2 pi and no force."""

    def __init__(self, side: int, delta: float):
        super().__init__()
        self.side, self.delta = side, delta

    def _get_force(self):
        lambda_importance = self.config("lambda_importance", 2.0)
        gamma = self.config("gamma", 0.35)
        n = self.config("n", 2)
        n_prime = self.config("n_prime", 3)

        pos_diff = stateutils.each_diff(self.peds.pos())  # self - other
        diff_direction, diff_length = stateutils.normalize(pos_diff)
        vel_diff = -1.0 * stateutils.each_diff(self.peds.vel())  # other - self
        interaction_vec = lambda_importance * vel_diff + diff_direction
        interaction_direction, interaction_length = stateutils.normalize(interaction_vec)
        theta = stateutils.vector_angles(interaction_direction) - stateutils.vector_angles(diff_direction)
        theta = np.angle(np.exp(1j * theta))  # wrapped to (-pi, pi]
        B = gamma * interaction_length
        distance = np.maximum(diff_length - self.delta, 0.0)

        force_velocity_amount = np.exp(-1.0 * distance / B - np.square(n_prime * B * theta))
        force_angle_amount = self.side * np.exp(-1.0 * distance / B - np.square(n * B * theta))
        force_velocity = force_velocity_amount.reshape(-1, 1) * interaction_direction
        force_angle = force_angle_amount.reshape(-1, 1) * stateutils.left_normal(interaction_direction)
        force = force_velocity + force_angle
        return np.sum(force.reshape((self.peds.size(), -1, 2)), axis=1) * self.factor


def crossing(d: np.ndarray, v: np.ndarray) -> bool:
    """Whether an agent of velocity v gets the "in front" / "behind" pair for a walker heading along the unit vector d."""
    speed = np.linalg.norm(v)
    if speed < CROSSING_MIN_SPEED_M_S:
        return False
    angle = np.degrees(np.arccos(np.clip(np.dot(d, v) / speed, -1.0, 1.0)))
    return CROSSING_ANGLES_DEG[0] <= angle <= CROSSING_ANGLES_DEG[1]


def turning_sign(side: str, xy: np.ndarray, v: np.ndarray, goal: np.ndarray, other_xy: np.ndarray, other_v: np.ndarray, previous: int) -> int:
    """The turning side s of SidedSocialForce for a side word, from t, the interaction direction the force uses (D = lambda (other_v - v)
    + unit(xy - other_xy)), and d, the walker's direction to its goal. With cross(a, b) = a_x b_y - a_y b_x:
    - "left": s = -sign(t . d), "right": s = +sign(t . d), so the push s left_normal(t) moves the walker away from that side of d;
    - "in front": s = +sign(cross(t, other_v)), "behind": s = -sign(cross(t, other_v)), so the push's component along the agent's
      velocity is positive in front and negative behind.
    The previous sign is kept when the quantity is exactly 0, or for in front / behind when the agent is slower than
    CROSSING_MIN_SPEED_M_S. Without a previous sign (0) the base sign applies: +1 left, -1 right, and for in front / behind
    -sign(cross(d, other_v)) and +sign(cross(d, other_v)), which the rule above gives for t = -d."""
    d = unit(goal - xy)
    t = unit(FORCE_CONFIG.config["sided_social_force"]["lambda_importance"] * (other_v - v) + unit(xy - other_xy))
    if side in ("left", "right"):
        s = int(np.sign(np.dot(t, d))) * (-1 if side == "left" else 1)
        base = 1 if side == "left" else -1
    elif np.linalg.norm(other_v) < CROSSING_MIN_SPEED_M_S:
        s = base = 0
    else:
        s = int(np.sign(t[0] * other_v[1] - t[1] * other_v[0])) * (1 if side == "in front" else -1)
        base = int(np.sign(d[0] * other_v[1] - d[1] * other_v[0])) * (-1 if side == "in front" else 1)
    return s or previous or base


def side_is_free(side: str, d: np.ndarray, other_xy: np.ndarray, other_v: np.ndarray, contact: float, half_side: float) -> bool:
    """Whether the walls leave room to pass an agent on a side: the distance from the agent's centre to the wall square (half side
    half_side) along the side's direction is at least contact + SIDE_ROOM_M. The direction: the agent's direction of travel (in front),
    against it (behind), the right normal of d (left: the walker passes on the agent's right as seen along d) or its left normal (right)."""
    n = {"in front": other_v, "behind": -other_v, "left": np.array([d[1], -d[0]]), "right": np.array([-d[1], d[0]])}[side]
    n = n / np.linalg.norm(n)
    with np.errstate(divide="ignore", invalid="ignore"):  # a zero component never reaches that pair of walls
        reach = np.where(n != 0, (half_side * np.sign(n) - other_xy) / n, np.inf)
    return float(reach.min()) >= contact + SIDE_ROOM_M


def unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else np.zeros(2)


def pass_substeps(xy: np.ndarray, v: np.ndarray, goal: np.ndarray, speed: float, other: np.ndarray, j: int, side: str, sign: int, delta: float,
                  half_side: float, n: int) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, int]:
    """n sub-steps of SUB_DT of a pass from sample j of the passed agent's (N, 2) 10 Hz series, inside walls of half side half_side. Sub-step
    k reads the agent at sample j + k (position, and series_velocity), re-reads the turning sign (turning_sign, from sign), takes the
    walker's acceleration from the package's forces on a two-agent state (row 0 the walker, row 1 the agent): the goal force toward goal
    at the desired speed, the sided pedestrian force from the agent (on the edge gap: delta is the pair's contact distance) and the wall force. It integrates the walker as the package's
    PedState.step does: v <- v + dt a capped at min(PASS_CAP_MULTIPLIER speed, the person speed cap), then xy <- xy + dt v. A sub-step
    whose pedestrian force is not finite (|D| = 0 with the centres inside the contact distance, where B = 0) uses the goal and wall forces only. Returns the
    (n, 2) walker positions, its velocity and the turning sign after the last sub-step, the (n,) centre distances to the agent at
    samples j + 1 .. j + n, and the number of sub-steps without the pedestrian force."""
    h = half_side
    wall_points = EnvState([(-h, h, -h, -h), (-h, h, h, h), (-h, -h, -h, h), (h, h, -h, h)], WALL_POINTS_PER_M).obstacles
    cap = np.array([min(PASS_CAP_MULTIPLIER * speed, SPEED_CAP_M_S["human"])])
    positions, distances, nonfinite = [], [], 0
    for k in range(n):
        other_xy, other_v = other[j + k], series_velocity(other, j + k)
        sign = turning_sign(side, xy, v, goal, other_xy, other_v, sign)
        peds = PedState(np.array([[*xy, *v, *goal], [*other_xy, *other_v, *other_xy]]), None, Config({"agent_radius": PERSON_BODY_RADIUS_M}))
        peds.max_speeds = np.array([speed, 0.0])  # DesiredForce reads the desired speed from max_speeds
        goal_and_walls, pedestrian = (DesiredForce(), ObstacleForce()), SidedSocialForce(sign, delta)
        for force in (*goal_and_walls, pedestrian):
            force.init(SimpleNamespace(peds=peds, get_obstacles=lambda: wall_points), FORCE_CONFIG)
        a = sum(force.get_force() for force in goal_and_walls)[0]
        with np.errstate(invalid="ignore", divide="ignore"):
            a_pedestrian = pedestrian.get_force()[0]
        if np.isfinite(a_pedestrian).all():
            a = a + a_pedestrian
        else:
            nonfinite += 1
        v = PedState.capped_velocity((v + SUB_DT * a)[None], cap)[0]
        xy = xy + SUB_DT * v
        positions.append(xy)
        distances.append(np.linalg.norm(xy - other[j + k + 1]))
    return np.array(positions), v, sign, np.array(distances), nonfinite


def time_to_collision(p: np.ndarray, w: np.ndarray, radius: float) -> np.ndarray:
    """For (M, 2) candidate relative velocities w and the relative position p (walker minus agent): the smallest t >= 0 with
    |p + w t| <= radius, inf if none. If |p| <= radius already: 0 for a closing candidate (w . p < 0), inf for one moving apart."""
    wp, ww, pp = w @ p, np.einsum("ij,ij->i", w, w), float(p @ p)
    if pp <= radius ** 2:
        return np.where(wp < 0, 0.0, np.inf)
    disc = wp ** 2 - ww * (pp - radius ** 2)  # the quadratic's discriminant, divided by 4
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (-wp - np.sqrt(disc)) / ww
    return np.where((ww > 0) & (disc >= 0) & (t >= 0), t, np.inf)


def candidate_velocities(v: np.ndarray, v_pref: np.ndarray, cap: float) -> np.ndarray:
    """The (M, 2) candidates from the admissible set around the current velocity v: the disc of radius r = VO_MAX_ACCEL_M_S2 * SUB_DT
    sampled by a square lattice (VO_LATTICE_STEPS steps per radius), the point of the disc closest to v_pref, and the largest slowing
    (v - min(r, |v|) v / |v|). A candidate faster than max(cap, |v| - r) is dropped, so a walker above the cap slows as fast as the bound
    allows."""
    r = VO_MAX_ACCEL_M_S2 * SUB_DT
    k = np.arange(-VO_LATTICE_STEPS, VO_LATTICE_STEPS + 1) * r / VO_LATTICE_STEPS
    lattice = np.stack(np.meshgrid(k, k), axis=-1).reshape(-1, 2)
    lattice = lattice[np.linalg.norm(lattice, axis=1) <= r + 1e-12]
    to_pref = v_pref - v
    toward = v + to_pref * min(1.0, r / np.linalg.norm(to_pref)) if np.linalg.norm(to_pref) > 0 else v
    speed = float(np.linalg.norm(v))
    slowest = v - min(r, speed) * unit(v) if speed > 0 else v
    candidates = np.vstack([toward, slowest, v + lattice])
    return candidates[np.linalg.norm(candidates, axis=1) <= max(cap, speed - r) + 1e-9]


def grid_velocities(v_pref: np.ndarray, cap: float) -> np.ndarray:
    """The (M, 2) velocities without the acceleration bound: v_pref, the zero velocity, and the polar grid of VO_SPEEDS speeds
    (cap / VO_SPEEDS .. cap) times VO_HEADINGS headings. vo_pass_substeps steers toward the best of them that keeps the side when no
    admissible candidate does yet."""
    speeds = cap * np.arange(1, VO_SPEEDS + 1) / VO_SPEEDS
    angles = 2 * np.pi * np.arange(VO_HEADINGS) / VO_HEADINGS
    grid = (speeds[:, None, None] * np.stack([np.cos(angles), np.sin(angles)], axis=1)[None]).reshape(-1, 2)
    return np.vstack([v_pref, np.zeros(2), grid])


def stopping_speed(distance: float) -> float:
    """The largest speed s from which the walker, after one sub-step at s, can still stop within distance at VO_MAX_ACCEL_M_S2:
    s SUB_DT + s^2 / (2 VO_MAX_ACCEL_M_S2) <= distance (the stopping condition of can_stop_inside, applied to the goal)."""
    a_dt = VO_MAX_ACCEL_M_S2 * SUB_DT
    return float(-a_dt + np.sqrt(a_dt ** 2 + 2 * VO_MAX_ACCEL_M_S2 * distance))


def preferred_velocity(xy: np.ndarray, goal: np.ndarray, speed: float) -> np.ndarray:
    """The preferred velocity of walk and pass: toward the goal at speed, capped at the stopping_speed of the distance left so the walker
    slows to stop at the goal (s SUB_DT <= distance, so it never steps past it). Zero at the goal."""
    step = goal - xy
    distance = float(np.linalg.norm(step))
    return min(speed, stopping_speed(distance)) * unit(step) if distance > 0 else np.zeros(2)


def stays_inside(xy: np.ndarray, velocities: np.ndarray, limit: float) -> np.ndarray:
    """(M, 2) per axis: whether xy + SUB_DT v stays in |x_i| <= limit, or, on an axis where the walker is already beyond the limit, whether
    it does not increase |x_i|."""
    nxt = np.abs(xy + SUB_DT * velocities)
    return np.where(np.abs(xy) > limit + 1e-12, nxt <= np.abs(xy) + 1e-12, nxt <= limit + 1e-12)


def can_stop_inside(xy: np.ndarray, candidates: np.ndarray, limit: float) -> np.ndarray:
    """(M,) whether each candidate keeps the walker inside the square |x|, |y| <= limit. On an axis where the walker is inside, xy_i +
    SUB_DT v_i stays inside and the walker can still stop before the wall it moves toward (v_i^2 / (2 a_axis) <= the distance left): the
    admissible velocities of the dynamic window approach, Fox, Burgard and Thrun 1997, "The dynamic window approach to collision
    avoidance", IEEE Robotics and Automation Magazine 4(1):23. Two adjustments:
    - a_axis = VO_MAX_ACCEL_M_S2 / sqrt(2): the acceleration bound is on the norm, and braking at a_axis on both axes at once stays within
      it, so a diagonal approach to a corner can still stop before both walls.
    - on an axis where the walker is already beyond the limit (it started there), a candidate is allowed when it does not increase
      |x_i| (stays_inside), with no stopping condition on that axis."""
    nxt = xy + SUB_DT * candidates
    left = limit - np.sign(candidates) * nxt  # distance to the wall each axis moves toward (limit - |x_i| for v_i = 0 is not used)
    braking = candidates ** 2 / (2 * VO_MAX_ACCEL_M_S2 / np.sqrt(2))
    stoppable = (candidates == 0) | (braking <= left + 1e-12) | (np.abs(xy) > limit + 1e-12)
    return (stays_inside(xy, candidates, limit) & stoppable).all(axis=1)


def vo_assess(candidates: np.ndarray, xy: np.ndarray, agents: list[tuple[np.ndarray, np.ndarray]], radii: list[float], contacts: list[float],
              passed: int, side: str, sign: int, v_pref: np.ndarray, goal: np.ndarray,
              d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For (M, 2) candidates and the other agents' (position, velocity): the (A, M) times to collision with each inflated radius (radii)
    and with each contact radius (contacts), the (A, M) speeds toward each agent's centre (positive when closing), and for the passed
    agent the (M,) side-allowed mask, the (M,) left / right sign of the closest approach judged along the unit vector d, and the (M,)
    closing mask (the rules in vo_pass_substeps; the side-allowed mask here is the closest-approach judgment, and vo_pass_substeps also
    allows the candidates that do not close). With passed None (no side) every candidate is side-allowed, with sign 0 and not closing."""
    ttc, ttc_contact, approach = (np.empty((len(agents), len(candidates))) for _ in range(3))
    side_ok, side_lr, side_closing = np.ones(len(candidates), bool), np.zeros(len(candidates)), np.zeros(len(candidates), bool)
    for a, ((p_a, v_a), radius, contact) in enumerate(zip(agents, radii, contacts)):
        p, w = xy - p_a, candidates - v_a
        ttc[a], ttc_contact[a] = time_to_collision(p, w, radius), time_to_collision(p, w, contact)
        approach[a] = -(w @ p) / max(float(np.linalg.norm(p)), 1e-12)
        if a != passed:
            continue
        closing = w @ p < 0  # implies |w| > 0
        ww = np.einsum("ij,ij->i", w, w)
        t_star = np.where(closing, -(w @ p) / np.where(closing, ww, 1.0), 0.0)  # time of closest approach, max(0, -p . w / |w|^2)
        q = p + t_star[:, None] * w
        lr = np.sign(q[:, 0] * d[1] - q[:, 1] * d[0])  # sign of cross(d, -q): +1 the agent is on the walker's left along d, -1 right
        if side in ("in front", "behind") and np.linalg.norm(v_a) >= CROSSING_MIN_SPEED_M_S:
            ahead = np.sign(q @ v_a)
            ok = (ahead == (1 if side == "in front" else -1)) | (~closing & (ahead == 0))
        else:
            want = sign if side in ("left", "right") else turning_sign(side, xy, v_pref, goal, p_a, v_a, sign)
            ok = ((lr == want) | (~closing & (lr == 0))) if want else np.ones(len(candidates), bool)
        if float((p_a - xy) @ d) <= 0:  # the walker is already past the agent along d
            ok = np.ones(len(candidates), bool)
        side_ok, side_lr, side_closing = ok, lr, closing
    return ttc, ttc_contact, approach, side_ok, side_lr, side_closing


def vo_select(candidates: np.ndarray, target: np.ndarray, ttc: np.ndarray, ttc_contact: np.ndarray, approach: np.ndarray,
              allowed: np.ndarray) -> int | None:
    """The index of the allowed candidate closest to target (the preferred velocity, or the side fallback's target in vo_pass_substeps)
    among those whose time to collision with every inflated radius exceeds VO_HORIZON_S. Without one, the allowed candidate ranked first
    by tier, then by its key within the tier:
    1. a candidate that closes on no agent whose inflated radius the walker is already inside: VO_PENALTY_WEIGHT / (the smallest time
       to collision with the inflated radii) + |target - v|, the penalty of van den Berg, Lin and Manocha 2008.
    2. a candidate that closes on an agent whose inflated radius the walker is inside, but not inside its contact radius: the same form
       with that agent's time to collision with its contact radius in place of the inflated one (adjustment: the source's penalty is
       infinite there and does not rank these candidates).
    3. a candidate that closes on an agent whose contact radius the walker is already inside: by its largest speed toward such an
       agent's centre (adjustment).
    None when nothing is allowed."""
    if not allowed.any():
        return None
    gap = np.linalg.norm(candidates - target, axis=1)
    clear = allowed & (ttc.min(axis=0) > VO_HORIZON_S)
    if clear.any():
        return int(np.argmin(np.where(clear, gap, np.inf)))
    inside = ttc == 0  # (A, M): closing on an agent whose inflated radius the walker is inside
    effective = np.where(inside, ttc_contact, ttc).min(axis=0)  # 0 only for a candidate closing inside a contact radius
    with np.errstate(divide="ignore"):
        penalty = VO_PENALTY_WEIGHT * np.where(np.isinf(effective), 0.0, 1.0 / effective) + gap
    in_contact = effective == 0
    tier = np.where(in_contact, 2, inside.any(axis=0).astype(int))
    key = np.where(in_contact, np.where(ttc_contact == 0, approach, -np.inf).max(axis=0), penalty)
    order = np.lexsort((key, tier))
    return int(order[allowed[order]][0])


def vo_pass_substeps(xy: np.ndarray, v: np.ndarray, goal: np.ndarray, speed: float, others: list[np.ndarray], radii: list[float],
                     contacts: list[float], passed: int | None, j: int, side: str | None, sign: int, half_side: float, n: int,
                     cap_multiplier: float = PASS_CAP_MULTIPLIER) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, int, int]:
    """n sub-steps of SUB_DT of a pass with a velocity obstacle and sampled velocity selection. The velocity obstacle: Fiorini and Shiller 1998,
    "Motion planning in dynamic environments using velocity obstacles", Int. J. Robotics Research 17(7):760. Sampled selection with a
    time-to-collision penalty over the admissible set of velocities reachable under a maximum acceleration: van den Berg, Lin and Manocha
    2008, "Reciprocal velocity obstacles for real-time multi-agent navigation", ICRA (the plain obstacle, since the other agents replay their
    series and do not react). The passing side is imposed by excluding the velocities that pass on the other side, an adjustment
    modelled on the enlargement of the cone on the unwanted side in HRVO, Snape, van den Berg, Guy and Manocha 2011, IEEE Trans. Robotics
    27(4):696. No published method imposes a side against a non-reacting agent.

    others are the (N, 2) 10 Hz series of both other agents, contacts their contact distances, radii those plus a margin (the inflated
    radii: VO_MARGIN_M in a pass, WALK_MARGIN_M in a walk), passed the index of the named one, read at sample j + k in sub-step k (position,
    and series_velocity), v the walker's velocity before the first sub-step. Per sub-step the candidates are sampled from the admissible set
    around the current velocity (candidate_velocities: a change of at most VO_MAX_ACCEL_M_S2 * SUB_DT, the speed capped at
    min(cap_multiplier speed, the person speed cap), with cap_multiplier PASS_CAP_MULTIPLIER in a pass and 1 in a walk), with the preferred
    velocity of preferred_velocity (speed toward the goal, slowing to stop at it, as the plain walk does). Walk: side and passed None, so no
    candidate is excluded by a side and the selection is vo_select over the wall-keeping candidates against both agents. Walls: a
    candidate is allowed only when the walker stays inside the room square shrunk by the body radius and can still stop before the wall
    (can_stop_inside). Side: for the passed agent every candidate is judged by its closest-approach offset q = p + t* w, with w = v -
    v_agent, p = xy - agent and t* = max(0, -p . w / |w|^2), so a candidate that does not close (w . p >= 0) has q = p, the agent's side
    now. The agent is on the walker's left when cross(d, -q) > 0, with d the walker's unit direction to its goal (its velocity's direction
    at the goal), and the walker passes in front of the agent when q . v_agent > 0. A closing candidate (w . p < 0) is excluded when it puts
    the agent on the wrong side. A candidate that does not close on the passed agent is never excluded by the side rule, for all four
    sides: its q is p, the agent's side now, so while the agent was on the wrong side along d every non-closing velocity would be excluded,
    including the collision-free ones, and a slow walker crept into contact (FINDINGS.md of full_study/contact_cause, "side rule excluded
    a collision-free velocity"). No candidate is excluded while the walker is past the agent along d ((agent - xy) . d <= 0, which
    includes an agent coming from behind until it draws level). The side fallback's grid targets keep the closest-approach judgment
    (vo_assess) without this exception. "left" / "right" keep sign at +1 / -1.
    "in front" / "behind" use the in front / behind rule while the agent moves at CROSSING_MIN_SPEED_M_S or more, and store the left /
    right sign of the chosen velocity when it closes. Below that speed they keep the stored sign (turning_sign for the first value, and no
    constraint while it is 0). Selection: vo_select over the candidates that keep the walls and the side. When none keeps the side, the
    walker steers toward the side: vo_select over the unbounded velocities (grid_velocities) that keep the side and the room gives a target,
    and vo_select over the wall-keeping candidates with that target in place of the preferred velocity is taken (an adjustment of the side
    rule to the bound). With no such target the side is dropped, and with no wall-keeping candidate the one that overshoots the walls least
    is taken. Returns the (n, 2) walker positions, its velocity and the side sign after the last sub-step, the (n,) centre distances to the
    passed agent (with passed None, to the nearer agent) at samples j + 1 .. j + n, 0 (the count of sub-steps without a finite force, kept
    for the social-force pass's return shape), and the number of avoiding sub-steps: those whose selected velocity differs by more than 1e-9
    from the plain walk's from the same state (bounded_toward(v, the preferred velocity), as walk_substeps takes it) while the plain walk's
    velocity is not clear of every inflated radius for VO_HORIZON_S, so the other agents caused the change (not the walls or a speed above
    the cap)."""
    limit = half_side - PERSON_BODY_RADIUS_M
    cap = min(cap_multiplier * speed, SPEED_CAP_M_S["human"])
    if side in ("left", "right"):
        sign = 1 if side == "left" else -1
    positions, distances, avoiding, v = [], [], 0, np.asarray(v, float)
    for k in range(n):
        v_pref = preferred_velocity(xy, goal, speed)
        plain = bounded_toward(v, v_pref)
        d = unit(goal - xy)
        if not d.any():  # at the goal: judge the side along the walker's velocity
            d = unit(v)
        agents = [(series_a[j + k], series_velocity(series_a, j + k)) for series_a in others]
        candidates = candidate_velocities(v, v_pref, cap)
        ttc, ttc_contact, approach, side_ok, side_lr, side_closing = vo_assess(candidates, xy, agents, radii, contacts, passed, side, sign,
                                                                                v_pref, goal, d)
        side_ok = side_ok | ~side_closing  # a candidate that does not close on the passed agent is never excluded by the side rule
        walls_ok = can_stop_inside(xy, candidates, limit)
        index = vo_select(candidates, v_pref, ttc, ttc_contact, approach, side_ok & walls_ok)
        if index is None and walls_ok.any():
            grid = grid_velocities(v_pref, cap)
            g_ttc, g_contact, g_approach, g_side, _, _ = vo_assess(grid, xy, agents, radii, contacts, passed, side, sign, v_pref, goal, d)
            target = vo_select(grid, v_pref, g_ttc, g_contact, g_approach, g_side & stays_inside(xy, grid, limit).all(axis=1))
            index = vo_select(candidates, v_pref if target is None else grid[target], ttc, ttc_contact, approach, walls_ok)
        if index is None:
            overshoot = np.abs(xy + SUB_DT * candidates).max(axis=1)
            index = vo_select(candidates, v_pref, ttc, ttc_contact, approach, overshoot <= overshoot.min() + 1e-12)
        v = candidates[index]
        if np.abs(v - plain).max() > 1e-9:
            avoiding += any(time_to_collision(xy - p_a, (plain - v_a)[None], radius)[0] <= VO_HORIZON_S
                            for (p_a, v_a), radius in zip(agents, radii))
        if side in ("in front", "behind") and side_closing[index] and side_lr[index] != 0:
            sign = int(side_lr[index])
        xy = xy + SUB_DT * v
        positions.append(xy)
        distances.append(min(np.linalg.norm(xy - others[a][j + k + 1]) for a in (range(len(others)) if passed is None else [passed])))
    return np.array(positions), v, sign, np.array(distances), 0, avoiding


def bounded_toward(v: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The velocity of the admissible set around v (a change of at most VO_MAX_ACCEL_M_S2 * SUB_DT) closest to target: target itself when it
    is within reach, otherwise the point of the disc toward it."""
    change = target - v
    r = VO_MAX_ACCEL_M_S2 * SUB_DT
    return v + change * min(1.0, r / np.linalg.norm(change)) if np.linalg.norm(change) > r else target


def walk_substeps(xy: np.ndarray, v: np.ndarray, goal: np.ndarray, speed: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """n sub-steps of SUB_DT of the plain walk toward goal at speed, ignoring the other agents, from the walker's velocity v: each sub-step
    takes the velocity of the admissible set closest to the preferred velocity (preferred_velocity: speed toward the goal, slowing to stop at
    it), as the pass's selection does with no agent to avoid, so a switch into walk turns and changes speed at most at VO_MAX_ACCEL_M_S2.
    SkillPlanner does not execute it: its walk is vo_pass_substeps with no side, which gives these velocities while no agent is on a
    collision course, except when entered above the chosen speed or braking near a wall. It is the reference for walk_avoiding_substeps.
    Returns the (n, 2) positions and the final velocity."""
    positions, v = [], np.asarray(v, float)
    for _ in range(n):
        v = bounded_toward(v, preferred_velocity(xy, goal, speed))
        xy = xy + SUB_DT * v
        positions.append(xy)
    return np.array(positions), v


def wait_substeps(xy: np.ndarray, v: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """n sub-steps of SUB_DT of a wait: the walker slows to a stop at VO_MAX_ACCEL_M_S2 from its velocity v and then stands. Returns the
    (n, 2) positions and the final velocity."""
    positions, v = [], np.asarray(v, float)
    for _ in range(n):
        v = bounded_toward(v, np.zeros(2))
        xy = xy + SUB_DT * v
        positions.append(xy)
    return np.array(positions), v


class SkillPlanner(QueryPlanner):
    """The skills mode for a planned person: a reply is one skill choice (parse), executed for one 0.4 s step at 10 Hz (positions). The
    planner is made per episode and holds the skill under way, the walker's 10 Hz velocity and heading, the options of the current
    turn (closing_text), the record of the last decision (plan_record) and the passes so far (manifest_fields). Speeds of a reply are in
    the units, and a speed above the person speed cap is cut to it. A pass is executed by a velocity obstacle (vo_pass_substeps) against both
    other agents, each inflated by its VO_MARGIN_M beyond the pair's contact distance as scored (agents.pair_distances, the sum of the two
    body radii). delta_m of a pass is that contact distance and margin_m the margin of the passed agent. A walk is the same velocity obstacle
    with no side, each agent inflated by WALK_MARGIN_M, the speed capped at the chosen speed. walk_avoiding_substeps in the record of a walk
    decision counts its sub-steps whose velocity differs from the plain walk's because the plain walk was on a collision course with an
    inflated radius (vo_pass_substeps; None for the other skills). The social-force pass is not used."""

    name = "skills"
    template = system_template = followup_template = reply_template = "skills"
    key = "skill"
    scored_distance_framings = True
    scored_sizes = True

    def __init__(self, exp, trip, framing, thinking):
        super().__init__(exp, trip, framing, thinking)
        self.others = {REPLY_AGENTS[agent_kind(a)]: a for a in trip["tracks"] if a != trip["agent"]}  # reply agent name -> agent id
        self.names = {agent: "the robot" if agent == "robot" else person_name(i) for agent, i in self.others.items()}  # reply agent name -> its name in the prompts
        self.current = None    # the skill under way: skill, agent, side, speed_m_s, requested_m_s, delta_m (the pair's contact distance)
        self.sign = 0          # the turning sign of the pass under way
        self.velocity = None   # the walker's velocity (m/s) at the end of the last sub-step, None before the first decision
        self.heading = None    # its last heading while moving (radians in the room frame)
        self.offered = None    # the options of the current turn: {"continue": bool, "agents": {reply agent: [sides]}}
        self.record, self.passes, self.decisions, self.switches = None, [], 0, 0

    def max_steps(self, remaining: int) -> int:
        return 1

    def reply_fields(self) -> dict:
        return {}

    @property
    def prefill(self) -> str:
        return '{"skill": "'

    def closing_text(self, scene: Scene) -> str:
        """The option list of this turn, which parse checks replies against: continue (once a skill is under way), walk, wait, and per
        other agent its wording pair minus the sides the walls block."""
        u, d = self.units, unit(scene.goal_xy - scene.track[-1])
        half_side = room_half_side(scene.site, "human")
        self.offered = {"continue": self.current is not None, "agents": {}}
        lines = []
        if self.current is not None:
            c = self.current
            fields = {"unit": u.name, "speed": u.len_text(c["speed_m_s"]) if c["speed_m_s"] is not None else None}
            if c["skill"] == "pass":
                fields |= {"agent": c["agent"], "name": self.names[c["agent"]], "side": c["side"]}
            lines.append(load_prompt("skill_options", f"continue_{c['skill']}").format(**fields))
        lines += [load_prompt("skill_options", "walk"), load_prompt("skill_options", "wait")]
        for p in scene.others:
            agent = REPLY_AGENTS[p["kind"]]
            name = self.names[agent]
            contact = pair_distances(self.trip["agent"], p["id"], scene.site)[0]
            sides = [s for s in SIDES["crossing" if crossing(d, p["velocity"]) else "beside"]
                     if side_is_free(s, d, p["xy"], p["velocity"], contact, half_side)]
            if not sides:
                continue
            self.offered["agents"][agent] = sides
            phrases = [load_prompt("skill_options", "side_" + s.replace(" ", "_")).format(name=name) for s in sides]
            lines.append(load_prompt("skill_options", f"pass_{len(sides)}").format(agent=agent, name=name, side1=phrases[0], side2=phrases[-1]))
        return load_prompt("skill_options", "list").format(lines="\n".join(lines))

    def parse(self, text: str, max_steps: int) -> dict | None:
        """The reply's fields if they are a valid choice among the options of the current turn (closing_text), else None. Invalid: no JSON
        object, an unknown skill, continue when not offered, walk or pass without a finite speed above 0, pass without an offered agent,
        and a side offered for it (both strings). Fields a skill does not use are dropped."""
        def number(x) -> bool:
            if not isinstance(x, (int, float)) or isinstance(x, bool):
                return False
            try:
                return math.isfinite(float(x))
            except OverflowError:  # an int beyond the float range
                return False
        try:
            reply = json.loads(text[text.index("{"): text.rindex("}") + 1])
        except ValueError:  # no braces or bad JSON
            return None
        skill = reply.get("skill") if isinstance(reply, dict) else None
        if skill == "wait" or (skill == "continue" and self.offered["continue"]):
            return {"skill": skill}
        if skill not in ("walk", "pass") or not number(reply.get("speed")) or reply["speed"] <= 0:
            return None
        if skill == "walk":
            return {"skill": "walk", "speed": reply["speed"]}
        agent, side = reply.get("agent"), reply.get("side")
        if not isinstance(agent, str) or not isinstance(side, str) or side not in self.offered["agents"].get(agent, ()):
            return None
        return {"skill": "pass", "agent": agent, "side": side, "speed": reply["speed"]}

    def positions(self, value, scene):
        """The walker's position after one 0.4 s step of the chosen skill, and the requested speed (m/s, 0 for wait). Advances the
        planner's state, so it is called once per executed decision."""
        if self.velocity is None:  # the first decision starts from the motion the state gives
            self.velocity, self.heading = scene.speed * np.array([np.cos(scene.heading), np.sin(scene.heading)]), scene.heading
        previous = self.current
        if value["skill"] != "continue":
            self.current = self.choice(value, scene)
            self.sign = 0
        c, xy, goal = self.current, scene.track[-1], scene.goal_xy
        j = SCORED_STEP * (len(scene.track) - 1)  # the series sample at the scene's time
        nonfinite, walk_avoiding = 0, None  # pass sub-steps without a finite force (always 0 for the velocity obstacle pass)
        ids = list(self.others.values())
        series = [np.asarray(self.trip["input_tracks_10hz"]["tracks"][a], float)[:, :2] for a in ids]
        contacts = [pair_distances(self.trip["agent"], a, scene.site)[0] for a in ids]
        if c["skill"] == "walk":
            radii = [contact + WALK_MARGIN_M for contact in contacts]
            substeps, self.velocity, _, _, _, walk_avoiding = vo_pass_substeps(xy, self.velocity, goal, c["speed_m_s"], series, radii, contacts, None,
                                                                               j, None, 0, room_half_side(scene.site, "human"), SCORED_STEP,
                                                                               cap_multiplier=1.0)
        elif c["skill"] == "wait":
            substeps, self.velocity = wait_substeps(xy, self.velocity, SCORED_STEP)
        else:
            margins = [VO_MARGIN_M[agent_kind(a)] for a in ids]
            radii = [contact + m for contact, m in zip(contacts, margins)]
            passed = ids.index(self.others[c["agent"]])
            substeps, self.velocity, self.sign, distances, nonfinite, _ = vo_pass_substeps(xy, self.velocity, goal, c["speed_m_s"], series, radii,
                                                                                           contacts, passed, j, c["side"], self.sign,
                                                                                           room_half_side(scene.site, "human"), SCORED_STEP)
            if value["skill"] == "pass":
                self.passes.append({"start_s": scene.time_s, "agent": c["agent"], "side": c["side"], "delta_m": c["delta_m"],
                                    "margin_m": margins[passed], "closest_m": np.inf})
            self.passes[-1] |= {"end_s": round(scene.time_s + DT, 3), "closest_m": min(self.passes[-1]["closest_m"], float(distances.min()))}
        if np.linalg.norm(self.velocity) > 0:
            self.heading = float(np.arctan2(self.velocity[1], self.velocity[0]))
        switched = previous is not None and any(previous.get(k) != c.get(k) for k in ("skill", "agent", "side"))
        self.decisions += 1
        self.switches += switched
        self.record = {"options": self.offered, **c, "continued": value["skill"] == "continue", "switched": switched,
                       "turning_side": {1: "left", -1: "right"}.get(self.sign) if c["skill"] == "pass" else None,
                       "substeps_m": substeps.tolist(), "nonfinite_substeps": nonfinite, "walk_avoiding_substeps": walk_avoiding}
        return substeps[-1:], np.array([c["requested_m_s"]])

    def choice(self, value: dict, scene: Scene) -> dict:
        """A new skill choice in metres: the speed cut to the person speed cap, and for a pass delta_m, the pair's contact distance."""
        c = {"skill": value["skill"], "agent": None, "side": None, "speed_m_s": None, "requested_m_s": 0.0, "delta_m": None}
        if value["skill"] == "wait":
            return c
        requested = float(self.units.length_to_metres(value["speed"]))
        c |= {"speed_m_s": min(requested, self.speed_cap), "requested_m_s": requested}
        if value["skill"] == "pass":
            c |= {"agent": value["agent"], "side": value["side"],
                  "delta_m": pair_distances(self.trip["agent"], self.others[value["agent"]], scene.site)[0]}
        return c

    def motion(self, value, scene, track):
        return self.heading, float(np.linalg.norm(self.velocity))

    def plan_record(self, value) -> dict:
        return {"reply": value, **self.record}

    def manifest_fields(self) -> dict:
        return {"decisions": self.decisions, "switches": self.switches, "passes": self.passes}
