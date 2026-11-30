"""The skills output mode (traj_gen/outputs/skills.py): wording and sides, the sided pedestrian force against the package's, passes in
synthetic scenes judged from geometry only, the 10 Hz reading of the agent being passed, the walker's state across decisions, reply
validation, the option list, and the skill labels of the GIFs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from preprocessing.bi3_derived import SCORED_STEP
from tests.fake_trips import SITE, person_trip, with_input_series
from traj_gen.agents import body_radius, pair_distances
from traj_gen.analysis.animate import load_episode
from traj_gen.harness.episodes import save_trajectory
from traj_gen.harness.presets import PRESETS
from traj_gen.observation.prompting import PromptBuilder
from traj_gen.observation.scene import Scene, track_motion
from traj_gen.outputs.skills import (FORCE_CONFIG, SUB_DT, VO_MARGIN_M, VO_MAX_ACCEL_M_S2, WALK_MARGIN_M, Config, SidedSocialForce, SocialForce, candidate_velocities, crossing,
                                     pass_substeps, side_is_free, turning_sign, vo_assess, vo_pass_substeps, wait_substeps, walk_substeps)

LAAS_SITE = {**SITE, "footprint_m": [0.668, 0.668]}  # the PR2 at LAAS
HALF_SIDE = 2.0  # the 3.5 m room: walls 2.0 m from the centre
N = 120  # samples of a synthetic 10 Hz series: 12 s


def series(start, velocity, n: int = N) -> np.ndarray:
    """(n, 2) positions at 10 Hz of an agent moving at a constant velocity from start."""
    return np.asarray(start, float) + 0.1 * np.arange(n)[:, None] * np.asarray(velocity, float)


def cross(a: np.ndarray, b: np.ndarray) -> float:
    """The z component of a x b: positive when b points to the left of a."""
    return float(a[0] * b[1] - a[1] * b[0])


def pair_force(force, walker_xy, walker_v, other_xy, other_v) -> np.ndarray:
    """The force a pedestrian force with the parameters of FORCE_CONFIG gives the walker (row 0) in a two-agent scene."""
    state = np.array([[*walker_xy, *walker_v], [*other_xy, *other_v]], float)
    force.peds = SimpleNamespace(pos=lambda: state[:, :2], vel=lambda: state[:, 2:4], size=lambda: 2)
    force.config, force.factor = Config(FORCE_CONFIG.config["sided_social_force"]), FORCE_CONFIG.config["sided_social_force"]["factor"]
    return force._get_force()[0]


# Wording and sides


def test_crossing_pair_needs_the_speed_and_the_angle_range():
    d = np.array([0.0, 1.0])
    at = lambda speed, deg: speed * np.array([np.sin(np.radians(deg)), np.cos(np.radians(deg))])  # deg from d
    assert not crossing(d, at(0.14, 90)) and crossing(d, at(0.16, 90))
    assert not crossing(d, at(1.0, 44)) and crossing(d, at(1.0, 46))
    assert crossing(d, at(1.0, 134)) and not crossing(d, at(1.0, 136))
    assert crossing(d, at(1.0, -90))  # from either side


def test_turning_sign_of_each_side_word():
    """Hand-worked: the walker at the origin heading +x (goal at (3, 0)), lambda = 2, t = unit(2 (other_v - v) + unit(walker - other))."""
    xy, goal = np.zeros(2), np.array([3.0, 0.0])
    # Head-on, robot standing ahead: t = -x, so left_normal(t) = -y (the walker's right) and s = +1 keeps it on the left.
    ahead, still, walking = np.array([2.0, 0.0]), np.zeros(2), np.array([1.0, 0.0])
    assert turning_sign("left", xy, walking, goal, ahead, still, 0) == 1 and turning_sign("right", xy, walking, goal, ahead, still, 0) == -1
    # Overtaken from behind: t = +x, left_normal(t) = +y (the walker's left), so keeping the agent on the left needs s = -1.
    behind, faster = np.array([-1.0, 0.0]), np.array([1.4, 0.0])
    slow = np.array([0.6, 0.0])
    assert turning_sign("left", xy, slow, goal, behind, faster, 0) == -1 and turning_sign("right", xy, slow, goal, behind, faster, 0) == 1
    # Crossing from the walker's right to its left, ahead: t = unit(2 (-1, 0.8) + unit(-1.5, 1)) = (-0.80, 0.61), cross(t, v) = -0.64 < 0.
    crossing_xy, crossing_v = np.array([1.5, -1.0]), np.array([0.0, 0.8])
    assert turning_sign("in front", xy, walking, goal, crossing_xy, crossing_v, 0) == -1
    assert turning_sign("behind", xy, walking, goal, crossing_xy, crossing_v, 0) == 1
    assert turning_sign("in front", xy, walking, goal, crossing_xy, -crossing_v, 0) == 1
    # Too slow to read: the previous sign is kept, and without one the base sign from d applies.
    assert turning_sign("in front", xy, walking, goal, crossing_xy, np.array([0.0, 0.1]), -1) == -1
    assert turning_sign("behind", xy, walking, goal, crossing_xy, np.array([0.0, 0.1]), 1) == 1


# The force


def test_sided_force_equals_the_package_force_with_the_package_side():
    """Imported through the skills module, which restores the logging the package import changes."""
    for walker_v, other_xy, other_v, side in [((0.0, 1.0), (-0.05, 3.0), (0.0, -1.0), 1),   # head-on, agent slightly left: step right
                                              ((0.0, 1.0), (0.05, 3.0), (0.0, -1.0), -1),
                                              ((0.0, 1.0), (1.5, 1.5), (-0.8, 0.0), -1)]:  # crossing from the right
        expected = pair_force(SocialForce(), (0, 0), walker_v, other_xy, other_v)
        assert np.linalg.norm(expected) > 0.1
        np.testing.assert_allclose(pair_force(SidedSocialForce(side, 0.0), (0, 0), walker_v, other_xy, other_v), expected, rtol=1e-12, atol=1e-12)


def test_sided_force_turns_with_the_scene():
    """A pair whose t and e lie on either side of the -x axis: the package's unwrapped theta loses the force for the walker heading +x."""
    sided = SidedSocialForce(1, 0.0)
    walker_v, other_xy, other_v = np.array([1.0, 0.0]), np.array([3.0, -0.05]), np.array([-1.0, -0.1])
    base = pair_force(sided, (0, 0), walker_v, other_xy, other_v)
    assert np.linalg.norm(base) > 0.5
    for deg in (90, 180, 270):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        R = np.array([[c, -s], [s, c]])
        np.testing.assert_allclose(pair_force(sided, (0, 0), R @ walker_v, R @ other_xy, R @ other_v), R @ base, atol=1e-9)


# Passes in synthetic scenes, judged from geometry

WALKER, GOAL = np.array([0.0, -1.5]), np.array([0.0, 1.6])
D = np.array([0.0, 1.0])


def run_pass(other: np.ndarray, side: str, speed: float = 1.0, delta: float = 0.3, steps: int = 50, start_speed: float | None = None):
    v0 = speed if start_speed is None else start_speed
    return pass_substeps(WALKER, v0 * D, GOAL, speed, other, 0, side, 0, delta, HALF_SIDE, steps)[:4]


@pytest.mark.parametrize("case, other, speed", [("head-on", series((0.0, 1.5), (0.0, -1.0)), 1.0),
                                                ("standing", series((0.0, 0.0), (0.0, 0.0)), 1.0),
                                                ("overtaking", series((0.0, -0.8), (0.0, 0.4)), 1.2)])
@pytest.mark.parametrize("side", ["left", "right"])
def test_a_pass_keeps_the_agent_on_the_chosen_side(case, other, speed, side):
    positions, _, _, distances = run_pass(other, side, speed)
    k = int(np.flatnonzero(positions[:, 1] >= other[1:len(positions) + 1, 1])[0])  # the walker draws level with the agent
    beside = other[k + 1] - positions[k]
    assert np.sign(cross(D, beside)) == (1 if side == "left" else -1), case
    assert distances.min() > 0.30  # no contact on the way


@pytest.mark.parametrize("start_speed", [1.0, 0.0])
@pytest.mark.parametrize("side", ["in front", "behind"])
def test_a_crossing_pass_crosses_on_the_chosen_side(side, start_speed):
    other = series((-1.5, 0.0), (0.8, 0.0))  # crosses the walker's line x = 0 at t = 1.9 s, from its left to its right
    positions, _, _, _ = run_pass(other, side, start_speed=start_speed)
    k = int(np.flatnonzero(positions[:, 1] >= other[1:len(positions) + 1, 1])[0])  # the walker reaches the agent's line of travel
    walker_first = other[k + 1, 0] < positions[k, 0]  # the agent has not yet reached the walker's x
    assert walker_first == (side == "in front")


@pytest.mark.parametrize("side", ["left", "right"])
def test_an_agent_overtaking_the_walker_passes_on_the_chosen_side(side):
    other = series((0.05, -2.3), (0.0, 1.4))  # starts 0.8 m behind the walker, which passes at 0.6 m/s
    positions, _, _, distances = run_pass(other, side, speed=0.6, steps=40)
    k = int(np.flatnonzero(other[1:len(positions) + 1, 1] >= positions[:, 1] + 0.5)[0])  # the agent is 0.5 m past the walker
    assert np.sign(cross(D, positions[k] - other[k + 1])) == (-1 if side == "left" else 1)  # the agent on the walker's left: walker to its right
    assert distances.min() > 0.30


def test_a_larger_delta_keeps_a_larger_distance():
    other = series((0.0, 1.5), (0.0, -1.0))
    closest = [run_pass(other, "left", delta=delta)[3].min() for delta in (0.0, 0.3, 0.6)]
    assert closest[0] < closest[1] < closest[2]


def closest_to_laas_robot(robot: np.ndarray, side: str, goal_y: float, steps: int, speed: float) -> tuple[float, float]:
    """(closest centre distance, contact distance) of a person walking from WALKER up the line x = 0 to a goal at (0, goal_y) past the LAAS robot
    with the given series."""
    contact = pair_distances("human0", "robot", LAAS_SITE)[0]
    assert contact == pytest.approx(body_radius("human0", LAAS_SITE) + body_radius("robot", LAAS_SITE))
    distances = pass_substeps(WALKER, speed * D, np.array([0.0, goal_y]), speed, robot, 0, side, 0, contact, HALF_SIDE, steps)[3]
    return float(distances.min()), contact


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("speed", [1.0, 1.25])
def test_a_walker_passing_a_standing_laas_robot_on_its_line_stays_outside_contact(side, speed):
    closest, contact = closest_to_laas_robot(series((0.0, 0.0), (0.0, 0.0)), side, 1.6, 60, speed)
    print("standing LAAS robot", side, speed, "closest", closest, "contact", contact)
    assert closest > contact


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_walker_overtaking_a_laas_robot_moving_away_on_its_line_stays_outside_contact(side):
    robot = series((0.0, -0.6), (0.0, 0.3))  # moves away along the walker's line at 0.3 m/s, the walker's desired speed is 1.25 m/s
    closest, contact = closest_to_laas_robot(robot, side, 1.8, 50, 1.25)
    print("moving LAAS robot", side, "closest", closest, "contact", contact)
    assert closest > contact


# Velocity obstacle passes


def vo_run(others, kinds, side, passed=0, speed=1.0, goal=GOAL, start=WALKER, steps=50, site=LAAS_SITE, sign=0, v0=None):
    """The vo_pass_substeps of a person from start to goal past the series others (kinds: "robot" or "human", radii as SkillPlanner builds them),
    starting at v0 (default: speed toward the goal): (positions, distances to the passed agent, contact distance of the passed agent, final sign)."""
    ids = {"robot": "robot", "human": "human1"}
    contacts = [pair_distances("human0", ids[k], site)[0] for k in kinds]
    radii = [contact + VO_MARGIN_M[k] for contact, k in zip(contacts, kinds)]
    start, goal = np.array(start, float), np.array(goal, float)
    v0 = speed * (goal - start) / np.linalg.norm(goal - start) if v0 is None else np.array(v0, float)
    positions, _, sign, distances, _, _ = vo_pass_substeps(start, v0, goal, speed, others, radii, contacts, passed, 0, side, sign, HALF_SIDE, steps)
    return positions, distances, pair_distances("human0", ids[kinds[passed]], site)[0], sign


def closest_index(distances):
    return int(np.argmin(distances))


@pytest.mark.parametrize("side", ["left", "right"])
def test_vo_walker_passes_a_standing_laas_robot_on_its_line_outside_the_margin(side):
    positions, distances, contact, _ = vo_run([series((0.0, 0.0), (0.0, 0.0))], ["robot"], side, speed=1.25, steps=60)
    print("VO standing robot", side, "closest", distances.min(), "contact", contact, "end", positions[-1])
    assert distances.min() >= contact + VO_MARGIN_M["robot"] - 0.02
    assert np.linalg.norm(positions[-1] - GOAL) < 0.25 or positions[-1][1] > 1.0


@pytest.mark.parametrize("side", ["left", "right"])
def test_vo_walker_overtakes_a_laas_robot_moving_away_on_its_line(side):
    robot = series((0.0, -0.6), (0.0, 0.3))
    positions, distances, contact, _ = vo_run([robot], ["robot"], side, speed=1.25, goal=(0.0, 1.8), steps=50)
    print("VO moving robot", side, "closest", distances.min(), "contact", contact)
    assert distances.min() >= contact


@pytest.mark.parametrize("side", ["in front", "behind"])
def test_vo_walker_crosses_a_crossing_robot_on_the_chosen_side(side):
    robot = series((-1.0, 0.0), (0.3, 0.0))
    positions, distances, contact, _ = vo_run([robot], ["robot"], side, steps=50)
    k = closest_index(distances)
    q = positions[k] - robot[k + 1]
    print("VO crossing robot", side, "closest", distances.min(), "contact", contact, "q.v", q @ np.array([0.3, 0.0]))
    assert distances.min() >= contact
    assert (q @ np.array([0.3, 0.0]) > 0) == (side == "in front")


@pytest.mark.parametrize("side", ["left", "right"])
def test_vo_walker_passes_a_head_on_person_on_the_chosen_side(side):
    person = series((0.0, 1.5), (0.0, -1.0))
    positions, distances, contact, _ = vo_run([person], ["human"], side, steps=40)
    k = closest_index(distances)
    print("VO head-on person", side, "closest", distances.min(), "contact", contact)
    assert distances.min() >= contact
    assert np.sign(cross(D, person[k + 1] - positions[k])) == (1 if side == "left" else -1)


def test_vo_second_agent_is_avoided_while_passing_the_named_one():
    robot = series((0.0, 0.0), (0.0, 0.0))
    person = series((0.45, -0.3), (0.0, 0.0))  # stands near the walker's path, on its right of the robot's left-hand pass
    others = [robot, person]
    positions, distances, contact, _ = vo_run(others, ["robot", "human"], "right", speed=1.0, steps=60)
    to_person = np.linalg.norm(positions - person[1:61], axis=1)
    contact_person = pair_distances("human0", "human1", LAAS_SITE)[0]
    print("VO two agents: robot closest", distances.min(), "person closest", to_person.min(), "person contact", contact_person)
    assert to_person.min() >= contact_person and distances.min() >= contact


def test_vo_walker_starting_inside_the_margin_moves_away():
    """A walker standing inside the margin. With the goal away from the robot it leaves the margin. With the goal beyond the robot the
    selection rule keeps the zero velocity (the closest clear candidate to the preferred velocity), so the walker stands: the distance does
    not shrink."""
    robot = series((0.0, 0.0), (0.0, 0.0))
    contact = pair_distances("human0", "robot", LAAS_SITE)[0]
    start = (0.0, -(contact + 0.1))  # outside contact, inside contact + 0.2
    first = np.linalg.norm(np.array(start) - robot[0])
    _, away, _, _ = vo_run([robot], ["robot"], "left", start=start, goal=(0.0, -1.8), steps=10, v0=(0.0, 0.0))
    print("VO inside margin, goal away: start", first, "after 3 steps", away[2], "after 10", away[-1])
    assert away[0] > first and away[2] > away[0] and away[-1] >= contact + VO_MARGIN_M["robot"] - 0.02
    _, beyond, _, _ = vo_run([robot], ["robot"], "left", start=start, steps=10, v0=(0.0, 0.0))
    print("VO inside margin, goal beyond: after 10", beyond[-1])
    assert beyond.min() >= first - 1e-9


@pytest.mark.parametrize("side", ["left", "right"])
def test_vo_walker_stays_inside_the_shrunk_room(side):
    robot = series((1.6, 0.0), (0.0, 0.0))
    positions, _, _, _ = vo_run([robot], ["robot"], side, start=(1.7, -1.5), goal=(1.7, 1.6), steps=60)
    print("VO walls", side, "max |xy|", np.abs(positions).max())
    assert np.abs(positions).max() <= HALF_SIDE - 0.15 + 1e-9


def test_candidates_lie_in_the_admissible_set():
    """Every candidate is within VO_MAX_ACCEL_M_S2 * SUB_DT of the current velocity and under the cap, and the point of the disc closest to
    v_pref is among them. Above the cap only slower candidates are kept, down to the largest slowing."""
    r = VO_MAX_ACCEL_M_S2 * SUB_DT
    v, v_pref = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    c = candidate_velocities(v, v_pref, 1.3)
    assert len(c) > 150
    assert (np.linalg.norm(c - v, axis=1) <= r + 1e-9).all() and (np.linalg.norm(c, axis=1) <= 1.3 + 1e-9).all()
    toward = v + r * (v_pref - v) / np.linalg.norm(v_pref - v)
    assert np.isclose(c, toward).all(axis=1).any()
    fast = candidate_velocities(np.array([1.5, 0.0]), np.array([1.0, 0.0]), 1.0)
    assert (np.linalg.norm(fast, axis=1) <= 1.5 - r + 1e-9).all() and np.isclose(fast, [1.5 - r, 0.0]).all(axis=1).any()


@pytest.mark.parametrize("side", ["left", "right", "in front", "behind"])
def test_vo_velocity_changes_at_most_the_bound_per_substep(side):
    robot = series((-1.0, 0.0), (0.3, 0.0)) if side in ("in front", "behind") else series((0.0, 0.0), (0.0, 0.0))
    v0 = np.array([0.0, 1.0])
    positions, _, _, _ = vo_run([robot], ["robot"], side, v0=v0, steps=50)
    v = np.diff(np.vstack([WALKER, positions]), axis=0) / SUB_DT
    dv = np.linalg.norm(np.diff(np.vstack([v0, v]), axis=0), axis=1)
    print("VO bound", side, "largest change", dv.max(), "bound", VO_MAX_ACCEL_M_S2 * SUB_DT)
    assert dv.max() <= VO_MAX_ACCEL_M_S2 * SUB_DT + 1e-9


def test_vo_is_deterministic():
    robot = series((-1.0, 0.0), (0.3, 0.0))
    a = vo_run([robot], ["robot"], "behind")[0]
    b = vo_run([robot], ["robot"], "behind")[0]
    np.testing.assert_array_equal(a, b)


def test_the_agent_is_read_from_the_series_at_each_substep():
    """Far for samples 0-2, then right ahead: sub-steps 0 and 1 (position at j, j + 1, velocity from j - 1 .. j + 2) are unchanged, the
    rest react."""
    far = series((1.9, -1.9), (0.0, 0.0), 10)
    jumping = far.copy()
    jumping[3:] = [0.0, -1.0]
    a = pass_substeps(WALKER, D, GOAL, 1.0, far, 0, "left", 0, 0.3, HALF_SIDE, 4)[0]
    b = pass_substeps(WALKER, D, GOAL, 1.0, jumping, 0, "left", 0, 0.3, HALF_SIDE, 4)[0]
    np.testing.assert_array_equal(a[:2], b[:2])
    assert np.abs(a[2:] - b[2:]).min() > 1e-4


def test_walk_heading_at_the_goal_goes_straight_and_stops_at_the_goal():
    positions, v = walk_substeps(np.array([0.0, 0.0]), np.array([0.6, 0.8]), np.array([1.2, 1.6]), 1.0, 30)  # 2 m away, already at speed
    np.testing.assert_allclose(positions[:4], np.outer([0.1, 0.2, 0.3, 0.4], [0.6, 0.8]), atol=1e-12)
    np.testing.assert_allclose(positions[:, 0] * 0.8 - positions[:, 1] * 0.6, 0.0, atol=1e-12)  # on the line to the goal
    assert np.linalg.norm(positions[-1] - [1.2, 1.6]) < 1e-3 and np.linalg.norm(v) < 1e-2
    assert (np.linalg.norm(positions, axis=1) <= 2.0 + 1e-9).all()  # never past the goal


def test_a_switch_into_walk_or_wait_changes_the_velocity_at_most_by_the_bound():
    """A walker moving sideways at 1.2 m/s turns toward the goal ahead within the bound, and a wait slows it to a stop within the bound."""
    v0 = np.array([1.2, 0.0])
    for positions, v in (walk_substeps(np.array([0.0, -1.5]), v0, np.array([0.0, 1.6]), 1.0, 20), wait_substeps(np.array([0.0, -1.5]), v0, 10)):
        velocities = np.diff(np.vstack([[0.0, -1.5], positions]), axis=0) / SUB_DT
        change = np.linalg.norm(np.diff(np.vstack([v0, velocities]), axis=0), axis=1)
        assert change.max() <= VO_MAX_ACCEL_M_S2 * SUB_DT + 1e-9
    walked, v_walk = walk_substeps(np.array([0.0, -1.5]), v0, np.array([0.0, 1.6]), 1.0, 20)
    to_goal = np.array([0.0, 1.6]) - walked[-1]
    np.testing.assert_allclose(v_walk, to_goal / np.linalg.norm(to_goal), atol=1e-9)  # heading at the goal at its speed after the turn
    waited, v_wait = wait_substeps(np.array([0.0, -1.5]), v0, 10)
    assert np.linalg.norm(v_wait) == 0.0 and np.allclose(waited[-1], waited[-2])  # stopped after 6 sub-steps, then stands


# Walk with avoidance: the velocity obstacle with no side

FAR = [series((-1.8, 1.8), (0.0, 0.0)), series((1.8, -1.8), (0.0, 0.0))]  # a robot and a person standing in two corners, off the walker's line


def walk_run(others, kinds, speed=1.0, goal=GOAL, start=WALKER, steps=50, site=LAAS_SITE, v0=None):
    """The walk as SkillPlanner runs it (vo_pass_substeps with no side, radii the contact distances plus WALK_MARGIN_M, the speed capped at the
    chosen speed) from start to goal among the series others (kinds as in vo_run), starting at v0 (default: speed toward the goal):
    (positions, final velocity, contact distances, avoiding sub-steps)."""
    ids = {"robot": "robot", "human": "human1"}
    contacts = [pair_distances("human0", ids[k], site)[0] for k in kinds]
    radii = [contact + WALK_MARGIN_M for contact in contacts]
    start, goal = np.array(start, float), np.array(goal, float)
    v0 = speed * (goal - start) / np.linalg.norm(goal - start) if v0 is None else np.array(v0, float)
    positions, v, _, _, _, avoiding = vo_pass_substeps(start, v0, goal, speed, others, radii, contacts, None, 0, None, 0, HALF_SIDE, steps,
                                                       cap_multiplier=1.0)
    return positions, v, contacts, avoiding


@pytest.mark.parametrize("v0", [None, (1.0, 0.0), (0.0, 0.0)])
def test_walk_with_no_agent_near_is_the_plain_walk(v0):
    """With no agent on a collision course and a start at most at the chosen speed, the selection takes the bounded point toward the
    preferred velocity at every sub-step, so the walk gives the plain walk's sub-steps (walk_substeps), also while it turns or speeds up
    within the bound. Equal to rounding: candidate_velocities forms that point as v + (v_pref - v), walk_substeps takes v_pref itself."""
    v_start = np.array([0.0, 1.0]) if v0 is None else np.array(v0, float)
    positions, v, _, avoiding = walk_run(FAR, ["robot", "human"], v0=v_start, steps=40)
    expected, v_expected = walk_substeps(WALKER, v_start, GOAL, 1.0, 40)
    np.testing.assert_allclose(positions, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(v, v_expected, atol=1e-12, rtol=0)
    assert avoiding == 0


def test_walk_entered_above_the_chosen_speed_slows_as_fast_as_the_bound_allows():
    """Entered at 1.2 m/s sideways with a chosen speed of 1.0 m/s and no agent near, the walk drops the candidates faster than
    max(1.0, |v| - VO_MAX_ACCEL_M_S2 * SUB_DT) (candidate_velocities), so it is not the plain walk, which turns at once at up to 1.2 m/s. The
    walk's speed never rises and is at most 1.0 m/s from the second sub-step on. No agent caused the difference, so no sub-step counts as
    avoiding."""
    v0 = np.array([1.2, 0.0])
    positions, v, _, avoiding = walk_run(FAR, ["robot", "human"], v0=v0, steps=40)
    expected, _ = walk_substeps(WALKER, v0, GOAL, 1.0, 40)
    speeds = np.linalg.norm(np.diff(np.vstack([WALKER, positions]), axis=0) / SUB_DT, axis=1)
    assert avoiding == 0 and np.abs(positions - expected).max() > 0.01
    assert speeds[0] <= 1.2 - VO_MAX_ACCEL_M_S2 * SUB_DT + 1e-9 and speeds[1:].max() <= 1.0 + 1e-9
    assert np.linalg.norm(positions[-1] - GOAL) < 0.05


@pytest.mark.parametrize("kind", ["robot", "human"])
def test_walk_gets_past_an_agent_standing_on_its_line_outside_the_margin(kind):
    """A LAAS robot or a person standing on the straight line to the goal: the walker stays outside the contact distance plus WALK_MARGIN_M
    at every sub-step, gets past and reaches the goal, and avoids on some sub-steps. Tolerance: the agent stands still, so the obstacle uses
    its exact position and velocity 0, and a velocity clear of the inflated radius for VO_HORIZON_S keeps the straight sub-step outside it.
    So every sub-step position is at least the inflated radius from the agent, up to rounding (1e-9)."""
    agents = [series((0.0, 0.0), (0.0, 0.0)), FAR[1]] if kind == "robot" else [FAR[0], series((0.0, 0.0), (0.0, 0.0))]
    positions, v, contacts, avoiding = walk_run(agents, ["robot", "human"], steps=80)
    on_line = 0 if kind == "robot" else 1
    distances = np.linalg.norm(positions - agents[on_line][1:81], axis=1)
    print("walk past standing", kind, "closest", distances.min(), "contact", contacts[on_line], "avoiding", avoiding, "end", positions[-1])
    assert distances.min() >= contacts[on_line] + WALK_MARGIN_M - 1e-9
    assert np.linalg.norm(positions - agents[1 - on_line][1:81], axis=1).min() >= contacts[1 - on_line]
    assert np.linalg.norm(positions[-1] - GOAL) < 0.05 and avoiding > 0


@pytest.mark.parametrize("speed", [0.6, 1.0, 1.3])
def test_walk_speed_never_exceeds_the_chosen_speed(speed):
    """Around a standing robot on the line and a person coming head-on, the walk's speed stays at or below the chosen speed (not
    PASS_CAP_MULTIPLIER times it)."""
    agents = [series((0.0, 0.0), (0.0, 0.0)), series((0.3, 1.6), (0.0, -0.8))]
    positions, v, _, avoiding = walk_run(agents, ["robot", "human"], speed=speed, steps=80)
    velocities = np.diff(np.vstack([WALKER, positions]), axis=0) / SUB_DT
    assert avoiding > 0
    assert np.linalg.norm(velocities, axis=1).max() <= speed + 1e-9 and np.linalg.norm(v) <= speed + 1e-9


def test_walk_braking_for_a_wall_is_not_counted_as_avoiding():
    """Walking fast at a goal 0.15 m inside the wall limit with no agent near: can_stop_inside brakes per axis at VO_MAX_ACCEL_M_S2 / sqrt(2),
    harder than preferred_velocity's slowing, so the walk departs from the plain walk. No agent caused it, so no sub-step counts as
    avoiding."""
    start, goal = np.array([-1.0, -0.3]), np.array([1.70, -0.3])
    positions, _, _, avoiding = walk_run(FAR, ["robot", "human"], speed=1.5, goal=goal, start=start, steps=40)
    expected, _ = walk_substeps(start, np.array([1.5, 0.0]), goal, 1.5, 40)
    assert np.abs(positions - expected).max() > 1e-4 and avoiding == 0


# Review findings on the velocity obstacle pass


@pytest.mark.parametrize("start_y, robot_x, side, v0", [(-0.9, -0.3, "right", 1.2), (-1.1, -0.3, "right", 1.3), (-0.9, -0.3, "right", 1.3),
                                                        (-0.9, -0.15, "right", 1.3), (-0.9, 0.3, "left", 1.3), (-0.9, 0.15, "left", 1.3)])
def test_vo_walker_close_behind_a_standing_robot_off_its_line_gets_past_without_contact(start_y, robot_x, side, v0):
    """A walker close behind a standing robot that sits just off its line on the unchosen side (robot at (-0.3, 0), walker at (0, -0.9)
    moving (0, 1.2), side "right": the robot should end on the walker's right, so the walker would pass left of it). Since a candidate that
    does not close on the passed agent is never excluded by the side rule (approved by the user on 2026-11-30, open-loop evidence in
    bi3_skill_gen/full_study/contact_cause/FINDINGS.md, "Walk with avoidance plus the pass side fix"), the walker may sidestep away and pass
    with the robot on the unchosen side from these starts: collision-freedom comes before the side. Checks that it gets past (the closest
    approach is inside the run) without contact. test_vo_walker_further_behind_keeps_the_side covers the start from which the side is kept."""
    robot = series((robot_x, 0.0), (0.0, 0.0))
    positions, distances, contact, _ = vo_run([robot], ["robot"], side, start=(0.0, start_y), v0=(0.0, v0), speed=1.0, steps=50, site=SITE)
    k = closest_index(distances)
    print("VO standing robot off the line", start_y, robot_x, side, v0, "closest", distances.min(), "at", k, "contact", contact)
    assert 0 < k < len(distances) - 1
    assert distances.min() > contact


def test_vo_walker_further_behind_keeps_the_side():
    """The case of the test above that starts 1.1 m behind the robot (robot at (-0.3, 0), side "right", 1.3 m/s): from there the walker keeps
    the chosen side, with the robot on its right along d at the closest approach, and no contact."""
    robot = series((-0.3, 0.0), (0.0, 0.0))
    positions, distances, contact, _ = vo_run([robot], ["robot"], "right", start=(0.0, -1.1), v0=(0.0, 1.3), speed=1.0, steps=50, site=SITE)
    k = closest_index(distances)
    assert 0 < k < len(distances) - 1
    assert np.sign(cross(D, robot[k + 1] - positions[k])) == -1
    assert distances.min() > contact


@pytest.mark.parametrize("speed", [0.2, 0.4])
def test_vo_walker_with_the_agent_on_the_wrong_side_is_not_pushed_into_contact(speed):
    """A slow walker starting from rest, asked to keep a standing person on its left while the person stands 0.40 m away on its right and
    ahead (outside the contact distance 0.30 m, inside the inflated radius 0.60 m). Every candidate that does not close on the person has
    q = p, the person on the right. Under the closest-approach rule alone they were all excluded, and the walker crept into contact (its
    centre 0.07 m from the person's). A candidate that does not close is never excluded by the side rule, so the walker stays outside contact
    and gets past (here with the person on its right: passing it on the left is out of reach from this start)."""
    person = series((0.35, 0.2), (0.0, 0.0))
    positions, distances, contact, _ = vo_run([person, FAR[0]], ["human", "robot"], "left", speed=speed, goal=(0.0, 1.6), start=(0.0, 0.0),
                                              steps=60, v0=(0.0, 0.0))
    print("VO wrong side, slow", speed, "closest", distances.min(), "contact", contact, "end", positions[-1])
    assert distances.min() >= contact and positions[-1][1] > 0.6


@pytest.mark.parametrize("side", ["left", "right"])
def test_vo_walker_overtaken_from_behind_stays_outside_contact(side):
    """A slow walker (0, -1.5) at 0.6 m/s overtaken from 0.8 m behind by a person at 1.4 m/s almost on its line (x = 0.05), contact 0.30 m,
    inflated radius 0.60 m. Before the fix, inside the inflated radius the closing candidates ranked by their speed toward the person's
    centre, so the walker accelerated straight ahead and came to 0.256 m (left). Checks the walker stays outside the contact distance
    with either side word."""
    person = series((0.05, -2.3), (0.0, 1.4))
    _, distances, contact, _ = vo_run([person], ["human"], side, start=(0.0, -1.5), v0=(0.0, 0.6), speed=0.6, steps=40, site=SITE)
    print("VO overtaken from behind", side, "closest", distances.min(), "contact", contact)
    assert contact == pytest.approx(0.30)
    assert distances.min() > contact


@pytest.mark.parametrize("offset, side", [(0.3, "right"), (-0.3, "left")])
def test_vo_side_is_judged_along_the_goal_direction_when_overtaken(offset, side):
    """A walker at 0.6 m/s overtaken by a person at 1.4 m/s who comes from 0.8 m behind, 0.3 m to one side of the walker's line, and the side
    that keeps the person there. Before the fix, left / right were judged against the relative velocity, which points backward when the
    agent is faster, so the side was mirrored and the walker cut across the person's path (closest 0.017 m). Checks the person ends on
    the chosen side along d, and the walker keeps the inflated radius."""
    person = series((offset, -2.3), (0.0, 1.4))
    positions, distances, contact, _ = vo_run([person], ["human"], side, start=(0.0, -1.5), v0=(0.0, 0.6), speed=0.6, steps=40, site=SITE)
    k = int(np.flatnonzero(person[1:len(positions) + 1, 1] >= positions[:, 1] + 0.5)[0])  # the person is 0.5 m past the walker
    print("VO overtaken, side along d", offset, side, "closest", distances.min())
    assert np.sign(cross(D, person[k + 1] - positions[k])) == (1 if side == "left" else -1)
    assert distances.min() >= contact + VO_MARGIN_M["human"] - 0.02


def test_vo_side_of_a_candidate_is_judged_along_d():
    """One candidate: the walker at the origin moving (0, 0.3) toward a goal at (0, 2), a person ahead on its right at (1, 0.2) moving
    (-2, 1). The relative velocity (2, -0.7) points partly backward, so the closest approach puts the person on the walker's right along d
    (cross(d, -q) < 0) and on its left along the relative velocity, which the side test used before the fix. Checks the candidate is
    allowed for "right" and excluded for "left"."""
    person = (np.array([1.0, 0.2]), np.array([-2.0, 1.0]))
    candidate, d = np.array([[0.0, 0.3]]), np.array([0.0, 1.0])
    for side, sign, allowed in (("right", -1, True), ("left", 1, False)):
        _, _, _, ok, lr, closing = vo_assess(candidate, np.zeros(2), [person], [0.6], [0.3], 0, side, sign, candidate[0], np.array([0.0, 2.0]), d)
        assert closing[0] and lr[0] == -1 and ok[0] == allowed


@pytest.mark.parametrize("person_start", [(-0.6, -0.4), (-0.8, -0.6)])
def test_vo_side_fallback_checks_collisions_with_the_other_agent(person_start):
    """The side fallback: a walker at (0, -0.9) moving (0, 1.2) must pass left of a standing robot at (-0.3, 0) (side "right"), which no
    admissible velocity does yet, while a person crosses from its left at 1 m/s along +x. Before the fix the fallback took the candidate
    nearest its target with no collision check: from (-0.6, -0.4) the walker came to 0.248 m of the person (0.189 m with only that rule
    restored on the fixed code), from (-0.8, -0.6) to 0.024 m with only that rule restored. Checks the walker stays outside the person's
    contact distance (0.30 m)."""
    robot, person = series((-0.3, 0.0), (0.0, 0.0)), series(person_start, (1.0, 0.0))
    positions, _, _, _ = vo_run([robot, person], ["robot", "human"], "right", start=(0.0, -0.9), v0=(0.0, 1.2), speed=1.2, steps=30, site=SITE)
    to_person = np.linalg.norm(positions - person[1:31], axis=1)
    contact_person = pair_distances("human0", "human1", SITE)[0]
    print("VO side fallback, person closest", to_person.min(), "contact", contact_person)
    assert to_person.min() > contact_person


def test_vo_walker_starting_beyond_the_shrunk_room_follows_its_goal():
    """A walker starting at x = 1.9, beyond the shrunk room's limit 1.85, moving (0, 1) toward a goal straight ahead along the wall. Before the
    fix every candidate failed the wall test and the walker took the least-overshoot velocity, which turns it toward the room's centre
    whatever the goal. Checks the first velocity is the preferred one, and |x| never increases."""
    far = series((-1.8, -1.8), (0.0, 0.0))
    positions, _, _, _ = vo_run([far], ["robot"], "left", start=(1.9, -1.5), goal=(1.9, 1.6), v0=(0.0, 1.0), steps=20)
    np.testing.assert_allclose(positions[0], [1.9, -1.4], atol=1e-12)
    assert (np.diff(np.abs(np.r_[1.9, positions[:, 0]])) <= 1e-12).all() and positions[-1, 1] > 0.3


def test_vo_walker_heading_diagonally_into_a_corner_stays_inside():
    """A walker at the centre moving (1.06, 1.06) at 1.5 m/s toward a goal beyond the shrunk room's corner. Before the fix the braking test
    assumed the full acceleration bound on each axis at once, so near the corner no admissible velocity could stop before both walls and
    the walker overshot to 1.90 (limit 1.85). Checks the walker stays inside the shrunk room."""
    far = series((-1.8, -1.8), (0.0, 0.0))
    positions, _, _, _ = vo_run([far], ["robot"], "left", start=(0.0, 0.0), goal=(1.95, 1.95), v0=(1.06, 1.06), speed=1.5, steps=40)
    print("VO corner, max |xy|", np.abs(positions).max())
    assert np.abs(positions).max() <= HALF_SIDE - 0.15 + 1e-9


def test_vo_pass_stops_at_its_goal():
    """A pass at 1 m/s from (0, -1.5) to a goal at (0, 0.5) with the other agent far away. Before the fix the pass had no stopping condition
    at its goal and overshot by 0.2 m, then oscillated. Checks the walker never passes the goal and stops there."""
    far = series((-1.8, -1.8), (0.0, 0.0))
    positions, _, _, _ = vo_run([far], ["robot"], "left", goal=(0.0, 0.5), v0=(0.0, 1.0), steps=40)
    assert positions[:, 1].max() <= 0.5 + 1e-9
    np.testing.assert_allclose(positions[-1], [0.0, 0.5], atol=1e-3)
    assert np.linalg.norm(positions[-1] - positions[-2]) / SUB_DT < 1e-2


# Wall check


def test_a_side_toward_a_close_wall_is_not_offered():
    d, still = np.array([1.0, 0.0]), np.zeros(2)
    p2 = np.array([0.0, 1.7])  # 0.3 m from the wall at y = 2.0
    assert side_is_free("left", d, p2, still, 0.30, HALF_SIDE) and not side_is_free("right", d, p2, still, 0.30, HALF_SIDE)
    robot = np.array([1.5, 0.0])  # 0.5 m from the wall at x = 2.0. The walker heads +y, so keeping the robot on its left passes between it and the wall
    for contact, free in ((0.32, True), (0.48, False)):  # UM and LAAS robot contact distances: 0.5 >= 0.47, 0.5 < 0.63
        assert side_is_free("left", np.array([0.0, 1.0]), robot, still, contact, HALF_SIDE) == free
        assert side_is_free("right", np.array([0.0, 1.0]), robot, still, contact, HALF_SIDE)
    moving = np.array([0.0, 1.0])  # in front of an agent heading for the wall
    assert not side_is_free("in front", d, p2, moving, 0.30, HALF_SIDE) and side_is_free("behind", d, p2, moving, 0.30, HALF_SIDE)


# The planner on the fake trip

def skill_setup(units: str = "m"):
    harness = PRESETS["harness_v2"].harness("human", {"output": "skills", "units": units})
    exp, trip = harness.experiment(), person_trip()
    track, start = np.asarray(trip["tracks"][trip["agent"]], float)[:, :2], trip["start_index"]
    planner = exp.planner(exp, trip, harness.framing, "think")
    return planner, trip, track, start


def scene_at(trip, track, i):
    return Scene(trip, SITE, i, track[: i + 1], track_motion(track[: i + 1]))


def decide(planner, scene, reply: dict):
    planner.closing_text(scene)
    value = planner.parse(json.dumps(reply), 1)
    assert value is not None, reply
    return planner.positions(value, scene)


def test_walk_wait_and_continue():
    planner, trip, track, start = skill_setup()
    for other, xy in (("robot", [-1.9, -1.9]), ("human1", [1.9, -1.9])):  # both others far away and still, so the walk is the plain walk
        trip["input_tracks_10hz"]["tracks"][other][:, :2] = xy
    scene = scene_at(trip, track, start)
    planner.closing_text(scene)
    assert planner.parse('{"skill": "continue"}', 1) is None  # nothing under way yet
    xy, goal = scene.track[-1], scene.goal_xy
    v0 = scene.speed * np.array([np.cos(scene.heading), np.sin(scene.heading)])  # the first decision starts from the state's motion
    expected, v1 = walk_substeps(xy, v0, goal, 1.2, 4)
    walked, raw = decide(planner, scene, {"skill": "walk", "speed": 1.2})
    np.testing.assert_allclose(walked[0], expected[-1], atol=1e-12)
    np.testing.assert_allclose(np.asarray(planner.record["substeps_m"]), expected, atol=1e-12)
    assert raw.tolist() == [1.2]
    track = np.vstack([track[: start + 1], walked])
    later = Scene(trip, SITE, start + 1, track, planner.motion(None, scene, track))
    assert later.speed == pytest.approx(np.linalg.norm(v1))
    kept, _ = decide(planner, later, {"skill": "continue"})
    np.testing.assert_allclose(kept[0], walk_substeps(walked[0], v1, goal, 1.2, 4)[0][-1], atol=1e-12)
    assert planner.record["continued"] and not planner.record["switched"] and planner.record["speed_m_s"] == 1.2
    v2 = planner.velocity.copy()
    waited, raw = decide(planner, later, {"skill": "wait"})
    np.testing.assert_allclose(waited[0], wait_substeps(later.track[-1], v2, 4)[0][-1], atol=1e-12)
    assert raw.tolist() == [0.0] and planner.record["switched"]
    assert planner.motion(None, later, track)[1] == pytest.approx(max(0.0, np.linalg.norm(v2) - 4 * VO_MAX_ACCEL_M_S2 * SUB_DT))


def test_a_walk_decision_records_its_avoiding_substeps():
    """walk_avoiding_substeps counts the sub-steps of a walk decision whose velocity differs from the plain walk's because the plain walk was on
    a collision course: 0 with both others far away, above 0 with the robot standing on the walker's line to its goal. None for a pass or a
    wait."""
    planner, trip, track, start = skill_setup()
    for other, xy in (("robot", [-1.9, -1.9]), ("human1", [1.9, -1.9])):  # both others far away and still
        trip["input_tracks_10hz"]["tracks"][other][:, :2] = xy
    scene = scene_at(trip, track, start)
    walked, _ = decide(planner, scene, {"skill": "walk", "speed": 1.0})
    assert planner.record["walk_avoiding_substeps"] == 0
    v0 = scene.speed * np.array([np.cos(scene.heading), np.sin(scene.heading)])
    np.testing.assert_allclose(np.asarray(planner.record["substeps_m"]), walk_substeps(scene.track[-1], v0, scene.goal_xy, 1.0, 4)[0], atol=1e-12)
    decide(planner, scene, {"skill": "wait"})
    assert planner.record["walk_avoiding_substeps"] is None

    planner, trip, track, start = skill_setup()
    scene = scene_at(trip, track, start)
    xy, goal = scene.track[-1], scene.goal_xy
    trip["input_tracks_10hz"]["tracks"]["robot"][:, :2] = xy + 0.9 * (goal - xy) / np.linalg.norm(goal - xy)  # 0.9 m ahead on the line
    trip["input_tracks_10hz"]["tracks"]["human1"][:, :2] = [1.9, -1.9]
    decide(planner, scene, {"skill": "walk", "speed": 1.0})
    assert planner.record["walk_avoiding_substeps"] > 0
    assert planner.plan_record({"skill": "walk", "speed": 1.0})["walk_avoiding_substeps"] == planner.record["walk_avoiding_substeps"]
    decide(planner, scene, {"skill": "pass", "agent": "robot", "side": planner.offered["agents"]["robot"][0], "speed": 1.0})
    assert planner.record["walk_avoiding_substeps"] is None


def walk_trip(robot_xy, person) -> dict:
    """A fake trip for walks through the planner: the walker (human0) at (0.1, -1.4) at index 1, having come from (0.1, -1.8) (1 m/s toward
    its goal, station 3 at (0.1, 1.65)). The 10 Hz series of the robot stands at robot_xy, and the person's is person(t) for t in s from the
    trip's start, with no wiggle, so what the obstacle reads is what the agents do."""
    n = 40
    labels = lambda goal, after: {"state": ["transit"] * n, "goal": [goal] * n, "next_goal": [after] * n}
    walker = np.c_[np.full(n, 0.1), np.r_[-1.8, np.full(n - 1, -1.4)], np.zeros(n)]
    still = lambda xy: np.tile([*xy, 0.0], (n, 1)).tolist()
    trip = with_input_series({**person_trip(), "start_index": 1, "time": (np.arange(n) * 0.4).tolist(),
                              "tracks": {"robot": still(robot_xy), "human0": walker.tolist(), "human1": still([1.9, -1.9])},
                              "labels": {"robot": labels("2", "5"), "human0": labels("3", "2"), "human1": labels("5", "3")}})
    series_10hz = trip["input_tracks_10hz"]
    series_10hz["tracks"]["robot"][:, :2] = robot_xy
    series_10hz["tracks"]["human1"][:, :2] = np.array([person(t) for t in series_10hz["time"]])
    return trip


def walk_decisions(trip, speed: float, decisions: int = 25):
    """Walk decisions at speed through SkillPlanner.positions on walk_trip, until the walker is within 0.01 m of its goal: the (4 decisions, 2) sub-steps, their speeds, the robot's and the
    person's 10 Hz positions at the same samples, and walk_avoiding_substeps per decision."""
    harness = PRESETS["harness_v2"].harness("human", {"output": "skills", "units": "m"})
    exp = harness.experiment()
    planner = exp.planner(exp, trip, harness.framing, "think")
    track = np.asarray(trip["tracks"]["human0"], float)[:2, :2]
    motion, substeps, avoiding = track_motion(track), [], []
    for i in range(1, 1 + decisions):
        if np.linalg.norm(track[-1] - trip["goal_xy"]) < 0.01:  # arrived (an episode ends at its arrival radius)
            break
        scene = Scene(trip, SITE, i, track, motion)
        positions, _ = decide(planner, scene, {"skill": "walk", "speed": speed})
        substeps += planner.record["substeps_m"]
        avoiding.append(planner.record["walk_avoiding_substeps"])
        track = np.vstack([track, positions])
        motion = planner.motion(None, scene, track)
    substeps = np.array(substeps)
    samples = slice(SCORED_STEP + 1, SCORED_STEP + 1 + len(substeps))  # the series samples of the sub-steps (index 1 is sample SCORED_STEP)
    others = [np.asarray(trip["input_tracks_10hz"]["tracks"][a], float)[samples, :2] for a in ("robot", "human1")]
    speeds = np.linalg.norm(np.diff(np.vstack([track[1], substeps]), axis=0) / SUB_DT, axis=1)
    return substeps, speeds, others, avoiding


@pytest.mark.parametrize("on_line", ["robot", "person"])
def test_planner_walk_keeps_the_walk_margin_from_an_agent_on_its_line(on_line):
    """Through the planner, with the robot (the first other agent) or the person (the second) standing 1.5 m ahead on the walker's line and the
    other one far away: the closest approach is at least the contact distance plus WALK_MARGIN_M (tolerance as in
    test_walk_gets_past_an_agent_standing_on_its_line_outside_the_margin) and below contact plus 0.2 m, so it is the walk's margin and not
    VO_MARGIN_M (0.3 m), and the walker reaches its goal."""
    ahead, far = (0.1, 0.1), (-1.9, -1.9)
    trip = walk_trip(ahead if on_line == "robot" else far, lambda t: ahead if on_line == "person" else (1.9, -1.9))
    substeps, _, (robot, person), avoiding = walk_decisions(trip, 1.0)
    agent = "robot" if on_line == "robot" else "human1"
    gap = np.linalg.norm(substeps - (robot if on_line == "robot" else person), axis=1).min() - pair_distances("human0", agent, SITE)[0]
    print("planner walk past", on_line, "gap", gap)
    assert WALK_MARGIN_M - 1e-9 <= gap < 0.2
    assert np.linalg.norm(substeps[-1] - SITE["stations"]["3"]["human_xy"]) < 0.05 and sum(avoiding) > 0


def test_planner_walk_does_not_speed_up_past_a_crossing_person():
    """Through the planner, a person crossing from the right at 1 m/s, timed so that the walker (at 1 m/s) would get to the crossing just
    ahead of it: a faster velocity would be the closest clear one, and the walk's cap at the chosen speed forbids it. The walker stays at or
    below 1 m/s, avoids, and keeps outside the contact distance plus WALK_MARGIN_M minus 0.01 m (the person moves, so its 10 Hz velocity is
    read from the series and the sub-step check is approximate)."""
    trip = walk_trip((-1.9, -1.9), lambda t: (1.2 - (t - 0.4), -0.4))
    substeps, speeds, (_, person), avoiding = walk_decisions(trip, 1.0)
    gap = np.linalg.norm(substeps - person, axis=1).min() - pair_distances("human0", "human1", SITE)[0]
    print("planner walk crossing: largest speed", speeds.max(), "gap", gap)
    assert speeds.max() <= 1.0 + 1e-9 and sum(avoiding) > 0 and gap >= WALK_MARGIN_M - 0.01


def test_a_pass_starts_from_the_velocity_the_last_skill_left():
    planner, trip, track, start = skill_setup()
    for other in ("robot", "human1"):  # both others far away and still
        trip["input_tracks_10hz"]["tracks"][other][:, :2] = [-1.9, -1.9] if other == "robot" else [1.9, -1.9]
    scene = scene_at(trip, track, start)
    walked, _ = decide(planner, scene, {"skill": "walk", "speed": 1.0})
    track = np.vstack([track[: start + 1], walked])
    later = Scene(trip, SITE, start + 1, track, planner.motion(None, scene, track))
    side = planner.offered["agents"]["robot"][0]
    passed, _ = decide(planner, later, {"skill": "pass", "agent": "robot", "side": side, "speed": 1.0})
    assert np.linalg.norm(passed[0] - walked[0]) == pytest.approx(0.40, abs=0.01)  # from rest it would be about 0.16 m


def test_delta_is_the_pairs_contact_distance():
    """The fake trip is at UM: robot body radius 0.165 m (half the shorter footprint side), person 0.15 m. The walker is a person, so delta is
    0.30 m for the other person and 0.315 m for the UM robot, and it is the contact distance the scoring uses (agents.pair_distances). With the
    LAAS robot (footprint 0.668 m, body radius 0.334 m) it is 0.484 m."""
    planner, trip, track, start = skill_setup()
    scene = scene_at(trip, track, start)
    decide(planner, scene, {"skill": "pass", "agent": "person", "side": "behind", "speed": 1.0})
    assert planner.record["delta_m"] == pytest.approx(pair_distances(trip["agent"], "human0", SITE)[0]) == pytest.approx(0.30)
    decide(planner, scene, {"skill": "pass", "agent": "robot", "side": "behind", "speed": 1.0})
    assert planner.record["delta_m"] == pytest.approx(pair_distances(trip["agent"], "robot", SITE)[0]) == pytest.approx(0.315)
    assert planner.manifest_fields()["decisions"] == 2 and len(planner.passes) == 2 and planner.passes[-1]["closest_m"] > 0
    assert pair_distances(trip["agent"], "robot", LAAS_SITE)[0] == pytest.approx(0.484)


@pytest.mark.parametrize("reply", ["no json", '["walk"]', '{"skill": "run", "speed": 1}', '{"skill": "walk"}', '{"skill": "walk", "speed": 0}',
                                   '{"skill": "walk", "speed": "fast"}', '{"skill": "walk", "speed": true}',
                                   '{"skill": "pass", "agent": "robot", "side": "left", "speed": 1}',
                                   '{"skill": "pass", "agent": "dog", "side": "behind", "speed": 1}',
                                   '{"skill": "pass", "agent": "robot", "speed": 1}',
                                   '{"skill": "pass", "agent": "robot", "side": "behind", "speed": NaN}',
                                   '{"skill": "pass", "agent": ["robot"], "side": "behind", "speed": 1}',
                                   '{"skill": "pass", "agent": "robot", "side": ["behind"], "speed": 1}',
                                   '{"skill": "pass", "agent": {"a": 1}, "side": {"b": 2}, "speed": 1}',
                                   '{"skill": "walk", "speed": 1' + '0' * 400 + '}'])  # an int beyond the float range
def test_invalid_replies(reply):
    planner, trip, track, start = skill_setup()
    planner.closing_text(scene_at(trip, track, start))  # the fake trip offers in front / behind for both others
    assert planner.parse(reply, 1) is None


def test_valid_replies_in_pixels():
    planner, trip, track, start = skill_setup("px")
    scene = scene_at(trip, track, start)
    planner.closing_text(scene)
    value = planner.parse('Sure: {"skill": "pass", "agent": "robot", "side": "behind", "speed": 112, "clearance": 67}', 1)
    assert value == {"skill": "pass", "agent": "robot", "side": "behind", "speed": 112}
    planner.positions(value, scene)
    assert planner.record["speed_m_s"] == pytest.approx(1.0)
    assert planner.parse('{"skill": "wait", "speed": 1}', 1) == {"skill": "wait"}
    assert planner.parse('{"skill": "walk", "speed": 18446744073709551616}', 1)["speed"] == 2 ** 64  # a huge whole number is a speed, cut later


def test_options_leave_out_blocked_sides_and_offer_continue_after_a_choice():
    planner, trip, track, start = skill_setup()
    trip["input_tracks_10hz"]["tracks"]["human1"][:, :2] = [1.8, -0.5]  # standing by the right wall, the walker heads +y: no room on its right
    scene = scene_at(trip, track, start)
    text = planner.closing_text(scene)
    assert planner.offered == {"continue": False, "agents": {"robot": ["in front", "behind"], "person": ["right"]}}
    assert '"continue"' not in text and '"right" to keep P2 on your right' in text and "on your left" not in text
    decide(planner, scene, {"skill": "pass", "agent": "person", "side": "right", "speed": 1.0})
    assert planner.closing_text(scene).splitlines()[1] == '- "continue": keep passing P2 with "side": "right", at 1.00 m/s'


def test_the_option_list_closes_both_turns_after_the_true_future():
    harness = PRESETS["harness_v2"].harness("human", {"output": "skills", "prediction": "true_future"})
    exp, trip = harness.experiment(), person_trip()
    track, start = np.asarray(trip["tracks"][trip["agent"]], float)[:, :2], trip["start_index"]
    planner = exp.planner(exp, trip, harness.framing, "think")
    builder = PromptBuilder(harness.framing, planner, exp.images, 1, exp.predict)
    for text in (builder.first(scene_at(trip, track, start)).text, builder.followup(scene_at(trip, track, start + 1), 0.4).text):
        assert text.index("will actually be") < text.index("Your options now:")
        assert text.splitlines()[-1].startswith('- "pass"')


@pytest.mark.parametrize("overrides", [{"episode": "rolling"}, {"execute_s": 0.8}, {"prediction": "true_future", "check": 2}])
def test_skills_run_only_in_the_conversation_every_step(overrides):
    with pytest.raises(ValueError):
        PRESETS["harness_v2"].harness("human", {"output": "skills", **overrides})


def test_gif_labels_each_frame_with_the_skill_that_moved_the_walker_there(tmp_path):
    trip = {**person_trip(), "end_index": 11}  # the real path of the time view needs the trip's end
    start, t = trip["start_index"], np.asarray(trip["time"], float)
    save_trajectory(tmp_path, t[start: start + 3], {a: np.asarray(trip["tracks"][a], float)[start: start + 3, :2] for a in trip["tracks"]})
    (tmp_path / "manifest.json").write_text(json.dumps({"trip": trip["id"], "agent": trip["agent"]}))
    plans = [{"time_s": float(t[start]), "positions_m": [], "skill": "walk"},
             {"time_s": float(t[start + 1]), "positions_m": [], "skill": "pass", "agent": "person", "side": "behind"}]
    (tmp_path / "plans.jsonl").write_text("".join(json.dumps(p) + "\n" for p in plans))
    assert load_episode(tmp_path, {trip["id"]: trip}, {trip["site"]: SITE})["skills"] == [None, "walk", "pass P2 behind"]
    (tmp_path / "plans.jsonl").write_text("".join(json.dumps({"time_s": p["time_s"], "positions_m": [], "reply": [[0, 0.1]]}) + "\n" for p in plans))
    assert load_episode(tmp_path, {trip["id"]: trip}, {trip["site"]: SITE})["skills"] is None


def test_a_pass_started_inside_the_contact_distance_stays_finite():
    """The LAAS robot (delta 0.484 m, the contact distance with a person) standing 0.25 m ahead of a walker that walked into it, and the degenerate |D| = 0 case: the walker
    moving straight away from it at 1 / lambda = 0.5 m/s, inside the contact distance."""
    robot = series((0.0, 0.25), (0.0, 0.0), 10)
    positions, v, _, distances, nonfinite = pass_substeps(np.zeros(2), np.array([0.0, 1.0]), np.array([0.0, 1.6]), 1.0, robot, 0, "left", 0, 0.484,
                                                          HALF_SIDE, 6)
    assert np.isfinite(positions).all() and np.isfinite(v).all() and nonfinite == 0 and distances[-1] > 0.25
    positions, v, _, _, nonfinite = pass_substeps(np.zeros(2), np.array([0.0, -0.5]), np.array([0.0, -1.6]), 0.5, series((0.0, 0.1), (0.0, 0.0), 10),
                                                  0, "left", 0, 0.484, HALF_SIDE, 1)
    assert np.isfinite(positions).all() and np.isfinite(v).all() and nonfinite == 1
