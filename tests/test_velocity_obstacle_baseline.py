"""The velocity_obstacle baseline (outputs.baselines.VelocityObstacleWalkPlanner run by harness.episodes.ClosedLoopBaselineEpisode): parity
with the skills arm's walk, causality, a free course, an agent standing on the line, and the robot refusal."""

import copy
import json

import numpy as np
import pytest

from preprocessing.bi3_derived import SCORED_STEP
from tests.fake_trips import SITE, robot_trip
from tests.test_skills import walk_trip
from traj_gen.agents import ARRIVAL_RADIUS_M, STRAIGHT_LINE_SPEED_M_S, pair_distances
from traj_gen.harness.episodes import ClosedLoopBaselineEpisode
from traj_gen.harness.experiments import BASELINES
from traj_gen.harness.presets import PRESETS
from traj_gen.observation.scene import DT

EXP = BASELINES["velocity_obstacle"]
SPEED = STRAIGHT_LINE_SPEED_M_S["human"]


def crossing_person(t):
    """A person crossing the walker's line from its right, 0.8 m/s."""
    return 1.6 - 0.8 * t, 0.2


def run_episode(trip, tmp_path, planner=None) -> ClosedLoopBaselineEpisode:
    """The baseline's episode on the trip, run without saving (the fake trips have no controller for the manifest). planner replaces the
    baseline's planner, for the parity test."""
    ep = ClosedLoopBaselineEpisode(tmp_path, EXP, trip, SITE, None, None, 0)
    if planner is not None:
        ep.planner = planner
    ep.run()
    return ep


class SkillWalk:
    """A SkillPlanner made to choose walk at SPEED every step (new_walk) or walk once and then continue, driven by the baseline's episode loop."""

    units = None  # the episode records the planner's units: None, as for the baseline

    def __init__(self, trip, units: str, new_walk: bool):
        harness = PRESETS["harness_v2"].harness("human", {"output": "skills", "units": units})
        exp = harness.experiment()
        self.skills, self.new_walk = exp.planner(exp, trip, harness.framing, "think"), new_walk

    def positions(self, value, scene):
        self.skills.closing_text(scene)
        first = self.skills.current is None
        reply = {"skill": "walk", "speed": self.skills.units.length(SPEED)} if first or self.new_walk else {"skill": "continue"}
        return self.skills.positions(self.skills.parse(json.dumps(reply), 1), scene)[0], None

    def motion(self, value, scene, track):
        return self.skills.motion(value, scene, track)

    def plan_record(self, value):
        return self.skills.plan_record(value)


@pytest.mark.parametrize("units", ["m", "px"])
@pytest.mark.parametrize("new_walk", [True, False])
def test_baseline_equals_the_skills_walk_at_the_straight_line_speed(tmp_path, units, new_walk):
    """A robot standing near the line and a crossing person, so the walk steers. The baseline matches both a new walk every step and walk
    then continue: the walk keeps no state across decisions but the velocity, so the two replies give the same motion."""
    trip = walk_trip((0.25, 0.3), crossing_person)
    base = run_episode(trip, tmp_path)
    skill = run_episode(trip, tmp_path, SkillWalk(trip, units, new_walk))
    assert len(base.track) == len(skill.track) and sum(p["walk_avoiding_substeps"] for p in base.plans) > 0
    np.testing.assert_allclose(base.track, skill.track, rtol=0, atol=1e-12)
    for a, b in zip(base.plans, skill.plans):
        np.testing.assert_allclose(a["substeps_m"], b["substeps_m"], rtol=0, atol=1e-12)
        assert a["walk_avoiding_substeps"] == b["walk_avoiding_substeps"]


def test_a_decision_does_not_read_the_other_agents_after_its_step(tmp_path):
    """The decision for the step from sample j to j + SCORED_STEP reads the series up to sample j + SCORED_STEP (sub-step positions at j .. j + 3,
    central differences up to j + 4), as the skills walk does. Moving the robot onto the walker's line from the sample after that leaves the
    decisions up to that step unchanged and changes a later one."""
    trip = walk_trip((1.9, 1.9), lambda t: (-1.9, -1.9))
    k = 2  # the step whose decision must not change: the scene at index start + k
    changed = copy.deepcopy(trip)
    after = SCORED_STEP * (trip["start_index"] + k) + SCORED_STEP + 1
    changed["input_tracks_10hz"]["tracks"]["robot"][after:, :2] = (0.1, 0.8)
    changed["tracks"]["robot"] = np.asarray(changed["tracks"]["robot"], float)
    changed["tracks"]["robot"][trip["start_index"] + k + 2:, :2] = (0.1, 0.8)
    a, b = run_episode(trip, tmp_path).plans, run_episode(changed, tmp_path).plans
    for p, q in zip(a[: k + 1], b[: k + 1]):
        assert p["substeps_m"] == q["substeps_m"]
    assert any(p["substeps_m"] != q["substeps_m"] for p, q in zip(a[k + 1:], b[k + 1:]))


def test_a_free_course_reaches_the_goal_at_the_straight_line_speed(tmp_path):
    trip = walk_trip((1.9, 1.9), lambda t: (-1.9, -1.9))
    ep = run_episode(trip, tmp_path)
    path = ep.track[trip["start_index"]:]
    speeds = np.linalg.norm(np.diff(path, axis=0), axis=1) / DT
    assert np.linalg.norm(path[-1] - trip["goal_xy"]) <= ARRIVAL_RADIUS_M["human"]
    assert np.median(speeds) == pytest.approx(SPEED, abs=1e-6) and speeds.max() <= SPEED + 1e-9
    assert all(p["walk_avoiding_substeps"] == 0 for p in ep.plans)


def test_an_agent_standing_on_the_line_is_passed_without_contact(tmp_path):
    trip = walk_trip((0.1, 0.1), lambda t: (-1.9, -1.9))
    ep = run_episode(trip, tmp_path)
    substeps = np.array([s for p in ep.plans for s in p["substeps_m"]])
    robot = np.asarray(trip["input_tracks_10hz"]["tracks"]["robot"], float)[0, :2]
    assert np.linalg.norm(substeps - robot, axis=1).min() > pair_distances("human0", "robot", SITE)[0]
    assert np.linalg.norm(ep.track[-1] - trip["goal_xy"]) <= ARRIVAL_RADIUS_M["human"] and sum(p["walk_avoiding_substeps"] for p in ep.plans) > 0


def test_the_baseline_refuses_a_planned_robot(tmp_path):
    with pytest.raises(ValueError, match="for a planned person"):
        ClosedLoopBaselineEpisode(tmp_path, EXP, robot_trip(), SITE, None, None, 0)
