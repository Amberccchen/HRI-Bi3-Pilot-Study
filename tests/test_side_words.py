"""The side_words harness setting of the skills output (traj_gen/outputs/skills.py, traj_gen/harness/presets.py): with left_right every agent
gets the sides "left" / "right", a crossing agent's sides state the crossing order they give, that order is what the executor does, the
passed agent's texts are held during a pass, the record fields, and the setting's id and harness.json."""

import json

import numpy as np
import pytest

from preprocessing.bi3_derived import SCORED_STEP
from tests.fake_trips import SITE, person_trip, with_input_series
from traj_gen.agents import pair_distances
from traj_gen.harness.presets import HARNESS_FILE, PRESETS, parse_overrides, run_experiments, stored_harness, write_harness_file
from traj_gen.observation.scene import Scene, track_motion
from traj_gen.outputs.skills import CROSSING_MIN_SPEED_M_S

N = 40  # trip samples (0.4 s apart) of the fake trips
GOAL = np.array(SITE["stations"]["3"]["human_xy"])  # the walker's goal, (0.1, 1.65): it heads +y, so +x is on its right


def moving_trip(robot, person) -> dict:
    """A fake trip with the walker (human0) at (0.1, -1.4) at index 1, having come from (0.1, -1.8) (1 m/s toward its goal at station 3),
    and the 10 Hz series of the robot and the other person given by robot(t) and person(t) for t in s from the trip's start, with no wiggle,
    so what the scene and the executor read is what the agents do."""
    labels = lambda goal, after: {"state": ["transit"] * N, "goal": [goal] * N, "next_goal": [after] * N}
    walker = np.c_[np.full(N, 0.1), np.r_[-1.8, np.full(N - 1, -1.4)], np.zeros(N)]
    still = np.zeros((N, 3)).tolist()
    trip = with_input_series({**person_trip(), "start_index": 1, "time": (np.arange(N) * 0.4).tolist(),
                              "tracks": {"robot": still, "human0": walker.tolist(), "human1": still},
                              "labels": {"robot": labels("2", "5"), "human0": labels("3", "2"), "human1": labels("5", "3")}})
    series = trip["input_tracks_10hz"]
    for agent, path in (("robot", robot), ("human1", person)):
        series["tracks"][agent][:, :2] = np.array([path(t) for t in series["time"]])
    return trip


def left_right_planner(trip: dict):
    harness = PRESETS["harness_v2"].harness("human", {"output": "skills", "units": "m", "side_words": "left_right"})
    exp = harness.experiment()
    return exp.planner(exp, trip, harness.framing, "think")


def run_turns(trip: dict, replies: list[dict]):
    """The replies through a left_right SkillPlanner from index 1 of trip, one per turn: per turn the option text, the record, and the walker's
    10 Hz sub-step positions (the (4 * turns, 2) array of all of them is returned last)."""
    planner = left_right_planner(trip)
    track = np.asarray(trip["tracks"]["human0"], float)[:2, :2]
    motion, turns, substeps = track_motion(track), [], []
    for i, reply in enumerate(replies, start=1):
        scene = Scene(trip, SITE, i, track, motion)
        text = planner.closing_text(scene)
        value = planner.parse(json.dumps(reply), 1)
        assert value is not None, (i, reply, text)
        positions, _ = planner.positions(value, scene)
        turns.append((text, planner.record))
        substeps += planner.record["substeps_m"]
        track = np.vstack([track, positions])
        motion = planner.motion(None, scene, track)
    return turns, np.array(substeps)


def option_line(text: str, name: str) -> str:
    return next(line for line in text.splitlines() if line.startswith('- "pass"') and f"({name})" in line)


FAR = lambda t: (-1.0, -1.8)  # the other person stands behind the walker, with room on both sides


def crossing_robot(vx: float):
    """A robot crossing the walker's line y = 0.2 at vx m/s (+x: left to right as the walker sees it), at x = 0.1 at t = 1.8 s, when the
    walker at 1 m/s would be 0.2 m short of it."""
    return lambda t: (float(np.clip(0.1 + vx * (t - 1.8), -1.8, 1.8)), 0.2)


# The option list


@pytest.mark.parametrize("vx, left, right", [(0.5, "in front of", "behind"), (-0.5, "behind", "in front of")])
def test_a_crossing_agent_gets_left_and_right_with_the_crossing_order(vx, left, right):
    """A robot crossing left to right (vx > 0, cross(d, v) < 0): keeping it on the left means crossing in front of it. Right to left: the
    reverse. The person standing in a corner gets the plain left / right texts. "in front" / "behind" are rejected."""
    planner = left_right_planner(moving_trip(crossing_robot(vx), FAR))
    track = np.asarray(planner.trip["tracks"]["human0"], float)[:2, :2]
    scene = Scene(planner.trip, SITE, 1, track, track_motion(track))
    text = planner.closing_text(scene)
    assert option_line(text, "the robot") == (f'- "pass" with "agent": "robot" (the robot): "left" to keep the robot on your left and cross {left} '
                                              f'the robot, or "right" to keep the robot on your right and cross {right} the robot')
    assert option_line(text, "P2") == '- "pass" with "agent": "person" (P2): "left" to keep P2 on your left, or "right" to keep P2 on your right'
    assert planner.offered["agents"] == {"robot": ["left", "right"], "person": ["left", "right"]}
    for side in ("behind", "in front"):
        assert planner.parse(json.dumps({"skill": "pass", "agent": "robot", "side": side, "speed": 1.0}), 1) is None


@pytest.mark.parametrize("vx", [0.5, -0.5])
@pytest.mark.parametrize("side", ["left", "right"])
def test_the_crossing_order_the_text_states_is_what_the_executor_does(vx, side):
    """Through the planner, a pass of the crossing robot on each side, then continue: at the 10 Hz sub-step of closest approach the walker is
    in front of the robot (q . v_robot > 0, q the walker minus the robot) when the text said "cross in front of", behind it when it said
    "cross behind", and outside the contact distance."""
    trip = moving_trip(crossing_robot(vx), FAR)
    turns, substeps = run_turns(trip, [{"skill": "pass", "agent": "robot", "side": side, "speed": 1.0}] + [{"skill": "continue"}] * 9)
    stated = turns[0][1]["side_orders"]["robot"][side]
    assert f'"{side}" to keep the robot on your {side} and cross {"in front of" if stated == "in front" else "behind"} the robot' in turns[0][0]
    robot = np.asarray(trip["input_tracks_10hz"]["tracks"]["robot"], float)[SCORED_STEP + 1: SCORED_STEP + 1 + len(substeps), :2]
    distances = np.linalg.norm(substeps - robot, axis=1)
    k = int(np.argmin(distances))
    q, v_robot = substeps[k] - robot[k], np.array([vx, 0.0])
    print("side words geometry", vx, side, "stated", stated, "q.v", q @ v_robot, "closest", distances[k], "at", k)
    assert 0 < k < len(distances) - 1
    assert distances[k] > pair_distances("human0", "robot", SITE)[0]
    assert np.sign(q @ v_robot) == (1 if stated == "in front" else -1)


# Held texts during a pass


def stops_at(start, vx: float, t_stop: float):
    """Moving along x at vx m/s from start until t_stop, then standing."""
    return lambda t: (start[0] + vx * min(t, t_stop), start[1])


def starts_at(start, vx: float, t_start: float):
    """Standing at start until t_start, then moving along x at vx m/s."""
    return lambda t: (start[0] + vx * max(0.0, t - t_start), start[1])


def test_the_passed_agents_texts_are_held_until_the_pass_ends():
    """The robot crosses left to right until t = 1.0 s and then stands (below CROSSING_MIN_SPEED_M_S from the turn at 1.2 s), and the other
    person stands until t = 1.0 s and then crosses right to left. Passing the robot from the turn at 0.4 s, its texts stay as at the pass
    start through continue and a re-stated pass on the other side, and are fresh (plain) once a walk has ended the pass. The person's texts
    follow its motion throughout. A pass with the person then holds the person's texts instead."""
    trip = moving_trip(stops_at((-1.2, 0.3), 0.5, 1.0), starts_at((1.3, 1.2), -0.5, 1.0))
    replies = [{"skill": "pass", "agent": "robot", "side": "left", "speed": 1.0}, {"skill": "continue"}, {"skill": "continue"},
               {"skill": "pass", "agent": "robot", "side": "right", "speed": 1.0}, {"skill": "walk", "speed": 1.0},
               {"skill": "pass", "agent": "person", "side": "left", "speed": 1.0}, {"skill": "continue"}]
    turns, _ = run_turns(trip, replies)
    robot_series = np.asarray(trip["input_tracks_10hz"]["tracks"]["robot"], float)[:, :2]
    robot_speed = lambda i: np.linalg.norm(robot_series[SCORED_STEP * i + 1] - robot_series[SCORED_STEP * i - 1]) / 0.2  # as the scene reads it
    assert robot_speed(1) > CROSSING_MIN_SPEED_M_S and robot_speed(3) < CROSSING_MIN_SPEED_M_S  # the robot stops counting as crossing
    held_robot = {"left": "in front", "right": "behind"}
    plain = {"left": None, "right": None}
    person_crossing = {"left": "behind", "right": "in front"}
    expected = [  # per turn: held, the robot's side orders, the person's, the sides pairs would offer the robot and the person
        (None, held_robot, plain, ["in front", "behind"], ["left", "right"]),
        ("robot", held_robot, plain, ["in front", "behind"], ["left", "right"]),
        ("robot", held_robot, person_crossing, ["left", "right"], ["in front", "behind"]),
        ("robot", held_robot, person_crossing, ["left", "right"], ["in front", "behind"]),
        ("robot", held_robot, person_crossing, ["left", "right"], ["in front", "behind"]),  # the options of the walk turn were shown during the pass
        (None, plain, person_crossing, ["left", "right"], ["in front", "behind"]),
        ("person", plain, person_crossing, ["left", "right"], ["in front", "behind"]),
    ]
    for i, ((text, record), (held, robot, person, old_robot, old_person)) in enumerate(zip(turns, expected), start=1):
        assert record["held"] == held, i
        assert record["side_orders"] == {"robot": robot, "person": person}, i
        assert record["old_sides"] == {"robot": old_robot, "person": old_person}, i
    assert option_line(turns[2][0], "the robot").endswith('"right" to keep the robot on your right and cross behind the robot')
    assert option_line(turns[5][0], "the robot").endswith('"right" to keep the robot on your right')
    assert turns[3][0].splitlines()[1] == '- "continue": keep passing the robot with "side": "left", at 1.00 m/s'


def test_a_wall_blocked_side_is_dropped_while_the_texts_are_held():
    """The robot crosses toward the right wall and stops 0.3 m from it: once it stands there the side between it and the wall ("left": the
    walker would keep it on its left) is no longer offered, while "right" keeps the held text."""
    trip = moving_trip(stops_at((0.9, 0.3), 0.5, 1.6), FAR)  # stands at x = 1.7 from t = 1.6 s
    turns, _ = run_turns(trip, [{"skill": "pass", "agent": "robot", "side": "right", "speed": 1.0}] + [{"skill": "continue"}] * 4)
    assert turns[0][1]["options"]["agents"]["robot"] == ["left", "right"]
    text, record = turns[4]
    assert record["held"] == "robot" and record["options"]["agents"]["robot"] == ["right"]
    assert record["side_orders"]["robot"] == {"right": "behind"}
    assert option_line(text, "the robot") == '- "pass" with "agent": "robot" (the robot): "right" to keep the robot on your right and cross behind the robot'


def test_pairs_records_no_side_fields():
    harness = PRESETS["harness_v2"].harness("human", {"output": "skills", "units": "m"})
    exp, trip = harness.experiment(), moving_trip(crossing_robot(0.5), FAR)
    planner = exp.planner(exp, trip, harness.framing, "think")
    track = np.asarray(trip["tracks"]["human0"], float)[:2, :2]
    scene = Scene(trip, SITE, 1, track, track_motion(track))
    planner.closing_text(scene)
    planner.positions(planner.parse('{"skill": "pass", "agent": "robot", "side": "behind", "speed": 1}', 1), scene)
    assert not {"old_sides", "side_orders", "held"} & set(planner.record)


# The harness setting


def test_side_words_experiment_id_and_constraint():
    harness = PRESETS["harness_v2"].harness("human", parse_overrides(["output=skills", "side_words=left_right"]))
    assert harness.id == "rh_skills_px_bev_conv_left_right" and harness.experiment().side_words == "left_right"
    assert PRESETS["harness_v2"].harness("human", {"output": "skills"}).id == "rh_skills_px_bev_conv"
    assert (PRESETS["harness_v2"].harness("human", {"output": "skills", "speed_limit": True, "side_words": "left_right"}).id
            == "rh_skills_px_bev_conv_speed_limit_left_right")
    with pytest.raises(ValueError, match="goes only with output=skills"):
        PRESETS["harness_v2"].harness("human", {"side_words": "left_right"})
    with pytest.raises(ValueError, match="side_words="):
        PRESETS["harness_v2"].harness("human", {"output": "skills", "side_words": "sides"})


def test_side_words_round_trips_through_harness_json_and_old_files_load_as_pairs(tmp_path):
    left_right = PRESETS["harness_v2"].harness("human", {"output": "skills", "side_words": "left_right"})
    pairs = PRESETS["harness_v2"].harness("human", {"output": "skills"})
    for h in (left_right, pairs):
        write_harness_file(tmp_path, "harness_v2", h, {})
        write_harness_file(tmp_path, "harness_v2", h, {})  # an existing file with the same settings is accepted
    stored = {h.id: json.loads((tmp_path / h.id / h.framing / HARNESS_FILE).read_text())["settings"] for h in (left_right, pairs)}
    assert stored[left_right.id]["side_words"] == "left_right" and "side_words" not in stored[pairs.id]
    assert run_experiments(tmp_path) == {left_right.id: left_right.experiment(), pairs.id: pairs.experiment()}
    assert stored_harness({"settings": stored[pairs.id]})[0].side_words == "pairs"  # a file without side_words, as written before it existed
