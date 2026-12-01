import numpy as np
import pytest

from metrics.human_similarity import (BREAKDOWN_FEATURE_NAMES, FEATURE_NAMES, INTERACTION_FEATURE_NAMES, STEP_S, encounter_distance, encounter_phases,
                                     feature_distances, pass_record, trajectory_features)
from traj_gen.analysis.analyze import move_features

FAR = np.array([100.0, 100.0])  # another agent too far away to matter
RADII = {"person_radius_m": 0.15, "robot_radius_m": 0.15}  # equal radii: the encounter distance is ENCOUNTER_DISTANCE_M for both agents


def features(xy, stratum="all", min_displacement_m=0.15, **radii):
    xy = np.asarray(xy, dtype=float)
    far = np.tile(FAR, (len(xy), 1))
    return trajectory_features(xy, far, far, stratum, "rec", min_displacement_m=min_displacement_m, **radii)


def record(stratum="all", trial="rec", **samples):
    """A per-trajectory record with the given samples, and one zero sample for every other feature."""
    out = {"stratum": stratum, "trial": trial}
    for name in FEATURE_NAMES:
        out[name] = np.asarray(samples.get(name, [0.0]), dtype=float)
    return out


def test_straight_line_has_zero_turning_and_one_speed():
    xy = np.c_[np.arange(10) * 1.2 * STEP_S, np.zeros(10)]
    f = features(xy)
    np.testing.assert_allclose(f["speed"], 1.2)
    np.testing.assert_allclose(f["turning_angle"], 0.0, atol=1e-9)
    assert len(f["turning_angle"]) == 10 - 4


def test_corner_turning_angles_by_step():
    # Along x for four steps, then along y. The angle at step i compares p_i - p_{i-2} with p_{i+2} - p_i.
    xy = [(0, 0), (0.5, 0), (1, 0), (1.5, 0), (2, 0), (2, 0.5), (2, 1), (2, 1.5), (2, 2)]
    np.testing.assert_allclose(features(xy)["turning_angle"], [0, 45, 90, 45, 0], atol=1e-9)


def test_turning_skips_near_stationary_displacements():
    still_then_walk = [(0, 0), (0, 0), (0, 0), (0, 0), (0.5, 0), (1, 0), (1.5, 0), (2, 0)]
    walk_then_still = [(0, 0), (0.5, 0), (1, 0), (1.5, 0), (1.5, 0), (1.5, 0), (1.5, 0), (1.5, 0)]
    # Kept angles: steps 4 and 5 in the first path, only step 2 in the second.
    assert len(features(still_then_walk)["turning_angle"]) == 2
    assert len(features(walk_then_still)["turning_angle"]) == 1
    # A 0.1 m displacement is below 0.15 m and above 0.05 m.
    slow = np.c_[np.arange(8) * 0.05, np.zeros(8)]
    assert len(features(slow, min_displacement_m=0.15)["turning_angle"]) == 0
    assert len(features(slow, min_displacement_m=0.05)["turning_angle"]) == 4


def test_minimum_distances_come_from_the_right_agent():
    xy = np.c_[np.arange(5.0), np.zeros(5)]
    robot = np.tile([2.0, 1.0], (5, 1))  # closest at step 2, 1.0 m
    other = np.tile([4.0, 0.6], (5, 1))  # closest at step 4, 0.6 m
    f = trajectory_features(xy, robot, other, "all", "rec", min_displacement_m=0.15)
    np.testing.assert_allclose(f["min_distance_robot"], [1.0])
    np.testing.assert_allclose(f["min_distance_human"], [0.6])


def compare(generated, real, reference_pool, seed=0, n_draws=200, per_trial=1, reference_seed=0):
    rng = np.random.default_rng(seed)
    return feature_distances(generated, real, reference_pool, n_bootstrap=n_draws, rng=rng,
                             reference_draws_per_trial=per_trial, reference_seed=reference_seed)


def test_identical_sets_have_zero_distance():
    rng = np.random.default_rng(1)
    base = [record(speed=rng.uniform(0, 2, 5), turning_angle=rng.uniform(0, 180, 3)) for _ in range(6)]
    out = compare(base, base + base, base)
    for name in FEATURE_NAMES:
        assert out[name].w1 == pytest.approx(0.0, abs=1e-12)


def test_shifted_set_distance_equals_the_shift():
    rng = np.random.default_rng(2)
    base = [record(speed=rng.uniform(0, 2, rng.integers(1, 8))) for _ in range(6)]
    shifted = [record(speed=r["speed"] + 0.3) for r in base]
    assert compare(shifted, base, base)["speed"].w1 == pytest.approx(0.3)


def test_samples_are_pooled_not_averaged_per_trajectory():
    # Pooled, the generated samples are 3/4 at 0 and 1/4 at 1, so W1 to all-zero samples is 0.25.
    # Weighting each trajectory equally would give 0.5.
    generated = [record(speed=[0, 0, 0]), record(speed=[1])]
    real = [record(speed=[0]) for _ in range(3)]
    assert compare(generated, real, real)["speed"].w1 == pytest.approx(0.25)


def test_bootstrap_resamples_trajectories_not_samples():
    # Two generated trajectories of 100 identical samples each. Resampling trajectories gives W1 0 (one of
    # each) or 0.5 (two of one), each with probability 1/2. Resampling samples would keep W1 near 0.
    generated = [record(speed=np.zeros(100)), record(speed=np.ones(100))]
    real = [record(speed=np.r_[np.zeros(50), np.ones(50)]) for _ in range(3)]
    low, high = compare(generated, real, real, n_draws=1000)["speed"].w1_interval
    assert low == pytest.approx(0.0, abs=1e-12)
    assert high == pytest.approx(0.5)


def test_reference_draws_one_other_trial_against_the_real_set_without_it():
    # Trial A moves at 0 and B at 1, and the real set is both. Each draw compares one trial with the other,
    # so every reference W1 is 1. Comparing a trial with a real set that still holds its own moves gives 0.5.
    # Trial G, which the generated set comes from, must never be drawn: its moves at 5 would give W1 above 1.
    generated = [record(speed=[0.0], trial="G")]
    a = [record(speed=[0.0], trial=("um", "um1")) for _ in range(3)]  # labels as analyze gives them: (site, trial)
    b = [record(speed=[1.0], trial=("um", "um2")) for _ in range(3)]
    g = [record(speed=[5.0], trial="G")]
    out = compare(generated, a + b, a + b + g)["speed"]
    assert out.n_reference_used == 2
    assert out.reference_median == pytest.approx(1.0)
    assert out.reference_interval == pytest.approx((1.0, 1.0))  # min and max of two draws


def test_reference_matches_the_generated_station_mix_within_a_trial():
    # Trial A has three moves of stratum "a" at 0 and three of "b" at 5. The generated set has two moves of "a",
    # so A's draw is two of its "a" moves, which are at 0 like the real set: W1 0. Drawing A's moves regardless of
    # stratum would bring in moves at 5.
    generated = [record("a", speed=[0.0], trial="G") for _ in range(2)]
    real = [record("a", speed=[0.0], trial="R") for _ in range(4)]
    pool = [record("a", speed=[0.0], trial="A") for _ in range(3)] + [record("b", speed=[5.0], trial="A") for _ in range(3)]
    out = compare(generated, real, pool)["speed"]
    assert out.reference_median == pytest.approx(0.0, abs=1e-12)
    assert out.reference_moves_median == 2


def test_draws_without_samples_of_a_feature_are_skipped_for_that_feature_only():
    # Trial B's moves have no turning angle (too short), so B's draw has no turning sample: it is skipped for
    # turning and still used for speed. A generated set without any turning sample has no turning W1.
    generated = [record(speed=[1.0], turning_angle=[], trial="G")]
    real = [record(speed=[1.0], turning_angle=[10.0], trial="R")]
    pool = [record(speed=[1.0], turning_angle=[10.0], trial="A"), record(speed=[2.0], turning_angle=[], trial="B")]
    out = compare(generated, real, pool, n_draws=50)
    assert out["speed"].n_reference_used == 2 and out["turning_angle"].n_reference_used == 1
    assert out["speed"].reference_interval == pytest.approx((0.0, 1.0))
    assert np.isnan(out["turning_angle"].w1) and out["turning_angle"].n_bootstrap_used == 0
    assert out["speed"].n_bootstrap_used == 50


def test_moves_of_one_participant_pair_share_a_trial_label_across_controllers():
    # One trial is one participant pair that ran every controller. Labelling moves by recording (trial and controller)
    # would split the pair into several reference draws and compare a pair's moves with the same pair's other runs.
    def trip(controller):
        return {"agent": "human0", "start_goal": "0", "goal": "1", "site": "um", "trial": "um1", "controller": controller}

    positions = {"human0": np.zeros((5, 2)), "robot": np.ones((5, 2)), "human1": np.ones((5, 2))}
    assert move_features(trip("cv"), positions, 4)["trial"] == move_features(trip("hst"), positions, 4)["trial"] == ("um", "um1")


def test_move_features_has_the_interaction_features_only_with_the_site():
    trip = {"agent": "human0", "start_goal": "0", "goal": "1", "site": "um", "trial": "um1"}
    positions = {"human0": walk([0, 0], [1, 0], 6), "robot": np.tile([2.0, 0.5], (6, 1)), "human1": np.tile(FAR, (6, 1))}
    assert set(move_features(trip, positions, 5)) == {"stratum", "trial", *FEATURE_NAMES}
    with_site = move_features(trip, positions, 5, {"footprint_m": [0.4, 0.6]})
    assert {*INTERACTION_FEATURE_NAMES, *BREAKDOWN_FEATURE_NAMES, "pass_robot", "pass_human"} <= set(with_site)


def test_reference_pools_several_subsets_per_trial():
    # Trial A has moves at 0, 1 and 2 and the generated set one move, so each of A's draws is one of them: W1 to the
    # real set (all at 0) is 0, 1 or 2. Twenty draws from each of two such trials give 40 pooled draws covering all three.
    generated = [record(speed=[0.0], trial="G")]
    real = [record(speed=[0.0], trial="R")]
    pool = [record(speed=[v], trial=t) for t in ("A", "B") for v in (0.0, 1.0, 2.0)]
    out = compare(generated, real, pool, per_trial=20)["speed"]
    assert out.n_reference_used == 40 and out.n_reference_trials == 2
    assert out.reference_interval == pytest.approx((0.0, 2.0))  # 2.5 and 97.5 percentiles of 40 draws over {0, 1, 2}


def test_reference_does_not_depend_on_the_generated_values_or_the_bootstrap_seed():
    # Two generated sets with the same count per stratum but other values, compared with different bootstrap seeds,
    # get the same reference: the subsets come from their own seeded generators.
    rng = np.random.default_rng(3)
    real = [record(speed=rng.uniform(0, 2, 4), trial="R") for _ in range(5)]
    pool = [record("ab"[i % 2], speed=rng.uniform(0, 2, 4), trial=f"T{i % 4}") for i in range(40)]
    first = [record("a", speed=[0.1], trial="G"), record("b", speed=[0.2], trial="G")]
    second = [record("a", speed=[1.5, 1.7], trial="G"), record("b", speed=[0.9], trial="G")]
    one = compare(first, real, pool, seed=1, per_trial=10)["speed"]
    two = compare(second, real, pool, seed=2, per_trial=10)["speed"]
    assert (one.reference_median, one.reference_interval) == (two.reference_median, two.reference_interval)


def walk(start, velocity, n):
    """(n, 2) positions from start at a constant velocity (m/s), every STEP_S."""
    return np.asarray(start, float) + np.outer(np.arange(n) * STEP_S, velocity)


def test_head_on_encounter_phases():
    # The other agent comes head on at 1 m/s with 0.5 m of lateral offset, 8.2 m away. The closest pass is 0.5 m. It is within
    # 3 s from step 3 (3.0 - 0.4 * 0.75 s ahead) and the two pass during step 10, so the approach is steps 3-10 and the 3 s after
    # it steps 11-18.
    me, other = walk([0, 0], [1, 0], 25), walk([8.2, 0.5], [-1, 0], 25)
    approach, after = encounter_phases(me, other)
    np.testing.assert_array_equal(np.flatnonzero(approach), np.arange(3, 11))
    np.testing.assert_array_equal(np.flatnonzero(after), np.arange(11, 19))


def test_no_encounter_with_a_wide_pass_or_a_receding_agent():
    me = walk([0, 0], [1, 0], 25)
    wide = walk([8.2, 1.5], [-1, 0], 25)       # passes 1.5 m away
    receding = walk([0.5, 0.2], [1.5, 0], 25)  # close but moving away faster
    for other in (wide, receding):
        approach, after = encounter_phases(me, other)
        assert not approach.any() and not after.any()


def test_interaction_split_assigns_speeds_and_turns_to_the_previous_step():
    # The corner path at 1.25 m/s, with a standing robot at (2.6, 0.4): steps 0-4 close on it with a predicted pass under 1 m,
    # step 5 moves away, so steps 5-7 are after the approach. A speed belongs to the step before its own, a turning angle at sample
    # c to step c - 1.
    xy = np.array([(0, 0), (0.5, 0), (1, 0), (1.5, 0), (2, 0), (2, 0.5), (2, 1), (2, 1.5), (2, 2)], float)
    robot = np.tile([2.6, 0.4], (len(xy), 1))
    far = np.tile(FAR, (len(xy), 1))
    f = trajectory_features(xy, robot, far, "all", "rec", min_displacement_m=0.15, **RADII)
    np.testing.assert_allclose(f["turning_angle_approach_robot"], [0, 45, 90, 45], atol=1e-9)
    np.testing.assert_allclose(f["turning_angle_after_robot"], [0], atol=1e-9)
    np.testing.assert_allclose(f["speed_approach_robot"], [1.25] * 5)
    np.testing.assert_allclose(f["speed_after_robot"], [1.25] * 2)
    np.testing.assert_allclose(f["approach_share_robot"], [5 / 8])
    for name in ("speed_approach_human", "turning_angle_approach_human", "speed_after_human", "turning_angle_after_human"):
        assert f[name].size == 0
    np.testing.assert_allclose(f["approach_share_human"], [0.0])
    np.testing.assert_allclose(f["path_efficiency"], [np.sqrt(8) / 4])
    # The other person is far away, so the approach to either agent is the approach to the robot.
    np.testing.assert_allclose(f["approach_share"], [5 / 8])
    np.testing.assert_allclose(f["turning_angle_approach"], [0, 45, 90, 45], atol=1e-9)


def test_approach_to_either_agent_is_the_union_of_the_two():
    # The corner path again, with the robot at (2.6, 0.4) on the approach over steps 0-4 and a standing person at (2.5, 2.6) over
    # steps 4-7 (closest pass 0.5 m along the second leg, 2.6 m along the first). Every step is on the approach to one of them,
    # so every turning angle (samples 2-6: 0, 45, 90, 45, 0 deg) is on the approach; the person alone has those of steps 4 and 5.
    xy = np.array([(0, 0), (0.5, 0), (1, 0), (1.5, 0), (2, 0), (2, 0.5), (2, 1), (2, 1.5), (2, 2)], float)
    robot, person = np.tile([2.6, 0.4], (len(xy), 1)), np.tile([2.5, 2.6], (len(xy), 1))
    f = trajectory_features(xy, robot, person, "all", "rec", min_displacement_m=0.15, **RADII)
    np.testing.assert_allclose(f["approach_share_human"], [0.5])
    np.testing.assert_allclose(f["turning_angle_approach_human"], [45, 0], atol=1e-9)
    np.testing.assert_allclose(f["approach_share"], [1.0])
    np.testing.assert_allclose(f["turning_angle_approach"], [0, 45, 90, 45, 0], atol=1e-9)


def test_encounter_distance_keeps_the_gap_between_bodies():
    # 1 m between two people's centres leaves 0.7 m between their bodies; a robot of radius 0.334 m keeps that gap at 1.184 m.
    assert encounter_distance(0.15, 0.15) == 1.0  # exactly, so the classification between two people is unchanged
    assert encounter_distance(0.15, 0.334) == pytest.approx(1.184)
    me, robot = walk([0, 0], [1, 0], 25), walk([8.2, 1.1], [-1, 0], 25)  # head on, closest pass 1.1 m between centres
    far = np.tile(FAR, (25, 1))
    small = trajectory_features(me, robot, far, "all", "rec", min_displacement_m=0.15, **RADII)
    large = trajectory_features(me, robot, far, "all", "rec", min_displacement_m=0.15, person_radius_m=0.15, robot_radius_m=0.334)
    assert small["approach_share_robot"][0] == 0 and not small["pass_robot"]["encounter"]
    assert large["approach_share_robot"][0] > 0 and large["pass_robot"]["encounter"]
    np.testing.assert_allclose(large["approach_share"], large["approach_share_robot"])


def test_interaction_features_need_both_radii_or_neither():
    xy = walk([0, 0], [1, 0], 6)
    assert set(features(xy)) == {"stratum", "trial", *FEATURE_NAMES}
    with pytest.raises(ValueError, match="both body radii"):
        features(xy, person_radius_m=0.15)


def test_straight_path_is_fully_efficient():
    f = features(np.c_[np.arange(10) * 0.5, np.zeros(10)], **RADII)
    np.testing.assert_allclose(f["path_efficiency"], [1.0])
    assert f["pass_robot"] == {"encounter": False, "passed": False, "side": None, "person_first": None}


def test_pass_side():
    me = walk([0, 0], [1, 0], 12)
    left, right = np.tile([2.0, 0.5], (12, 1)), np.tile([2.0, -0.5], (12, 1))
    assert pass_record(me, left) == {"encounter": True, "passed": True, "side": "left", "person_first": None}
    assert pass_record(me, right)["side"] == "right"
    ahead = np.tile([9.0, 0.5], (12, 1))  # still ahead when the path ends
    assert pass_record(me, ahead)["passed"] is False


def test_crossing_order():
    # The other agent crosses the person's line at x = 2 from the right, moving +y. Arriving after the person, it is passed
    # behind the person (person first), on the right; arriving before, the person goes second.
    me = walk([0, 0], [1.25, 0], 9)
    late, early = walk([2, -2.8], [0, 1.25], 9), walk([2, -1.2], [0, 1.25], 9)
    assert pass_record(me, late) == {"encounter": True, "passed": True, "side": "right", "person_first": True}
    assert pass_record(me, early)["person_first"] is False
    head_on = walk([4, 0.3], [-1.25, 0], 9)
    assert pass_record(me, head_on)["person_first"] is None


def test_turning_back_or_stopping_short_is_not_a_pass():
    agent = np.tile([3.0, 0.0], (7, 1))
    turned_back = np.array([(0, 0), (0.5, 0), (1, 0), (1.5, 0), (2, 0), (1.6, 0.3), (1.2, 0.6)], float)
    stopped = np.array([(0, 0), (0.5, 0), (1, 0), (1.5, 0), (2, 0), (2, 0), (2, 0)], float)
    for xy in (turned_back, stopped):
        record = pass_record(xy, agent)
        assert record["encounter"] and not record["passed"] and record["side"] is None


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_short_trajectories_give_consistent_interaction_features(n):
    xy = walk([0, 0], [1, 0], n)
    robot = np.tile([1.0, 0.3], (n, 1))
    f = trajectory_features(xy, robot, robot, "all", "rec", min_displacement_m=0.15, **RADII)
    assert f["approach_share"].size == (1 if n > 1 else 0)
    assert len(f["turning_angle_approach"]) <= max(n - 4, 0)
    for agent in ("robot", "human"):
        for phase in ("approach", "after"):
            assert len(f[f"speed_{phase}_{agent}"]) <= max(n - 2, 0)
            assert len(f[f"turning_angle_{phase}_{agent}"]) <= max(n - 4, 0)
        assert f[f"approach_share_{agent}"].size == (1 if n > 1 else 0)
    assert f["path_efficiency"].size == (1 if n > 1 else 0)
