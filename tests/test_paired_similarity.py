import numpy as np
import pandas as pd
import pytest
from scipy.stats import wasserstein_distance

from metrics.human_similarity import FEATURE_NAMES
from traj_gen.analysis import paired_similarity as P

FEATURES = list(FEATURE_NAMES)
GENERATION = [f"g{k}" for k in range(1, 7)]
COMPARISON = [f"c{k}" for k in range(6)]


def move(rng, trial, speed_shift=0.0):
    """A synthetic move record of trial (site "laas"), with turning angles spread over 0-40 deg."""
    return {"stratum": ("a", "b"), "trial": ("laas", trial), "speed": rng.normal(1.0, 0.2, rng.integers(5, 12)) + speed_shift,
            "turning_angle": rng.uniform(0, 40, rng.integers(2, 8)), "min_distance_robot": rng.uniform(0.5, 2, 1),
            "min_distance_human": rng.uniform(0.5, 2, 1)}


def site(seed=1, moves_per_trial=8, traversals_per_trial=4):
    """(real moves {trip id: record}, real contact {trip id: bool}, generation traversals by trial). Each generation trial also has a real
    move that is not a traversal, so the sample-choice vectors are longer than the arm's traversals."""
    rng = np.random.default_rng(seed)
    real = {f"{c}_{k}": move(rng, c) for c in COMPARISON for k in range(moves_per_trial)}
    traversals = {g: [f"{g}_{k}" for k in range(traversals_per_trial)] for g in GENERATION}
    real |= {t: move(rng, g) for g, trips in traversals.items() for t in [*trips, f"{g}_other"]}
    contact = {t: bool(rng.random() < 0.3) for trips in traversals.values() for t in trips}
    return real, contact, traversals


def copies(real, contact, trips, n_samples=1):
    return {t: [{**real[t], "contact": contact[t]} for _ in range(n_samples)] for t in trips}


def differing(real, trips, seed=5, n_samples=3):
    """n_samples per traversal that differ in speed and contact."""
    rng = np.random.default_rng(seed)
    return {t: [{**real[t], "speed": real[t]["speed"] + rng.normal(0, 0.3), "contact": bool(rng.random() < 0.5)} for _ in range(n_samples)]
            for t in trips}


def all_trips(traversals, trials=GENERATION):
    return [t for g in trials for t in traversals[g]]


def score(generated, real, contact, n_resamples=60, seed=0):
    drawn = P.comparison_draws(len(COMPARISON), n_resamples, seed)
    rows, resamples, plan = P.score_site(generated, real, contact, generation_trials=GENERATION, comparison_trials=COMPARISON,
                                         comparison_resamples=drawn, seed=seed, features=FEATURE_NAMES)
    return {(r["arm"], r["feature"]): r for r in rows}, resamples, plan


def test_weighted_w1_matches_scipy():
    rng = np.random.default_rng(0)
    for _ in range(20):
        u = rng.normal(0, 1, rng.integers(1, 30))
        v = np.sort(rng.normal(0.3, 1.5, 50))
        v[10:15] = v[10]  # ties
        weights = rng.integers(0, 4, v.size)
        weights[0] = 1
        cum_w, cum_wv = np.concatenate(([0], np.cumsum(weights))), np.concatenate(([0.0], np.cumsum(weights * v)))
        assert P.w1_to_weighted(u, v, cum_w, cum_wv) == pytest.approx(wasserstein_distance(u, v, v_weights=weights), abs=1e-10)


def test_copies_of_real_moves_give_zero_difference():
    real, contact, traversals = site()
    rows, resamples, _ = score({"copy": copies(real, contact, all_trips(traversals), n_samples=2)}, real, contact)
    for f in [*FEATURES, P.CONTACT]:
        assert np.all(resamples[("copy", f)]["D"] == 0)
        assert rows[("copy", f)]["D"] == 0
        assert rows[("copy", f)]["n_resamples_valid"] == 60
        assert rows[("copy", f)]["verdict"] == P.NOT_DISTINGUISHABLE
    assert rows[("copy", "speed")]["W_direct"] == pytest.approx(0, abs=1e-12)


def test_faster_generated_speed_is_farther_than_real():
    real, contact, traversals = site()
    faster = {t: [{**r, "speed": r["speed"] + 0.5} for r in samples] for t, samples in copies(real, contact, all_trips(traversals)).items()}
    rows, _, _ = score({"faster": faster}, real, contact)
    assert rows[("faster", "speed")]["D"] > 0
    assert rows[("faster", "speed")]["D_lo"] > 0
    assert rows[("faster", "speed")]["verdict"] == "farther than real"


def test_same_seed_same_output_and_identical_arms_share_the_draws():
    real, contact, traversals = site()
    noisy = differing(real, all_trips(traversals))
    first = score({"a": noisy, "b": noisy}, real, contact, seed=3)
    second = score({"a": noisy, "b": noisy}, real, contact, seed=3)
    for f in [*FEATURES, P.CONTACT]:
        for name in ("W_gen", "W_real", "D"):
            np.testing.assert_array_equal(first[1][("a", f)][name], second[1][("a", f)][name])
            np.testing.assert_array_equal(first[1][("a", f)][name], first[1][("b", f)][name])
    assert pd.DataFrame(first[0].values()).equals(pd.DataFrame(second[0].values()))
    assert first[2] == second[2]


def test_arms_covering_the_same_trials_share_generation_draws_and_fewer_trials_get_their_own():
    real, contact, traversals = site()
    trips = all_trips(traversals)
    # b covers the same six trials as a but misses one traversal, c covers five trials
    a, b, c = differing(real, trips, seed=5), differing(real, trips[1:], seed=6), differing(real, all_trips(traversals, GENERATION[:5]), seed=7)
    _, resamples, plan = score({"a": a, "b": b, "c": c}, real, contact)
    assert sorted(tuple(g["trials"]) for g in plan["generation"]) == [tuple(GENERATION[:5]), tuple(GENERATION)]
    assert len(plan["generation"][0]["draws"]) == 60
    draws = {tuple(g["trials"]): np.array(g["draws"]) for g in plan["generation"]}
    assert not np.array_equal(draws[tuple(GENERATION[:5])], draws[tuple(GENERATION)][:, :5])
    # a and b see the same comparison and generation draws: their real piles are the same in every resample where the traversal b
    # misses was not drawn, and the comparison pile is the same in all
    same_real = resamples[("a", "speed")]["W_real"] == resamples[("b", "speed")]["W_real"]
    g1 = np.array([0 not in d for d in draws[tuple(GENERATION)]])
    assert np.all(same_real[g1])
    # and identical copies of a and b give identical results (the sample-choice numbers are shared too)
    _, twins, _ = score({"a": a, "b": {t: a[t] for t in trips[1:]}}, real, contact)
    _, alone, _ = score({"b": {t: a[t] for t in trips[1:]}}, real, contact)
    for name in ("W_gen", "W_real", "W_direct"):
        np.testing.assert_array_equal(twins[("b", "speed")][name], alone[("b", "speed")][name])


def test_brute_force_one_resample():
    real, contact, traversals = site()
    trips = all_trips(traversals)
    generated = differing(real, trips, seed=11)
    n_resamples, seed = 40, 2
    drawn = P.comparison_draws(len(COMPARISON), n_resamples, seed)
    _, resamples, plan = P.score_site({"arm": generated}, real, contact, generation_trials=GENERATION, comparison_trials=COMPARISON,
                                      comparison_resamples=drawn, seed=seed, features=FEATURE_NAMES)
    sizes = [len([t for t in real if real[t]["trial"][1] == g]) for g in GENERATION]
    _, trial_draws, uniforms = P.generation_draws(sizes, n_resamples, P.trial_set_seed(seed, GENERATION))
    np.testing.assert_array_equal(trial_draws, plan["generation"][0]["draws"])
    b = next(b for b in range(n_resamples) if len(set(drawn[b])) < len(COMPARISON) and len(set(trial_draws[b])) < len(GENERATION))
    floor = lambda values, f: np.maximum(values, 10.0) if f == "turning_angle" else values  # noqa: E731
    chosen, real_side, real_contact = [], [], []
    for i, u in zip(trial_draws[b], uniforms[b]):
        trial_trips = sorted(t for t in real if real[t]["trial"][1] == GENERATION[i])
        for t in traversals[GENERATION[i]]:
            chosen.append(generated[t][int(u[trial_trips.index(t)] * 3)])
            real_side.append(real[t])
            real_contact.append(contact[t])
    for f in FEATURES:
        comp = floor(np.concatenate([real[t][f] for c in drawn[b] for t in real if real[t]["trial"][1] == COMPARISON[c]]), f)
        gen = floor(np.concatenate([r[f] for r in chosen]), f)
        rl = floor(np.concatenate([r[f] for r in real_side]), f)
        w_gen, w_real = wasserstein_distance(gen, comp), wasserstein_distance(rl, comp)
        got = resamples[("arm", f)]
        assert got["W_gen"][b] == pytest.approx(w_gen, abs=1e-10)
        assert got["W_real"][b] == pytest.approx(w_real, abs=1e-10)
        assert got["D"][b] == pytest.approx(w_gen - w_real, abs=1e-10)
        assert got["W_direct"][b] == pytest.approx(wasserstein_distance(gen, rl), abs=1e-10)
    got = resamples[("arm", P.CONTACT)]
    assert got["W_gen"][b] == pytest.approx(np.mean([r["contact"] for r in chosen]))
    assert got["W_real"][b] == pytest.approx(np.mean(real_contact))


def test_samples_are_picked_about_equally_often():
    real, contact, traversals = site()
    trips = all_trips(traversals)
    marked = {t: [{**real[t], "contact": k == 0} for k in range(3)] for t in trips}  # contact marks the first of three samples
    rows, resamples, _ = score({"marked": marked}, real, contact, n_resamples=200)
    assert rows[("marked", P.CONTACT)]["W_gen"] == pytest.approx(1 / 3, abs=0.02)  # 200 x 24 picks: SD about 0.007
    assert resamples[("marked", P.CONTACT)]["W_gen"].mean() == pytest.approx(1 / 3, abs=0.02)


def test_turning_floor_in_every_pile():
    record = {"turning_angle": np.array([0.0, 3.0, 10.0, 25.0])}
    np.testing.assert_array_equal(P.floored(record)["turning_angle"], [10.0, 10.0, 10.0, 25.0])
    real, contact, traversals = site()
    trips = all_trips(traversals)
    for r in real.values():
        r["turning_angle"] = r["turning_angle"] + 15  # all real and comparison angles at 15 deg or more
    straight = {t: [{**r, "turning_angle": np.zeros(3)} for r in samples] for t, samples in copies(real, contact, trips).items()}
    wobbly = {t: [{**r, "turning_angle": np.full(3, 9.0)} for r in samples] for t, samples in copies(real, contact, trips).items()}
    rows, _, _ = score({"straight": straight, "wobbly": wobbly}, real, contact)
    assert rows[("straight", "turning_angle")]["W_gen"] == rows[("wobbly", "turning_angle")]["W_gen"]
    for r in real.values():
        r["turning_angle"] = r["turning_angle"] - 15
    rows, _, _ = score({"copy": copies(real, contact, trips)}, real, contact)
    assert rows[("copy", "turning_angle")]["D"] == 0
    floor = lambda trip_ids: np.maximum(np.concatenate([real[t]["turning_angle"] for t in trip_ids]), 10.0)  # noqa: E731
    comparison = [t for t in real if t.startswith("c")]
    assert rows[("copy", "turning_angle")]["W_real"] == pytest.approx(wasserstein_distance(floor(trips), floor(comparison)), abs=1e-10)


def test_one_generated_move_per_drawn_traversal(monkeypatch):
    real, contact, traversals = site()
    trips = all_trips(traversals)
    sizes = []
    original = P.pile

    def counting(records, feature):
        if feature == "min_distance_robot":  # one value per move
            sizes.append(len(records))
        return original(records, feature)

    monkeypatch.setattr(P, "pile", counting)
    score({"three": copies(real, contact, trips, n_samples=3)}, real, contact, n_resamples=20)
    generated_sizes, real_sizes = sizes[0::2], sizes[1::2]  # pile(chosen) then pile(real) in every draw
    assert generated_sizes == real_sizes
    assert set(generated_sizes[:P.POINT_DRAWS]) == {len(trips)}
    assert set(generated_sizes[P.POINT_DRAWS:]) == {len(trips)}  # every drawn trial adds its 4 traversals, six trials drawn


def test_comparison_set_is_the_split_whatever_the_arms():
    real, contact, traversals = site()
    # g6's traversals all failed: the arm covers g1-g5 only, and g6's real moves stay out of the comparison set
    rows, _, plan = score({"a": copies(real, contact, all_trips(traversals, GENERATION[:5]))}, real, contact)
    assert plan["comparison_trials"] == COMPARISON
    assert rows[("a", "speed")]["n_comparison_trials"] == 6 and rows[("a", "speed")]["n_comparison_moves"] == 48
    trips = all_trips(traversals, GENERATION[:5])
    comparison = np.concatenate([real[t]["speed"] for t in real if real[t]["trial"][1] in COMPARISON])
    assert rows[("a", "speed")]["W_real"] == pytest.approx(wasserstein_distance(np.concatenate([real[t]["speed"] for t in trips]), comparison), abs=1e-10)


def test_episodes_in_a_comparison_trial_raise():
    real, contact, traversals = site()
    trial_of = {t: r["trial"][1] for t, r in real.items()}
    P.check_split({"a": set(traversals["g1"])}, trial_of, COMPARISON)
    with pytest.raises(ValueError, match="comparison trials"):
        P.check_split({"a": set(traversals["g1"]) | {"c2_0"}}, trial_of, COMPARISON)
    with pytest.raises(ValueError, match="not a generation trial"):
        score({"a": copies(real, {**contact, "c2_0": False}, ["c2_0"])}, real, {**contact, "c2_0": False})


def test_too_few_generation_trials_gives_point_values_only():
    real, contact, traversals = site()
    rows, resamples, _ = score({"few": copies(real, contact, all_trips(traversals, GENERATION[:3]))}, real, contact)
    for f in [*FEATURES, P.CONTACT]:
        row = rows[("few", f)]
        assert row["verdict"] == "too few generation trials (3)"
        assert row["n_resamples_valid"] == 0
        assert np.isnan(row["D_lo"]) and np.isnan(row["W_gen_hi"])
        assert row["D"] == 0
        assert ("few", f) not in resamples


def test_traversal_without_real_move_is_an_error():
    real, contact, traversals = site()
    generated = copies(real, contact, traversals["g1"])
    generated["missing_trip"] = generated[traversals["g1"][0]]
    with pytest.raises(ValueError, match="missing_trip"):
        score({"a": generated}, real, contact)


def test_arm_spec_without_episodes_raises(tmp_path):
    (tmp_path / "analysis").mkdir()
    pd.DataFrame([{"kind": "human", "experiment": "straight", "framing": "-", "thinking": "-", "trip": "t", "sample": 0}]).to_csv(
        tmp_path / "analysis" / "episodes.csv", index=False)
    assert len(P.arm_episodes([{"run": tmp_path, "experiment": "straight", "framing": None, "thinking": None}])) == 1
    with pytest.raises(ValueError, match="matches no person episode"):
        P.arm_episodes([{"run": tmp_path, "experiment": "straight", "framing": None, "thinking": None},
                        {"run": tmp_path, "experiment": "replay", "framing": None, "thinking": None}])


def test_floor_applies_to_every_turning_feature():
    record = {"speed": np.array([0.5]), "turning_angle": np.array([3.0, 20.0]), "turning_angle_approach_robot": np.array([4.0])}
    out = P.floored(record)
    np.testing.assert_allclose(out["turning_angle"], [10.0, 20.0])
    np.testing.assert_allclose(out["turning_angle_approach_robot"], [10.0])
    np.testing.assert_allclose(out["speed"], [0.5])


def test_requested_extra_features_are_scored():
    real, contact, traversals = site()
    rng = np.random.default_rng(3)
    for record in real.values():
        record["path_efficiency"] = rng.uniform(0.7, 1.0, 1)
    trips = all_trips(traversals)
    drawn = P.comparison_draws(len(COMPARISON), 40, 0)
    rows, _, _ = P.score_site({"copy": copies(real, contact, trips)}, real, contact, generation_trials=GENERATION, comparison_trials=COMPARISON,
                              comparison_resamples=drawn, seed=0, features=(*FEATURE_NAMES, "path_efficiency"))
    by = {r["feature"]: r for r in rows}
    assert list(by) == [*FEATURE_NAMES, "path_efficiency", P.CONTACT]
    assert by["path_efficiency"]["D"] == 0 and by["path_efficiency"]["verdict"] == P.NOT_DISTINGUISHABLE


def passing(side, first=None, encounter=True, passed=True):
    return {"encounter": encounter, "passed": passed, "side": side, "person_first": first}


def test_pass_agreement_counts_and_chance():
    # Six generation trials with two traversals each. Real passes: the robot on the left in every traversal. Generated: two samples
    # per traversal, both left in the first traversal of each trial, one left and one right in the second. The other person is never
    # met, so its rows are empty.
    real, generated = {}, {}
    for g in GENERATION:
        for k in range(2):
            t = f"{g}_{k}"
            real[t] = {"trial": ("laas", g), "pass_robot": passing("left"), "pass_human": passing(None, encounter=False, passed=False)}
            sides = ["left", "left"] if k == 0 else ["left", "right"]
            generated[t] = [{"pass_robot": passing(s), "pass_human": passing(None, passed=False)} for s in sides]
    rows = {(r["agent"], r["measure"]): r for r in P.pass_agreement({"arm": generated}, real, n_resamples=50, seed=0)}
    side = rows[("robot", "side")]
    assert side["n_traversals"] == 12 and side["n_samples"] == 24 and side["n_samples_undefined"] == 0
    assert side["agreement"] == pytest.approx(0.75)   # (1 + 0.5) / 2 per trial
    assert side["real_share"] == 1.0 and side["generated_share"] == pytest.approx(0.75)
    assert side["chance"] == pytest.approx(0.75)      # p_real = 1, so chance is p_gen
    assert side["above_chance"] == pytest.approx(0.0)
    assert side["agreement_lo"] <= 0.75 <= side["agreement_hi"]
    assert rows[("robot", "crossing order")]["n_traversals"] == 0  # no crossing: the order is undefined
    assert rows[("human", "side")]["n_traversals"] == 0


def test_pass_agreement_chance_with_mixed_real_sides_and_sample_counts():
    # Two traversals per trial: the real person passed left in the first and right in the second. Generated: one sample, left, in the
    # first; three samples, left, right, right, in the second. Per trial: agreement (1 + 2/3) / 2, p_real 1/2, p_gen (1 + 1/3) / 2.
    real, generated = {}, {}
    for g in GENERATION:
        for k, (real_side, sides) in enumerate([("left", ["left"]), ("right", ["left", "right", "right"])]):
            t = f"{g}_{k}"
            real[t] = {"trial": ("laas", g), "pass_robot": passing(real_side), "pass_human": passing(None, encounter=False, passed=False)}
            generated[t] = [{"pass_robot": passing(s), "pass_human": passing(None, passed=False)} for s in sides]
    side = next(r for r in P.pass_agreement({"arm": generated}, real, n_resamples=20, seed=0) if (r["agent"], r["measure"]) == ("robot", "side"))
    p_gen = (1 + 1 / 3) / 2
    assert side["agreement"] == pytest.approx((1 + 2 / 3) / 2)
    assert side["chance"] == pytest.approx(0.5 * p_gen + 0.5 * (1 - p_gen))
    assert side["n_samples"] == 4 * len(GENERATION)


def test_pass_agreement_has_no_interval_below_the_minimum_trials():
    trials = GENERATION[:P.MIN_GENERATION_TRIALS - 1]
    real = {g: {"trial": ("laas", g), "pass_robot": passing("left"), "pass_human": passing("left")} for g in trials}
    generated = {g: [{"pass_robot": passing("left"), "pass_human": passing("right")}] for g in trials}
    for r in P.pass_agreement({"arm": generated}, real, n_resamples=20, seed=0):
        if r["measure"] == "side":
            assert r["n_traversals"] == len(trials) and np.isnan(r["agreement_lo"]) and np.isnan(r["agreement_hi"])
