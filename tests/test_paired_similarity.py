import numpy as np
import pandas as pd
import pytest
from scipy.stats import wasserstein_distance

from metrics.human_similarity import FEATURE_NAMES
from traj_gen.analysis import paired_similarity as P

FEATURES = list(FEATURE_NAMES)


def move(rng, trial, speed_shift=0.0):
    """A synthetic move record of trial (site "laas"), with turning angles spread over 0-40 deg."""
    return {"stratum": ("a", "b"), "trial": ("laas", trial), "speed": rng.normal(1.0, 0.2, rng.integers(5, 12)) + speed_shift,
            "turning_angle": rng.uniform(0, 40, rng.integers(2, 8)), "min_distance_robot": rng.uniform(0.5, 2, 1),
            "min_distance_human": rng.uniform(0.5, 2, 1)}


def site(seed=1, comparison_trials=6, moves_per_trial=8, generation_trials=("g1", "g2", "g3"), traversals_per_trial=4):
    """(real moves {trip id: record}, real contact {trip id: bool}, generation traversals by trial)."""
    rng = np.random.default_rng(seed)
    real = {f"c{c}_{k}": move(rng, f"c{c}") for c in range(comparison_trials) for k in range(moves_per_trial)}
    traversals = {g: [f"{g}_{k}" for k in range(traversals_per_trial)] for g in generation_trials}
    real |= {t: move(rng, g) for g, trips in traversals.items() for t in trips}
    contact = {t: bool(rng.random() < 0.3) for trips in traversals.values() for t in trips}
    return real, contact, traversals


def copies(real, contact, trips, n_samples=1):
    return {t: [{**real[t], "contact": contact[t]} for _ in range(n_samples)] for t in trips}


def score(generated, real, contact, **kw):
    rows, resamples, trials = P.score_site(generated, real, contact, n_resamples=kw.pop("n_resamples", 60), seed=kw.pop("seed", 0), **kw)
    return {(r["arm"], r["feature"]): r for r in rows}, resamples, trials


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
    trips = [t for ts in traversals.values() for t in ts]
    rows, resamples, _ = score({"copy": copies(real, contact, trips, n_samples=2)}, real, contact)
    for f in [*FEATURES, P.CONTACT]:
        assert np.all(resamples[("copy", f)]["D"] == 0)
        assert rows[("copy", f)]["D"] == 0
        assert rows[("copy", f)]["verdict"] == P.NOT_DISTINGUISHABLE
    assert rows[("copy", "speed")]["W_direct"] == pytest.approx(0, abs=1e-12)


def test_faster_generated_speed_is_farther_than_real():
    real, contact, traversals = site()
    trips = [t for ts in traversals.values() for t in ts]
    faster = {t: [{**r, "speed": r["speed"] + 0.5} for r in samples] for t, samples in copies(real, contact, trips).items()}
    rows, _, _ = score({"faster": faster}, real, contact)
    assert rows[("faster", "speed")]["D"] > 0
    assert rows[("faster", "speed")]["D_lo"] > 0
    assert rows[("faster", "speed")]["verdict"] == "farther than real"


def test_same_seed_same_output_and_arms_share_the_draws():
    real, contact, traversals = site()
    trips = [t for ts in traversals.values() for t in ts]
    rng = np.random.default_rng(5)
    noisy = {t: [{**real[t], "speed": real[t]["speed"] + rng.normal(0, 0.3), "contact": bool(rng.random() < 0.5)} for _ in range(3)] for t in trips}
    first = score({"a": noisy, "b": noisy}, real, contact, seed=3)
    second = score({"a": noisy, "b": noisy}, real, contact, seed=3)
    for f in [*FEATURES, P.CONTACT]:
        for name in ("W_gen", "W_real", "D"):
            np.testing.assert_array_equal(first[1][("a", f)][name], second[1][("a", f)][name])
            np.testing.assert_array_equal(first[1][("a", f)][name], first[1][("b", f)][name])
    assert pd.DataFrame(first[0].values()).equals(pd.DataFrame(second[0].values()))


def test_turning_floor_in_every_pile():
    record = {"turning_angle": np.array([0.0, 3.0, 10.0, 25.0])}
    np.testing.assert_array_equal(P.floored(record)["turning_angle"], [10.0, 10.0, 10.0, 25.0])
    # Two sets that differ only below the floor score the same.
    real, contact, traversals = site()
    trips = [t for ts in traversals.values() for t in ts]
    for r in real.values():
        r["turning_angle"] = r["turning_angle"] + 15  # all real and comparison angles at 15 deg or more
    straight = {t: [{**r, "turning_angle": np.zeros(3)} for r in samples] for t, samples in copies(real, contact, trips).items()}
    wobbly = {t: [{**r, "turning_angle": np.full(3, 9.0)} for r in samples] for t, samples in copies(real, contact, trips).items()}
    rows, resamples, _ = score({"straight": straight, "wobbly": wobbly}, real, contact)
    assert rows[("straight", "turning_angle")]["W_gen"] == rows[("wobbly", "turning_angle")]["W_gen"]
    # The comparison pile is floored too: copies of real moves with angles below 10 deg still give D = 0.
    for r in real.values():
        r["turning_angle"] = r["turning_angle"] - 15
    rows, _, _ = score({"copy": copies(real, contact, trips)}, real, contact)
    assert rows[("copy", "turning_angle")]["D"] == 0
    floor = lambda trip_ids: np.maximum(np.concatenate([real[t]["turning_angle"] for t in trip_ids]), 10.0)
    comparison = [t for t in real if t.startswith("c")]
    assert rows[("copy", "turning_angle")]["W_real"] == pytest.approx(wasserstein_distance(floor(trips), floor(comparison)), abs=1e-10)


def test_one_generated_move_per_drawn_traversal(monkeypatch):
    real, contact, traversals = site()
    trips = [t for ts in traversals.values() for t in ts]
    generated = copies(real, contact, trips, n_samples=3)
    sizes = []
    original = P.pile

    def counting(records, feature):
        if feature == "min_distance_robot":  # one value per move
            sizes.append(len(records))
        return original(records, feature)

    monkeypatch.setattr(P, "pile", counting)
    score({"three": generated}, real, contact, n_resamples=20)
    generated_sizes, real_sizes = sizes[0::2], sizes[1::2]  # pile(chosen) then pile(real) in every draw
    assert generated_sizes == real_sizes
    assert set(generated_sizes[:P.POINT_DRAWS]) == {len(trips)}
    assert all(s % 4 == 0 and s > 0 for s in generated_sizes[P.POINT_DRAWS:])  # whole trials of 4 traversals, repeated when drawn twice


def test_comparison_set_and_exclusion():
    real, contact, traversals = site()
    a = copies(real, contact, traversals["g1"] + traversals["g2"])
    b = copies(real, contact, traversals["g3"])
    rows, _, trials = score({"a": a, "b": b}, real, contact)
    assert trials["generation"] == ["g1", "g2", "g3"]
    assert trials["comparison"] == [f"c{c}" for c in range(6)]  # every generation trial of any arm is out of the comparison set
    excluded_rows, _, excluded_trials = score({"a": a, "b": b}, real, contact, excluded=frozenset({"g2", "g3"}))
    assert excluded_trials["generation"] == ["g1"]
    assert excluded_trials["comparison"] == trials["comparison"]
    assert excluded_rows[("a", "speed")]["n_paired_traversals"] == 4
    assert excluded_rows[("a", "speed")]["n_comparison_trials"] == 6
    assert ("b", "speed") in excluded_rows and excluded_rows[("b", "speed")]["n_paired_traversals"] == 0


def test_traversal_without_real_move_is_an_error():
    real, contact, traversals = site()
    generated = copies(real, contact, traversals["g1"])
    generated["missing_trip"] = generated[traversals["g1"][0]]
    with pytest.raises(ValueError, match="missing_trip"):
        score({"a": generated}, real, contact)


def test_excluding_every_generation_trial_gives_no_rows():
    real, contact, traversals = site()
    rows, resamples, trials = score({"a": copies(real, contact, traversals["g1"])}, real, contact, excluded=frozenset({"g1"}))
    assert rows == {} and resamples == {} and trials["generation"] == []
