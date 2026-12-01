"""Paired feature similarity: is a generated person as close to human walking in general as the real people were in the same situations?

An arm is one generation method (an experiment, framing and thinking mode, or a baseline), possibly spread over several run folders whose
episodes are pooled. Its generation traversals are the trips it generated on. The trials (participant pairs) of each site are split in
advance (--split) into generation trials and comparison trials. The comparison set is the real moves (analyze.real_pool) of the
comparison trials, whatever the arms. An arm may cover only some of the generation trials, but an episode of any status on a trip of a
comparison trial is an error.

Per arm, site and feature (human_similarity.trajectory_features), two W1 distances to the same comparison set are compared: W_gen, of the
arm's generated moves on its paired traversals, and W_real, of the real moves on the same traversals. D = W_gen - W_real. D near 0 means the
generated person is as close to people in general as the real person was in the same situations. W_direct, the W1 of the generated moves
to the real moves of the same traversals, is reported alongside. A move's values are pooled into a pile per feature (all values of all
moves) and W1 is scipy.stats.wasserstein_distance between piles, as in feature_distances.

A paired traversal is a generation traversal with at least one generated move (an ok episode that reaches its goal, move_end_index). A
generation traversal without a real move is an error: the trip lists are built by the selector, which requires one. Where an arm has
several samples on a traversal, each draw takes one of the samples that have a move, at random.

Point values use all data: W_gen, W_real and W_direct are means over POINT_DRAWS random choices of one sample per traversal (W_real is
the same in each). The intervals come from a paired resampling of trials. The comparison draws are B draws with replacement of the
comparison trials (as many as there are) from default_rng(seed), the same for every arm and feature. The generation draws are per arm,
over the generation trials the arm covers (those of its paired traversals), from a generator seeded by the seed and the sorted trial
names, so arms that cover the same trials get the same trial draws and the same sample-choice numbers and stay paired with each other.
A drawn comparison trial adds all its moves to the comparison pile and a drawn generation trial adds all the arm's traversals in it,
each repeated as often as the trial is drawn, to both the generated and the real pile. Each occurrence of a traversal picks its sample
by its own uniform number. D_lo and D_hi are the 2.5 and 97.5 percentiles of D over the resamples with a value (n_resamples_valid), and
the verdict is given only when all B have one. An arm covering fewer than MIN_GENERATION_TRIALS generation trials at a site gets point
values only, with empty intervals and the verdict "too few generation trials (n)".

The contact row compares the episode contact rate (contact_events > 0) of the chosen samples with the real rate on the same traversals,
taken from the replay baseline of the arm's run folders, under the same point rule and the same draws. Its W_gen and W_real columns hold
the two rates, and D their difference.

--exclude-generation-trials drops the listed trials' traversals from every arm, the comparison set unchanged. Both variants are
written, marked in the variant column.

--interaction-features adds the interaction features of human_similarity as further feature rows under the same draws: the scored
ones (INTERACTION_FEATURE_NAMES: the share of steps on the approach to the robot or the other person, and turning on such an approach)
and the breakdown (BREAKDOWN_FEATURE_NAMES: the same per agent, speed, the 3 s after an approach, and path efficiency). It also writes
pass_agreement.csv: how often the generated person passed the robot and the other person on the same side, and at a crossing in the
same order, as the real person of the traversal (pass_agreement).

The figure shows MAIN_FEATURES (FEATURE_NAMES and the scored INTERACTION_FEATURE_NAMES), whose rows are differences of W1 to the
comparison set. The contact row and the breakdown rows are in the table only.

Writes into --out: paired_similarity.csv (one row per variant, arm, site and feature or contact), resamples.csv (every resample's W_gen,
W_real, D and W_direct, for the arms with intervals), plan.json (per site the comparison trials and their draws, and per set of covered
generation trials its draws, as trial indices, which --plan reads back to reuse the comparison draws), run.json (arms, split, resamples,
seed, exclusions, features, code commit, trial lists), paired_similarity.png (MAIN_FEATURES), and with --interaction-features
pass_agreement.csv.
"""

import argparse
import json
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.stats import wasserstein_distance

from metrics.human_similarity import BREAKDOWN_FEATURE_NAMES, FEATURE_NAMES, INTERACTION_FEATURE_NAMES, OTHER_AGENTS
from preprocessing.bi3_derived import SITES
from traj_gen.analysis.analyze import INK, move_features, real_pool, style
from traj_gen.harness.episodes import ANALYSIS_DIR, RUN_CONFIG, TEST_TRIPS, load_trajectory
from traj_gen.run import load_run

# Generated paths are often exactly straight where real ones wobble slightly, so how angles under 10 deg are arranged is not scored,
# while the share under 10 deg still is.
TURNING_FLOOR_DEG = 10.0
POINT_DRAWS = 200     # random one-sample-per-traversal choices averaged for the point values of W_gen, W_direct and the contact rate
RESAMPLES = 1000      # default number of paired resamples
# With fewer generation trials, resampling trials hardly varies the traversals and participant pairs (with one it does nothing), so an
# interval would leave out the variation between traversals and between pairs. Such arms get point values only.
MIN_GENERATION_TRIALS = 5
CONTACT = "contact"
MAIN_FEATURES = (*FEATURE_NAMES, *INTERACTION_FEATURE_NAMES)  # the features the figure shows
PANELS_PER_ROW = 6  # figure panels per row, so that more features wrap onto further rows
ALL_TRIALS = "all generation trials"
UNITS = {"speed": "m/s", "turning_angle": "deg", "min_distance_robot": "m", "min_distance_human": "m",
         "approach_share": "share of steps", "turning_angle_approach": "deg", "path_efficiency": "ratio",
         **{f"approach_share_{a}": "share of steps" for a in OTHER_AGENTS},
         **{f"{q}_{phase}_{a}": unit for a in OTHER_AGENTS for phase in ("approach", "after") for q, unit in (("speed", "m/s"), ("turning_angle", "deg"))}}
PANELS = {**{f: f"{f.replace('_', ' ')} ({u})" for f, u in UNITS.items()},
          "approach_share": "approach to the robot or\nthe other person (share of steps)",
          "turning_angle_approach": "turning on the approach to the\nrobot or the other person (deg)", CONTACT: "contact rate"}
VERDICTS = {"feature": ("farther than real", "closer than real"), CONTACT: ("higher than real", "lower than real")}
NOT_DISTINGUISHABLE = "not distinguishable"
COUNTS = ["n_paired_traversals", "n_generation_trials", "n_comparison_trials", "n_comparison_moves", "n_left_out_not_ok", "n_left_out_goal_not_reached",
          "n_samples_without_move"]
VALUES = ["W_gen", "W_gen_lo", "W_gen_hi", "W_real", "W_real_lo", "W_real_hi", "D", "D_lo", "D_hi", "W_direct", "W_direct_lo", "W_direct_hi"]


def floored(record: dict) -> dict:
    """A copy of a trajectory_features record with turning angles below TURNING_FLOOR_DEG raised to it, in every turning feature."""
    return {**record, **{k: np.maximum(v, TURNING_FLOOR_DEG) for k, v in record.items() if k.startswith("turning_angle")}}


class ComparisonPile:
    """The values of one feature of the comparison moves, sorted, with the comparison trial of each value, so that a resampled pile is
    the same values weighted by how often their trial was drawn (no concatenation or sort per resample)."""

    def __init__(self, moves_by_trial: list[list[dict]], feature: str):
        values = [np.concatenate([m[feature] for m in moves] or [np.empty(0)]) for moves in moves_by_trial]
        trial = np.repeat(np.arange(len(values)), [len(v) for v in values])
        order = np.argsort(np.concatenate(values or [np.empty(0)]), kind="stable")
        self.values = np.concatenate(values or [np.empty(0)])[order]  # (M,) in the feature's units, ascending
        self.trial = trial[order]                                     # (M,) index of each value's comparison trial

    def cumulative(self, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(cumulative weight, cumulative weight x value), each (M+1,) starting at 0, for counts (n_trials,) of each trial in the pile."""
        weights = counts[self.trial]
        return np.concatenate(([0], np.cumsum(weights))), np.concatenate(([0.0], np.cumsum(weights * self.values)))


def w1_to_weighted(u: np.ndarray, v: np.ndarray, cum_w: np.ndarray, cum_wv: np.ndarray) -> float:
    """Exact W1 between the samples u (n,) and the weighted samples v (M,) ascending, with ComparisonPile.cumulative's integer weights.

    W1 is the integral of |F_u - F_v|. Between consecutive values of u, F_u is a constant k/n, and the integral of |k/n - F_v| splits
    at the first v where F_v exceeds k/n, with each side an integral of F_v, which the cumulative sums give in closed form. The cost is
    O(n log M) per call. Values of v with zero weight only add flat stretches of F_v and do not change the result. NaN when u is
    empty or the weights sum to 0.
    """
    total = cum_w[-1]
    if u.size == 0 or total == 0:
        return float("nan")
    u = np.sort(u)
    n = u.size
    edges = np.concatenate(([min(u[0], v[0])], u, [max(u[-1], v[-1])]))
    lo, hi = edges[:-1], edges[1:]
    k = np.arange(n + 1)
    level = k / n
    first_above = np.searchsorted(cum_w, k * total / n, side="right") - 1  # index into v of the first value where F_v > k/n, or M
    cross = np.clip(np.where(first_above < v.size, v[np.minimum(first_above, v.size - 1)], hi), lo, hi)

    def cdf_integral(x):
        """Integral of F_v from below every value up to x."""
        idx = np.searchsorted(v, x, side="right")
        return (cum_w[idx] * x - cum_wv[idx]) / total

    below, at, above = cdf_integral(lo), cdf_integral(cross), cdf_integral(hi)
    return float(np.sum(level * (cross - lo) - (at - below) + (above - at) - level * (hi - cross)))


def pile(records: list[dict], feature: str) -> np.ndarray:
    """All values of one feature of the records, concatenated."""
    return np.concatenate([r[feature] for r in records]) if records else np.empty(0)


def direct_w1(first: np.ndarray, second: np.ndarray) -> float:
    """W1 between two piles (scipy.stats.wasserstein_distance), NaN when either is empty."""
    return wasserstein_distance(first, second) if first.size and second.size else float("nan")


def interval(values: np.ndarray) -> tuple[float, float]:
    """2.5 and 97.5 percentiles over the resamples with a value (NaN when none has one)."""
    values = values[~np.isnan(values)]
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5])) if values.size else (float("nan"),) * 2


def verdict(lo: float, hi: float, feature: str) -> str:
    """The VERDICTS label for the interval (lo, hi) of D: above 0, below 0 or NOT_DISTINGUISHABLE, "no value" when it is NaN."""
    if np.isnan(lo) or np.isnan(hi):
        return "no value"
    above, below = VERDICTS[CONTACT if feature == CONTACT else "feature"]
    return above if lo > 0 else below if hi < 0 else NOT_DISTINGUISHABLE


def trial_set_seed(seed: int, trials) -> list[int]:
    """Seed of the generation draws of a set of generation trials: the run's seed and a checksum of the sorted trial names, so arms that
    cover the same trials get the same draws whatever the other arms are."""
    return [seed, zlib.crc32(",".join(sorted(trials)).encode())]


def comparison_draws(n_trials: int, n_resamples: int, seed: int) -> np.ndarray:
    """(n_resamples, n_trials) indices of the comparison trials drawn with replacement in each resample, from default_rng(seed)."""
    return np.random.default_rng(seed).integers(n_trials, size=(n_resamples, n_trials))


def generation_draws(trial_sizes: list[int], n_resamples: int, seed: list[int]) -> tuple[list, np.ndarray, list]:
    """The random numbers of one set of generation trials, from default_rng(seed) (trial_set_seed), in this order.

    Args:
        trial_sizes: per generation trial (sorted by name), the number of its real moves: one uniform number per real move of a drawn
            trial picks the sample of that traversal, so the numbers do not depend on which traversals an arm has.
        n_resamples: resamples to draw. None are drawn below MIN_GENERATION_TRIALS trials.
        seed: from trial_set_seed.

    Returns:
        (point uniforms, draws, resample uniforms). Point uniforms are POINT_DRAWS lists of one (size,) array per trial. Draws are the
        (n_resamples, n) trial indices, or (0, n) below MIN_GENERATION_TRIALS. Resample uniforms are n_resamples lists of one array per
        drawn trial.
    """
    rng = np.random.default_rng(seed)
    point = [[rng.random(size) for size in trial_sizes] for _ in range(POINT_DRAWS)]
    n = len(trial_sizes)
    if n < MIN_GENERATION_TRIALS:
        return point, np.empty((0, n), dtype=int), []
    draws, uniforms = np.empty((n_resamples, n), dtype=int), []
    for b in range(n_resamples):
        draws[b] = rng.integers(n, size=n)
        uniforms.append([rng.random(trial_sizes[i]) for i in draws[b]])
    return point, draws, uniforms


def picked(results: list, feature: str, k: int) -> np.ndarray:
    """The k-th value (0 W_gen, 1 W_real, 2 W_direct) of a feature, or of the contact row, in each draw's result of score_site."""
    return np.array([rates[k] if feature == CONTACT else d[feature][k] for d, rates in results], dtype=float)


def check_split(arm_trips: dict[str, set], trial_of: dict[str, str], comparison_trials: list[str]) -> None:
    """Raise ValueError when an arm has an episode (of any status) on a trip of a comparison trial. arm_trips: {arm: trip ids of all its
    episodes}, trial_of: {trip id: trial name}."""
    for arm, trips in arm_trips.items():
        overlap = sorted(t for t in trips if trial_of[t] in comparison_trials)
        if overlap:
            raise ValueError(f"arm {arm} has episodes on trips of comparison trials, e.g. {overlap[:3]}: the comparison set must stay unseen")


def score_site(generated: dict[str, dict[str, list[dict]]], real: dict[str, dict], real_contact: dict[str, bool], *, generation_trials: list[str],
               comparison_trials: list[str], comparison_resamples: np.ndarray, seed: int,
               features: tuple[str, ...] = FEATURE_NAMES) -> tuple[list[dict], dict, dict]:
    """The paired comparison of one site, for every arm.

    Args:
        generated: {arm: {trip id: records}}, the arm's paired traversals, each with the trajectory_features records (move_features) of
            its samples that have a move, at least one, each with a "contact" bool (the episode's contact_events > 0).
        real: {trip id: record}, the site's real moves (analyze.real_pool). Their "trial" is (site, trial name).
        real_contact: {trip id: bool}, the real contact of each traversal (the replay baseline's contact_events > 0).
        generation_trials, comparison_trials: the site's trial split (trial names). The comparison set is the real moves of the
            comparison trials, whatever the arms. Every traversal must be in a generation trial, and an arm may cover only some of them.
        comparison_resamples: (B, n comparison trials) indices of the comparison trials drawn in each resample (comparison_draws).
        seed: seed of the generation draws (trial_set_seed).
        features: the trajectory_features names to score: FEATURE_NAMES (the default), or those with INTERACTION_FEATURE_NAMES and
            BREAKDOWN_FEATURE_NAMES, which need records with the interaction features (move_features with the site).

    Returns:
        (rows, resamples, plan). rows has one row per arm and feature (features, then CONTACT) with "arm", "feature", the counts and
        VALUES columns, "n_resamples_valid" and "verdict". resamples is {(arm, feature): {"W_gen", "W_real", "D", "W_direct": (B,)
        arrays}} for the arms with intervals. plan is {"comparison_trials", "comparison_draws", "generation": [{"trials", "draws"}]}
        with the draws used.

    Raises:
        ValueError when a traversal has no real move, no real contact value or no generated move, or is not in a generation trial.
    """
    trial_of = {trip: record["trial"][1] for trip, record in real.items()}
    for arm, traversals in generated.items():
        for trip, samples in traversals.items():
            if trip not in real:
                raise ValueError(f"generation traversal {trip} of arm {arm} has no real move: the trip list should only hold trips with one")
            if trial_of[trip] not in generation_trials:
                raise ValueError(f"traversal {trip} of arm {arm} is in trial {trial_of[trip]}, which is not a generation trial of the split")
            if trip not in real_contact:
                raise ValueError(f"generation traversal {trip} of arm {arm} has no replay episode to give its real contact")
            if not samples:
                raise ValueError(f"traversal {trip} of arm {arm} has no generated move")
    n_resamples = len(comparison_resamples)
    trips_of = {g: sorted(t for t in real if trial_of[t] == g) for g in generation_trials}
    place = {t: i for trips in trips_of.values() for i, t in enumerate(trips)}  # traversal -> its uniform number in its trial's vector
    arms = {arm: {t: [floored(r) for r in samples] for t, samples in traversals.items()} for arm, traversals in generated.items()}
    by_trial = {arm: {g: [t for t in trips_of[g] if t in traversals] for g in generation_trials} for arm, traversals in arms.items()}
    real_moves = {t: floored(r) for t, r in real.items()}
    comparison_moves = [[real_moves[t] for t, g in trial_of.items() if g == c] for c in comparison_trials]
    comparison = {f: ComparisonPile(comparison_moves, f) for f in features}
    covered = {arm: tuple(sorted({trial_of[t] for t in traversals})) for arm, traversals in arms.items()}
    draws = {trials: generation_draws([len(trips_of[g]) for g in trials], n_resamples, trial_set_seed(seed, trials)) for trials in set(covered.values())}

    def distances(arm, occurrences, cumulative):
        """{feature: (W_gen, W_real, W_direct)} and (rate_gen, rate_real, NaN) for the arm's traversals in the trial occurrences
        [(trial name, its uniform numbers)], the sample of each picked by its uniform number."""
        chosen, real_side, contact = [], [], []
        for g, uniforms in occurrences:
            for t in by_trial[arm][g]:
                samples = arms[arm][t]
                chosen.append(samples[int(uniforms[place[t]] * len(samples))])
                real_side.append(real_moves[t])
                contact.append(real_contact[t])
        out = {}
        for f in features:
            g, r = pile(chosen, f), pile(real_side, f)
            out[f] = (w1_to_weighted(g, comparison[f].values, *cumulative[f]), w1_to_weighted(r, comparison[f].values, *cumulative[f]),
                      direct_w1(g, r))
        rates = (np.mean([c["contact"] for c in chosen]), np.mean(contact)) if chosen else (float("nan"),) * 2
        return out, (*rates, float("nan"))  # the contact rates take the W_gen and W_real places, and there is no direct value

    full = {f: comparison[f].cumulative(np.ones(len(comparison_trials), dtype=np.int64)) for f in features}
    point = {arm: [distances(arm, list(zip(covered[arm], uniforms)), full) for uniforms in draws[covered[arm]][0]] for arm in arms}
    resampled = {arm: [] for arm in arms if len(covered[arm]) >= MIN_GENERATION_TRIALS}
    for b in range(n_resamples):
        counts = np.bincount(comparison_resamples[b], minlength=len(comparison_trials))
        cumulative = {f: comparison[f].cumulative(counts) for f in features}
        for arm in resampled:
            _, trial_draws, uniforms = draws[covered[arm]]
            occurrences = [(covered[arm][i], u) for i, u in zip(trial_draws[b], uniforms[b])]
            resampled[arm].append(distances(arm, occurrences, cumulative))

    rows, resamples = [], {}
    for arm, traversals in arms.items():
        base = {"arm": arm, "n_paired_traversals": len(traversals), "n_generation_trials": len(covered[arm]),
                "n_comparison_trials": len(comparison_trials), "n_comparison_moves": sum(map(len, comparison_moves))}
        for f in [*features, CONTACT]:
            gen_point, real_point, direct_point = (picked(point[arm], f, k) for k in range(3))
            b = {name: picked(resampled[arm], f, k) for k, name in enumerate(("W_gen", "W_real", "W_direct"))} if arm in resampled else None
            # W_real is the same in every point draw, averaged as W_gen is so that identical piles give D = 0 exactly
            values = {"W_gen": np.mean(gen_point), "W_real": np.mean(real_point), "W_direct": np.mean(direct_point)}
            values["D"] = values["W_gen"] - values["W_real"]
            if b is None:
                valid, label = 0, f"too few generation trials ({len(covered[arm])})"
                values |= {f"{name}_{edge}": float("nan") for name in ("W_gen", "W_real", "D", "W_direct") for edge in ("lo", "hi")}
            else:
                b["D"] = b["W_gen"] - b["W_real"]
                resamples[(arm, f)] = b
                for name in ("W_gen", "W_real", "D", "W_direct"):
                    values[f"{name}_lo"], values[f"{name}_hi"] = interval(b[name])
                valid = int(np.sum(~np.isnan(b["D"])))
                label = verdict(values["D_lo"], values["D_hi"], f) if valid == n_resamples else f"only {valid} of {n_resamples} resamples valid"
            rows.append({**base, "feature": f, **{k: float(values[k]) for k in VALUES}, "n_resamples_valid": valid, "verdict": label})
    plan = {"comparison_trials": list(comparison_trials), "comparison_draws": np.asarray(comparison_resamples).tolist(),
            "generation": [{"trials": list(trials), "draws": draws[trials][1].tolist()} for trials in sorted(draws)]}
    return rows, resamples, plan


PASS_MEASURES = {"side": ("side", "left"), "crossing order": ("person_first", True)}  # measure: (pass_record key, value counted as positive)


def pass_agreement(generated: dict[str, dict[str, list[dict]]], real: dict[str, dict], *, n_resamples: int, seed: int) -> list[dict]:
    """Agreement of each arm's generated person with the real person of the same traversal on how they passed each agent, at one site.

    A traversal counts for an agent and a measure when the real person had an encounter with the agent, passed it, and the measure
    is defined for that pass (pass_record: the side always, the crossing order only at a crossing). Each generated sample that
    passed the agent with the measure defined is compared with the real pass, whether or not the generated person was itself on an
    approach: the real person's situation picks the traversal, and the generated person is read wherever it went by. A traversal's
    agreement is the share of such samples that agree, and the arm's agreement is the mean over its traversals. Chance agreement is
    p_real p_gen + (1 - p_real)(1 - p_gen), with p the share of positive values (left passes, or passing in front) over the same
    traversals, each traversal weighted once. The interval resamples, with replacement, the generation trials of the compared
    traversals of that agent and measure (often fewer than the arm covers, for the crossing order), from a generator seeded by the
    seed and the sorted trial names, and is left empty below MIN_GENERATION_TRIALS such trials.

    Args:
        generated: {arm: {trip id: records}} as for score_site, the records with "pass_robot" and "pass_human" (trajectory_features).
        real: {trip id: record}, the site's real moves; their "trial" is (site, trial name).
        n_resamples: resamples of the generation trials.
        seed: seed of the resampling.

    Returns:
        One row per arm, agent ("robot", "human") and measure (PASS_MEASURES) with "n_traversals", "n_samples" (compared samples),
        "n_samples_undefined" (samples on those traversals that did not pass the agent or whose measure is undefined),
        "agreement", "chance", "above_chance" (agreement - chance), "_lo" and "_hi" of agreement and above_chance, "real_share" and
        "generated_share".
    """
    trial_of = {t: r["trial"][1] for t, r in real.items()}
    rows = []
    for arm, traversals in generated.items():
        for agent in OTHER_AGENTS:
            for measure, (key, positive) in PASS_MEASURES.items():
                compared, undefined = {}, 0
                for t, samples in traversals.items():
                    real_pass = real[t][f"pass_{agent}"]
                    if not (real_pass["encounter"] and real_pass["passed"] and real_pass[key] is not None):
                        continue
                    values = [s[f"pass_{agent}"][key] == positive for s in samples if s[f"pass_{agent}"]["passed"] and s[f"pass_{agent}"][key] is not None]
                    undefined += len(samples) - len(values)
                    if values:
                        compared[t] = (real_pass[key] == positive, np.array(values, dtype=float))

                def summary(trips):
                    """(agreement, chance) over the traversals trips, repeats allowed."""
                    if not trips:
                        return float("nan"), float("nan")
                    agree = np.mean([np.mean(compared[t][1] == compared[t][0]) for t in trips])
                    p_real, p_gen = np.mean([compared[t][0] for t in trips]), np.mean([compared[t][1].mean() for t in trips])
                    return float(agree), float(p_real * p_gen + (1 - p_real) * (1 - p_gen))

                agreement, chance = summary(list(compared))
                row = {"arm": arm, "agent": agent, "measure": measure, "n_traversals": len(compared), "n_samples": int(sum(len(v) for _, v in compared.values())),
                       "n_samples_undefined": undefined, "agreement": agreement, "chance": chance, "above_chance": agreement - chance,
                       "real_share": float(np.mean([r for r, _ in compared.values()])) if compared else float("nan"),
                       "generated_share": float(np.mean([v.mean() for _, v in compared.values()])) if compared else float("nan")}
                trials = sorted({trial_of[t] for t in compared})
                by_trial = {g: [t for t in compared if trial_of[t] == g] for g in trials}
                agree_b, above_b = np.full(n_resamples, np.nan), np.full(n_resamples, np.nan)
                if len(trials) >= MIN_GENERATION_TRIALS:
                    rng = np.random.default_rng(trial_set_seed(seed, trials))
                    for b in range(n_resamples):
                        a, c = summary([t for i in rng.integers(len(trials), size=len(trials)) for t in by_trial[trials[i]]])
                        agree_b[b], above_b[b] = a, a - c
                row["agreement_lo"], row["agreement_hi"] = interval(agree_b)
                row["above_chance_lo"], row["above_chance_hi"] = interval(above_b)
                rows.append(row)
    return rows


def arm_episodes(specs: list[dict]) -> pd.DataFrame:
    """The person episodes of one arm from its run folders' analysis/episodes.csv, with a "run" column (Path). specs: [{"run", "experiment",
    "framing", "thinking"}], framing and thinking None for a baseline. Raises ValueError when a spec matches no person episode or a
    (trip, sample) appears twice."""
    parts = []
    for spec in specs:
        run = Path(spec["run"])
        eps = pd.read_csv(run / ANALYSIS_DIR / "episodes.csv")
        eps = eps[(eps.kind == "human") & (eps.experiment == spec["experiment"]) & (eps.framing == (spec["framing"] or "-"))
                  & (eps.thinking == (spec["thinking"] or "-"))]
        if eps.empty:
            raise ValueError(f"arm spec {spec} matches no person episode in {run / ANALYSIS_DIR / 'episodes.csv'}")
        parts.append(eps.assign(run=run))
    eps = pd.concat(parts, ignore_index=True)
    twice = eps[eps.duplicated(["trip", "sample"], keep=False)]
    if not twice.empty:
        raise ValueError(f"(trip, sample) present more than once in the arm's run folders: {sorted(set(zip(twice.trip, twice.sample)))[:5]}")
    return eps


def replay_contact(runs: list[Path]) -> dict[str, bool]:
    """{trip id: contact_events > 0} of the replay baseline in the run folders. Raises ValueError when two folders disagree on a trip."""
    contact = {}
    for run in runs:
        eps = pd.read_csv(run / ANALYSIS_DIR / "episodes.csv")
        for r in eps[(eps.kind == "human") & (eps.experiment == "replay")].itertuples():
            value = bool(r.contact_events > 0)
            if contact.setdefault(r.trip, value) != value:
                raise ValueError(f"replay episodes of trip {r.trip} disagree on contact across the run folders {runs}")
    return contact


def left_out(eps: pd.DataFrame) -> pd.DataFrame:
    """Per site, the counts of traversals left out of the arm because no sample has a move, by reason (not ok: no sample is ok,
    goal not reached: a sample is ok but none reached its goal), and the samples without a move, over every traversal."""
    has_move = (eps.status == "ok") & eps.move_end_index.notna()
    per_trip = eps.assign(ok=eps.status == "ok", move=has_move).groupby(["site", "trip"])[["ok", "move"]].any()
    per_trip["not_ok"] = ~per_trip.ok
    per_trip["goal_not_reached"] = per_trip.ok & ~per_trip.move
    counts = per_trip.groupby("site")[["not_ok", "goal_not_reached"]].sum()
    counts["samples_without_move"] = (~has_move).groupby(eps.site).sum()
    return counts.rename(columns=lambda c: f"n_{'' if c == 'samples_without_move' else 'left_out_'}{c}").astype(int)


def generated_moves(eps: pd.DataFrame, trips: dict, sites: dict | None = None) -> dict[str, dict[str, list[dict]]]:
    """{site: {trip id: records}}: move_features of every episode with a move, plus its "contact" (contact_events > 0). With the site
    frames (site_frames.json), the records also have the interaction features."""
    moves = {}
    for r in eps[(eps.status == "ok") & eps.move_end_index.notna()].itertuples():
        site = None if sites is None else sites[r.site]
        record = move_features(trips[r.trip], load_trajectory(r.run / r.folder)[1], int(r.move_end_index), site)
        moves.setdefault(r.site, {}).setdefault(r.trip, []).append({**record, "contact": bool(r.contact_events > 0)})
    return moves


def figure(table: pd.DataFrame, path: Path) -> None:
    """One panel per feature of MAIN_FEATURES in the table, a row per site (wrapped onto further rows past PANELS_PER_ROW panels), a
    marker per arm at D with its 95% resampling interval (none for an arm with too few generation trials). With an exclusion variant,
    its markers are hollow and drawn just below. The contact and breakdown rows are left out: contact is a difference of rates on the
    same traversals, not of W1 to the comparison set."""
    arms = list(dict.fromkeys(table.arm))
    sites = list(dict.fromkeys(table.site))
    variants = list(dict.fromkeys(table.variant))
    features = [f for f in dict.fromkeys(table.feature) if f in MAIN_FEATURES]
    columns = min(len(features), PANELS_PER_ROW)
    rows_per_site = -(-len(features) // columns)
    fig = Figure(figsize=(3.0 * columns, 0.8 + (0.4 * len(arms) + 0.6) * len(sites) * rows_per_site), dpi=150, layout="constrained")
    grid = fig.subplots(len(sites) * rows_per_site, columns, sharey=True, sharex="col" if rows_per_site == 1 else False, squeeze=False)
    for ax in grid.ravel():
        ax.set_visible(False)
    for s, site in enumerate(sites):
        for k, f in enumerate(features):
            ax = grid[s * rows_per_site + k // columns][k % columns]
            ax.set_visible(True)
            ax.axvline(0, color=INK, lw=1)
            for v, variant in enumerate(variants):
                for a, arm in enumerate(arms):
                    row = table[(table.site == site) & (table.variant == variant) & (table.arm == arm) & (table.feature == f)]
                    if row.empty:
                        continue
                    row, y = row.iloc[0], a + 0.2 * v
                    ax.plot([row.D_lo, row.D_hi], [y, y], color=INK, lw=1.5)
                    ax.plot(row.D, y, "o", ms=6, color=INK, mfc=INK if v == 0 else "white", mew=1.5)
            ax.set_yticks(range(len(arms)), arms)
            ax.tick_params(labelbottom=True)
            style(ax, f"generated W1 minus real W1\nto the comparison set ({UNITS[f]})")
            ax.set_title(f"{site}: {PANELS[f]}", loc="left", fontsize=10, color=INK)
    grid[0][0].set_ylim(len(arms) - 0.5, -0.5)
    if len(variants) > 1:
        handles = [Line2D([], [], marker="o", ls="", ms=7, color=INK, mfc=INK if v == 0 else "white", label=name) for v, name in enumerate(variants)]
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=9, frameon=False)
    fig.suptitle("Difference to the real people in the same situations, with 95% paired-resampling interval", fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--arms", type=Path, required=True, help="JSON: arm name -> [{run, experiment, framing, thinking}]")
    parser.add_argument("--split", type=Path, required=True, help="JSON trial split: sites -> site -> generation_trials, comparison_trials")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plan", type=Path, help="plan.json of an earlier output: reuse its comparison draws (and their number of resamples)")
    parser.add_argument("--exclude-generation-trials", default="", help="comma-separated trial names, e.g. laas18,um13")
    parser.add_argument("--interaction-features", action="store_true",
                        help="also score INTERACTION_FEATURE_NAMES and BREAKDOWN_FEATURE_NAMES and write pass_agreement.csv (passing side and "
                             "crossing order against the real person)")
    args = parser.parse_args()
    arms = json.loads(args.arms.read_text())
    split = json.loads(args.split.read_text())["sites"]
    earlier = json.loads(args.plan.read_text())["sites"] if args.plan else {}
    excluded = frozenset(t for t in args.exclude_generation_trials.split(",") if t)
    runs = list(dict.fromkeys(Path(spec["run"]) for specs in arms.values() for spec in specs))
    trips_dirs = {json.loads((run / RUN_CONFIG).read_text())["trips_dir"] for run in runs}
    if len(trips_dirs) != 1:
        raise ValueError(f"the run folders use different trips folders {sorted(trips_dirs)}: their real moves would differ")
    _, _, trips, sites = load_run(runs[0], runs[0] / TEST_TRIPS)
    pool, _ = real_pool(trips, sites)
    episodes = {arm: arm_episodes(specs) for arm, specs in arms.items()}
    for arm, eps in episodes.items():
        if not set(eps.trip) <= set(trips):
            raise ValueError(f"arm {arm} has episodes of trips not in the trips folder {trips_dirs}")
    trial_of = {t: trips[t]["trial"] for t in trips}
    check_split({arm: set(eps.trip) for arm, eps in episodes.items()}, trial_of, [c for s in split.values() for c in s["comparison_trials"]])
    moves = {arm: generated_moves(eps, trips, sites) for arm, eps in episodes.items()}
    contact = {arm: replay_contact(list(dict.fromkeys(Path(spec["run"]) for spec in specs))) for arm, specs in arms.items()}
    variants = {ALL_TRIALS: frozenset()} | ({f"excluding {', '.join(sorted(excluded))}": excluded} if excluded else {})
    features = (*MAIN_FEATURES, *BREAKDOWN_FEATURE_NAMES) if args.interaction_features else FEATURE_NAMES
    rows, resample_rows, pass_rows, plan = [], [], [], {"seed": args.seed, "resamples": None, "sites": {}}
    for variant, dropped in variants.items():
        counts = {arm: left_out(eps[~eps.trip.map(trial_of).isin(dropped)]) for arm, eps in episodes.items()}
        for site in SITES:
            generated = {arm: {t: samples for t, samples in moves[arm].get(site, {}).items() if trial_of[t] not in dropped} for arm in arms}
            if not any(generated.values()):
                print(f"{variant}, {site}: no paired traversal, no rows")
                continue
            real_contact = {}
            for arm in arms:
                for t in generated[arm]:
                    if t not in contact[arm]:
                        raise ValueError(f"paired traversal {t} of arm {arm} has no replay episode in the arm's run folders")
                    if real_contact.setdefault(t, contact[arm][t]) != contact[arm][t]:
                        raise ValueError(f"the replay episodes of traversal {t} disagree on contact between arms' run folders")
            comparison_trials = split[site]["comparison_trials"]
            if site in earlier:
                if earlier[site]["comparison_trials"] != comparison_trials:
                    raise ValueError(f"{args.plan} drew the comparison trials {earlier[site]['comparison_trials']} at {site}, the split has {comparison_trials}")
                drawn = np.array(earlier[site]["comparison_draws"], dtype=int)
            else:
                drawn = comparison_draws(len(comparison_trials), args.resamples, args.seed)
            site_rows, resamples, site_plan = score_site(generated, pool[site], real_contact, generation_trials=split[site]["generation_trials"],
                                                         comparison_trials=comparison_trials, comparison_resamples=drawn, seed=args.seed,
                                                         features=features)
            if args.interaction_features:
                pass_rows += [{"variant": variant, "site": site, **r} for r in pass_agreement(generated, pool[site], n_resamples=len(drawn), seed=args.seed)]
            plan["resamples"] = len(drawn)
            plan["sites"].setdefault(site, {"comparison_trials": site_plan["comparison_trials"], "comparison_draws": site_plan["comparison_draws"],
                                            "generation": []})
            known = {tuple(g["trials"]) for g in plan["sites"][site]["generation"]}
            plan["sites"][site]["generation"] += [g for g in site_plan["generation"] if tuple(g["trials"]) not in known]
            for row in site_rows:
                left = counts[row["arm"]].loc[site] if site in counts[row["arm"]].index else pd.Series(0, index=counts[row["arm"]].columns)
                rows.append({"variant": variant, "site": site, **row, **left.to_dict()})
            for (arm, f), b in resamples.items():
                resample_rows.append(pd.DataFrame({"variant": variant, "arm": arm, "site": site, "feature": f, "resample": np.arange(len(drawn)), **b}))
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)[["variant", "arm", "site", "feature", *COUNTS, *VALUES, "n_resamples_valid", "verdict"]]
    table.to_csv(args.out / "paired_similarity.csv", index=False)
    if resample_rows:
        pd.concat(resample_rows).to_csv(args.out / "resamples.csv", index=False)
    if pass_rows:
        pd.DataFrame(pass_rows).to_csv(args.out / "pass_agreement.csv", index=False)
    (args.out / "plan.json").write_text(json.dumps(plan) + "\n")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip())
    (args.out / "run.json").write_text(json.dumps({"arms": arms, "split": str(args.split), "plan_reused": str(args.plan) if args.plan else None,
                                                   "resamples": plan["resamples"], "seed": args.seed, "point_draws": POINT_DRAWS,
                                                   "min_generation_trials": MIN_GENERATION_TRIALS, "turning_floor_deg": TURNING_FLOOR_DEG,
                                                   "features": list(features),
                                                   "exclude_generation_trials": sorted(excluded), "git_commit": commit, "uncommitted_changes": dirty,
                                                   "trials": {site: {k: split[site][k] for k in ("generation_trials", "comparison_trials")} for site in split}},
                                                  indent=2) + "\n")
    figure(table, args.out / "paired_similarity.png")
    print(f"{len(table)} rows -> {args.out}")


if __name__ == "__main__":
    main()
