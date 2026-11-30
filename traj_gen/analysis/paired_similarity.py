"""Paired feature similarity: is a generated person as close to human walking in general as the real people were in the same situations?

An arm is one generation method (an experiment, framing and thinking mode, or a baseline), possibly spread over several run folders whose
episodes are pooled. Its generation traversals are the trips it generated on. The generation trials are the trials (participant pairs) those
traversals come from, over all arms of the analysis. Per site, the comparison set is the real moves (analyze.real_pool) of the site's trials
that contain no generation traversal of any arm.

Per arm, site and feature (human_similarity.trajectory_features), two W1 distances to the same comparison set are compared: W_gen, of the
arm's generated moves on its paired traversals, and W_real, of the real moves on the same traversals. D = W_gen - W_real. D near 0 means the
generated person is as close to people in general as the real person was in the same situations. W_direct, the W1 of the generated moves
to the real moves of the same traversals, is reported alongside. A move's values are pooled into a pile per feature (all values of all
moves) and W1 is scipy.stats.wasserstein_distance between piles, as in feature_distances.

A paired traversal is a generation traversal with at least one generated move (an ok episode that reaches its goal, move_end_index). A
generation traversal without a real move is an error: the trip lists are built by the selector, which requires one. Where an arm has
several samples on a traversal, each draw takes one of the samples that have a move, at random.

Point values use all data: W_real once, and W_gen and W_direct as the mean over POINT_DRAWS random choices of one sample per traversal.
The intervals come from a paired resampling of trials: in each resample the comparison trials and the generation trials are drawn with
replacement (as many as there are of each), the same draws for every arm and feature. A drawn comparison trial adds all its moves to
the comparison pile and a drawn generation trial adds all the arm's traversals in it, each repeated as often as the trial is drawn, to
both the generated and the real pile. The sample chosen for a traversal occurrence comes from one uniform number per occurrence, shared
by the arms (each maps it onto its own samples), so arms with the same moves get the same piles. D_lo and D_hi are the 2.5 and 97.5
percentiles of D over the resamples.

The contact row compares the episode contact rate (contact_events > 0) of the chosen samples with the real rate on the same traversals,
taken from the replay baseline of the arm's run folders, under the same point rule and the same draws. Its W_gen and W_real columns hold
the two rates, and D their difference.

--exclude-generation-trials drops the listed trials' traversals from every arm, keeping the comparison set of all generation trials. Both
variants are written, marked in the variant column.

Writes into --out: paired_similarity.csv (one row per variant, arm, site and feature or contact), resamples.csv (every resample's W_gen,
W_real, D and W_direct), run.json (arms, resamples, seed, exclusions, code commit, trial lists per site) and paired_similarity.png.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.stats import wasserstein_distance

from metrics.human_similarity import FEATURE_NAMES
from preprocessing.bi3_derived import SITES
from traj_gen.analysis.analyze import INK, move_features, real_pool, style
from traj_gen.harness.episodes import ANALYSIS_DIR, RUN_CONFIG, TEST_TRIPS, load_trajectory
from traj_gen.run import load_run

# Generated paths are often exactly straight where real ones wobble slightly, so how angles under 10 deg are arranged is not scored,
# while the share under 10 deg still is.
TURNING_FLOOR_DEG = 10.0
POINT_DRAWS = 200     # random one-sample-per-traversal choices averaged for the point values of W_gen, W_direct and the contact rate
RESAMPLES = 1000      # default number of paired resamples
CONTACT = "contact"
ALL_TRIALS = "all generation trials"
UNITS = {"speed": "m/s", "turning_angle": "deg", "min_distance_robot": "m", "min_distance_human": "m"}
PANELS = {**{f: f"{f.replace('_', ' ')} ({u})" for f, u in UNITS.items()}, CONTACT: "contact rate"}
VERDICTS = {"feature": ("farther than real", "closer than real"), CONTACT: ("higher than real", "lower than real")}
NOT_DISTINGUISHABLE = "not distinguishable"
COUNTS = ["n_paired_traversals", "n_generation_trials", "n_comparison_trials", "n_left_out_not_ok", "n_left_out_goal_not_reached",
          "n_samples_without_move"]
VALUES = ["W_gen", "W_gen_lo", "W_gen_hi", "W_real", "W_real_lo", "W_real_hi", "D", "D_lo", "D_hi", "W_direct", "W_direct_lo", "W_direct_hi"]


def floored(record: dict) -> dict:
    """A copy of a trajectory_features record with turning angles below TURNING_FLOOR_DEG raised to it."""
    return {**record, "turning_angle": np.maximum(record["turning_angle"], TURNING_FLOOR_DEG)}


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
    return wasserstein_distance(first, second) if first.size and second.size else float("nan")


def interval(values: np.ndarray) -> tuple[float, float]:
    """2.5 and 97.5 percentiles over the resamples with a value (NaN when none has one)."""
    values = values[~np.isnan(values)]
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5])) if values.size else (float("nan"),) * 2


def verdict(lo: float, hi: float, feature: str) -> str:
    if np.isnan(lo) or np.isnan(hi):
        return "no value"
    above, below = VERDICTS[CONTACT if feature == CONTACT else "feature"]
    return above if lo > 0 else below if hi < 0 else NOT_DISTINGUISHABLE


def score_site(generated: dict[str, dict[str, list[dict]]], real: dict[str, dict], real_contact: dict[str, bool], *, n_resamples: int,
               seed: int, excluded: frozenset = frozenset()) -> tuple[list[dict], dict, dict]:
    """The paired comparison of one site, for every arm.

    Args:
        generated: {arm: {trip id: records}}, the arm's paired traversals, each with the trajectory_features records (move_features) of
            its samples that have a move, at least one, each with a "contact" bool (the episode's contact_events > 0).
        real: {trip id: record}, the site's real moves (analyze.real_pool). Their "trial" is (site, trial name).
        real_contact: {trip id: bool}, the real contact of each traversal (the replay baseline's contact_events > 0).
        n_resamples: paired resamples of the trials.
        seed: seed of numpy's default_rng, which makes every random choice of the site.
        excluded: trial names dropped from the generation side only: their traversals leave every arm, the comparison set is unchanged.

    Returns:
        (rows, resamples, trials): one row per arm and feature (FEATURE_NAMES, then CONTACT) with "arm", "feature", the counts and VALUES
        columns and "verdict"; {(arm, feature): {"W_gen", "W_real", "D", "W_direct": (n_resamples,) arrays}}; and the trial names
        {"generation": [...], "comparison": [...]} drawn from. No rows when the exclusion leaves no generation trial.

    Raises:
        ValueError when a traversal has no real move or no real contact value, or an arm lists a traversal without a generated move.
    """
    for arm, traversals in generated.items():
        for trip, samples in traversals.items():
            if trip not in real:
                raise ValueError(f"generation traversal {trip} of arm {arm} has no real move: the trip list should only hold trips with one")
            if trip not in real_contact:
                raise ValueError(f"generation traversal {trip} of arm {arm} has no replay episode to give its real contact")
            if not samples:
                raise ValueError(f"traversal {trip} of arm {arm} has no generated move")
    trial_of = {trip: record["trial"][1] for trip, record in real.items()}
    all_generation = {trial_of[t] for traversals in generated.values() for t in traversals}
    comparison_trials = sorted(set(trial_of.values()) - all_generation)
    generation_trials = sorted(all_generation - set(excluded))
    if not generation_trials:
        return [], {}, {"generation": [], "comparison": comparison_trials}
    arms = {arm: {t: [floored(r) for r in samples] for t, samples in sorted(traversals.items()) if trial_of[t] not in excluded}
            for arm, traversals in generated.items()}
    real_moves = {t: floored(r) for t, r in real.items()}
    union = [sorted({t for traversals in arms.values() for t in traversals if trial_of[t] == g}) for g in generation_trials]
    position = {t: (g, i) for g, trips in enumerate(union) for i, t in enumerate(trips)}  # traversal -> (generation trial, place in it)
    by_trial = [[real_moves[t] for t, g in trial_of.items() if g == c] for c in comparison_trials]
    comparison = {f: ComparisonPile(by_trial, f) for f in FEATURE_NAMES}
    rng = np.random.default_rng(seed)

    def piles(arm, occurrences, uniforms):
        """Generated records (one sample each) and real records of the arm's traversal occurrences [(generation trial, its draw slot)],
        the sample picked by the slot's uniform number for the traversal."""
        chosen, real_side = [], []
        for g, slot in occurrences:
            for i, t in enumerate(union[g]):
                if t in arms[arm]:
                    samples = arms[arm][t]
                    chosen.append(samples[int(uniforms[slot][i] * len(samples))])
                    real_side.append(real_moves[t])
        return chosen, real_side

    def distances(arm, occurrences, uniforms, cumulative):
        """{feature: (W_gen, W_real, W_direct)} and (rate_gen, rate_real) of one choice of piles."""
        chosen, real_side = piles(arm, occurrences, uniforms)
        out = {}
        for f in FEATURE_NAMES:
            g, r = pile(chosen, f), pile(real_side, f)
            out[f] = (w1_to_weighted(g, comparison[f].values, *cumulative[f]), w1_to_weighted(r, comparison[f].values, *cumulative[f]),
                      direct_w1(g, r))
        trips = [t for gg, _ in occurrences for t in union[gg] if t in arms[arm]]
        rates = (np.mean([c["contact"] for c in chosen]), np.mean([real_contact[t] for t in trips])) if trips else (float("nan"),) * 2
        return out, rates

    everything = [(g, g) for g in range(len(generation_trials))]
    full = {f: comparison[f].cumulative(np.ones(len(comparison_trials), dtype=np.int64)) for f in FEATURE_NAMES}
    point = {arm: [] for arm in arms}
    for _ in range(POINT_DRAWS):
        uniforms = [rng.random(len(trips)) for trips in union]
        for arm in arms:
            point[arm].append(distances(arm, everything, uniforms, full))
    draws = {arm: [] for arm in arms}
    for _ in range(n_resamples):
        counts = np.bincount(rng.integers(len(comparison_trials), size=len(comparison_trials)), minlength=len(comparison_trials))
        drawn = rng.integers(len(generation_trials), size=len(generation_trials))
        uniforms = [rng.random(len(union[g])) for g in drawn]
        cumulative = {f: comparison[f].cumulative(counts) for f in FEATURE_NAMES}
        occurrences = [(int(g), slot) for slot, g in enumerate(drawn)]
        for arm in arms:
            draws[arm].append(distances(arm, occurrences, uniforms, cumulative))

    rows, resamples = [], {}
    for arm, traversals in arms.items():
        base = {"arm": arm, "n_paired_traversals": len(traversals), "n_generation_trials": len({trial_of[t] for t in traversals}),
                "n_comparison_trials": len(comparison_trials)}
        for f in [*FEATURE_NAMES, CONTACT]:
            if f == CONTACT:  # the rates take the W_gen and W_real places, and there is no direct value
                w_gen_point = float(np.mean([rates[0] for _, rates in point[arm]]))
                w_real_point = float(np.mean([rates[1] for _, rates in point[arm]]))  # the same in every draw, averaged as W_gen is
                w_direct_point = float("nan")
                b = {"W_gen": np.array([rates[0] for _, rates in draws[arm]]), "W_real": np.array([rates[1] for _, rates in draws[arm]]),
                     "W_direct": np.full(n_resamples, np.nan)}
            else:
                w_gen_point = float(np.mean([d[f][0] for d, _ in point[arm]]))
                w_real_point = float(np.mean([d[f][1] for d, _ in point[arm]]))  # the same in every draw, averaged as W_gen is
                w_direct_point = float(np.mean([d[f][2] for d, _ in point[arm]]))
                b = {name: np.array([d[f][k] for d, _ in draws[arm]]) for k, name in enumerate(("W_gen", "W_real", "W_direct"))}
            b["D"] = b["W_gen"] - b["W_real"]
            resamples[(arm, f)] = b
            values = {"W_gen": w_gen_point, "W_real": w_real_point, "D": w_gen_point - w_real_point, "W_direct": w_direct_point}
            for name in ("W_gen", "W_real", "D", "W_direct"):
                values[f"{name}_lo"], values[f"{name}_hi"] = interval(b[name])
            rows.append({**base, "feature": f, **{k: values[k] for k in VALUES}, "verdict": verdict(values["D_lo"], values["D_hi"], f)})
    return rows, resamples, {"generation": generation_trials, "comparison": comparison_trials}


def arm_episodes(specs: list[dict]) -> pd.DataFrame:
    """The person episodes of one arm from its run folders' analysis/episodes.csv, with a "run" column (Path). specs: [{"run", "experiment",
    "framing", "thinking"}], framing and thinking None for a baseline. Raises ValueError when a (trip, sample) appears twice."""
    parts = []
    for spec in specs:
        run = Path(spec["run"])
        eps = pd.read_csv(run / ANALYSIS_DIR / "episodes.csv")
        eps = eps[(eps.kind == "human") & (eps.experiment == spec["experiment"]) & (eps.framing == (spec["framing"] or "-"))
                  & (eps.thinking == (spec["thinking"] or "-"))]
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
    """Per site, the counts of traversals left out of the arm because no sample has a move, by reason (no ok sample: not ok; an ok
    sample but none reached its goal: goal not reached), and the samples without a move, over every traversal."""
    has_move = (eps.status == "ok") & eps.move_end_index.notna()
    per_trip = eps.assign(ok=eps.status == "ok", move=has_move).groupby(["site", "trip"])[["ok", "move"]].any()
    per_trip["not_ok"] = ~per_trip.ok
    per_trip["goal_not_reached"] = per_trip.ok & ~per_trip.move
    counts = per_trip.groupby("site")[["not_ok", "goal_not_reached"]].sum()
    counts["samples_without_move"] = (~has_move).groupby(eps.site).sum()
    return counts.rename(columns=lambda c: f"n_{'' if c == 'samples_without_move' else 'left_out_'}{c}").astype(int)


def generated_moves(eps: pd.DataFrame, trips: dict) -> dict[str, dict[str, list[dict]]]:
    """{site: {trip id: records}}: move_features of every episode with a move, plus its "contact" (contact_events > 0)."""
    moves = {}
    for r in eps[(eps.status == "ok") & eps.move_end_index.notna()].itertuples():
        record = move_features(trips[r.trip], load_trajectory(r.run / r.folder)[1], int(r.move_end_index))
        moves.setdefault(r.site, {}).setdefault(r.trip, []).append({**record, "contact": bool(r.contact_events > 0)})
    return moves


def figure(table: pd.DataFrame, path: Path) -> None:
    """One panel per feature and contact, a row per site, a marker per arm at D with its 95% resampling interval. With an exclusion
    variant, its markers are hollow and drawn just below."""
    arms = list(dict.fromkeys(table.arm))
    sites = list(dict.fromkeys(table.site))
    variants = list(dict.fromkeys(table.variant))
    features = [*FEATURE_NAMES, CONTACT]
    fig = Figure(figsize=(3.0 * len(features), 0.8 + (0.4 * len(arms) + 0.6) * len(sites)), dpi=150, layout="constrained")
    grid = fig.subplots(len(sites), len(features), sharey=True, sharex="col", squeeze=False)
    for s, site in enumerate(sites):
        for ax, f in zip(grid[s], features):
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
            difference = "generated minus real rate" if f == CONTACT else "generated W1 minus real W1\nto the comparison set"
            style(ax, f"{difference} ({UNITS[f]})" if f in UNITS else difference)
            ax.set_title(f"{site}: {PANELS[f]}", loc="left", fontsize=10, color=INK)
        grid[s][0].set_ylim(len(arms) - 0.5, -0.5)
    if len(variants) > 1:
        handles = [Line2D([], [], marker="o", ls="", ms=7, color=INK, mfc=INK if v == 0 else "white", label=name) for v, name in enumerate(variants)]
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=9, frameon=False)
    fig.suptitle("Difference to the real people in the same situations, with 95% paired-resampling interval", fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--arms", type=Path, required=True, help="JSON: arm name -> [{run, experiment, framing, thinking}]")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude-generation-trials", default="", help="comma-separated trial names, e.g. laas18,um13")
    args = parser.parse_args()
    arms = json.loads(args.arms.read_text())
    excluded = frozenset(t for t in args.exclude_generation_trials.split(",") if t)
    runs = list(dict.fromkeys(Path(spec["run"]) for specs in arms.values() for spec in specs))
    trips_dirs = {json.loads((run / RUN_CONFIG).read_text())["trips_dir"] for run in runs}
    if len(trips_dirs) != 1:
        raise ValueError(f"the run folders use different trips folders {sorted(trips_dirs)}: their real moves would differ")
    _, _, trips, sites = load_run(runs[0], runs[0] / TEST_TRIPS)
    pool, _ = real_pool(trips, sites)
    episodes = {arm: arm_episodes(specs) for arm, specs in arms.items()}
    for arm, eps in episodes.items():
        if eps.empty or not set(eps.trip) <= set(trips):
            raise ValueError(f"arm {arm}: no person episodes, or episodes of trips not in the trips folder {trips_dirs}")
    moves = {arm: generated_moves(eps, trips) for arm, eps in episodes.items()}
    contact = {arm: replay_contact(list(dict.fromkeys(Path(spec["run"]) for spec in specs))) for arm, specs in arms.items()}
    variants = {ALL_TRIALS: frozenset()} | ({f"excluding {', '.join(sorted(excluded))}": excluded} if excluded else {})
    rows, resample_rows, trial_lists = [], [], {}
    for variant, dropped in variants.items():
        counts = {arm: left_out(eps[~eps.trip.map(lambda t: trips[t]["trial"]).isin(dropped)]) for arm, eps in episodes.items()}
        for site in SITES:
            generated = {arm: moves[arm].get(site, {}) for arm in arms}
            if not any(generated.values()):
                continue
            real_contact = {}
            for arm in arms:
                for t in generated[arm]:
                    if t not in contact[arm]:
                        raise ValueError(f"paired traversal {t} of arm {arm} has no replay episode in the arm's run folders")
                    if real_contact.setdefault(t, contact[arm][t]) != contact[arm][t]:
                        raise ValueError(f"the replay episodes of traversal {t} disagree on contact between arms' run folders")
            site_rows, resamples, trials = score_site(generated, pool[site], real_contact, n_resamples=args.resamples, seed=args.seed, excluded=dropped)
            if not trials["generation"]:
                print(f"{variant}, {site}: no generation trial left, no rows")
                continue
            trial_lists.setdefault(variant, {})[site] = trials
            for row in site_rows:
                left = counts[row["arm"]].loc[site] if site in counts[row["arm"]].index else pd.Series(0, index=counts[row["arm"]].columns)
                rows.append({"variant": variant, "site": site, **row, **left.to_dict()})
            for (arm, f), b in resamples.items():
                resample_rows.append(pd.DataFrame({"variant": variant, "arm": arm, "site": site, "feature": f, "resample": np.arange(args.resamples), **b}))
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)[["variant", "arm", "site", "feature", *COUNTS, *VALUES, "verdict"]]
    table.to_csv(args.out / "paired_similarity.csv", index=False)
    pd.concat(resample_rows).to_csv(args.out / "resamples.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip())
    (args.out / "run.json").write_text(json.dumps({"arms": arms, "resamples": args.resamples, "seed": args.seed, "point_draws": POINT_DRAWS,
                                                   "turning_floor_deg": TURNING_FLOOR_DEG, "exclude_generation_trials": sorted(excluded),
                                                   "git_commit": commit, "uncommitted_changes": dirty, "trials": trial_lists}, indent=2) + "\n")
    figure(table, args.out / "paired_similarity.png")
    print(f"{len(table)} rows -> {args.out}")


if __name__ == "__main__":
    main()
