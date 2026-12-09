"""Similarity of human trajectories to real human moves, compared feature by feature.

A trajectory is one goal-to-goal move of one person, sampled every STEP_S seconds: from leaving the start
station's visit radius to entering the goal station's. Generated and real trajectories must be cut by that
same rule before their features are compared, so that both sets describe the same segment of a move.

The features are speed per step, the absolute turning angle between consecutive 0.8 s displacements, the trajectory's
minimum distance to the robot, and its minimum distance to the other person. Speed and the minimum distance between
people are human-motion metrics of THOR (Rudenko et al., RA-L 2020, Sec. IV-B) and of the Bi3 paper (Sec. VI). The
turning angle uses the three points of THOR's curvature (first, middle and last of a segment) but keeps the angle over a
fixed window, a discrete turning rate, instead of dividing by the distance between the points. The distance to the robot
applies the minimum distance to the robot. Distances are between body centres.

The interaction features describe how the person moves around the robot and the other person, and need the body radii.
A step is on the approach to an agent when the two close on each other and their predicted closest pass (the minimal
predicted distance of Olivier et al., "Minimal predicted distance", Gait Posture 2012, with both keeping their velocities) leaves less than
ENCOUNTER_DISTANCE_M minus two person radii between the bodies, within ENCOUNTER_HORIZON_S. Between two people this is
ENCOUNTER_DISTANCE_M between centres, and a larger robot is approached from further away. The scored interaction features
(INTERACTION_FEATURE_NAMES) treat the robot and the other person alike: the share of steps on the approach to either, and
the turning angles classed by whether the previous step was on such an approach, so that the class rests on the
prediction before the person's response and not on the response itself. The breakdown features (BREAKDOWN_FEATURE_NAMES)
split these by agent and add speed by the same class, a second class for the ENCOUNTER_HORIZON_S after an approach ends,
and path efficiency (OpenTraj, Amirian et al., ACCV 2020), the straight-line distance over the path length. Each record also describes the pass of
each agent (pass_record): the side it was passed on and, at a crossing, who went first (the order as in Olivier et al., "Collision
avoidance between two walkers: role-dependent strategies", Gait Posture 2013). The side has no published source here.

Two sets are compared per feature by the Wasserstein-1 distance (W1) in the feature's units. Each W1 comes
with a bootstrap interval over trajectories and with a real-against-real reference: the W1 of a random subset of
the moves of one other trial (one participant pair, which ran all five controllers), matched to the generated set's
size and station mix as far as that trial allows, to the same real set without that trial. Several subsets are drawn
per trial and all are pooled, every trial with the same number, so the reference is the distribution of W1 for one
real pair's set of the generated set's size: it holds both how pairs differ and the noise of a set that size, as the
generated W1 does. A generated set comes from a few trials, so a reference of real moves drawn independently across
trials would leave out how much participant pairs differ from one another.
"""

import zlib
from dataclasses import dataclass

import numpy as np
from scipy.stats import wasserstein_distance

from preprocessing.bi3_derived import TRIP_HZ

STEP_S = 1 / TRIP_HZ  # sampling interval of every input track, s
TURN_WINDOW_STEPS = 2  # turning angles compare displacements over 2 steps, 0.8 s
FEATURE_NAMES = ("speed", "turning_angle", "min_distance_robot", "min_distance_human")
# Walkers adapt their path only when the predicted closest pass between two people's centres is under about 1 m (Olivier et al. 2012),
# and the range of pedestrian interactions is about 3 s in time to collision (Karamouzas, Skinner and Guy, PRL 2014, a lower-bound estimate).
ENCOUNTER_DISTANCE_M = 1.0
ENCOUNTER_HORIZON_S = 3.0
# Who passes first is read only at a crossing: the passed agent moves at least this fast and the two headings meet at an angle in
# this range, since head-on and following passes have no order at the closest approach.
CROSSING_MIN_SPEED_M_S = 0.2
CROSSING_ANGLES_DEG = (45.0, 135.0)
OTHER_AGENTS = ("robot", "human")  # key suffixes: the robot and the other person
INTERACTION_FEATURE_NAMES = ("approach_share", "turning_angle_approach")  # each pooled over the robot and the other person
BREAKDOWN_FEATURE_NAMES = ("path_efficiency",
                           *(f"approach_share_{a}" for a in OTHER_AGENTS),
                           *(f"{q}_{phase}_{a}" for a in OTHER_AGENTS for phase in ("approach", "after") for q in ("speed", "turning_angle")))


def encounter_distance(person_radius_m, other_radius_m):
    """Centre distance (m) under which a predicted pass of another agent is an encounter: ENCOUNTER_DISTANCE_M between two people's
    centres, kept as the gap between the bodies for an agent of another radius."""
    return ENCOUNTER_DISTANCE_M + (other_radius_m - person_radius_m)  # exactly ENCOUNTER_DISTANCE_M for equal radii


def encounter_phases(xy, other_xy, pass_distance_m=ENCOUNTER_DISTANCE_M):
    """Steps of a trajectory on the approach to another agent and after an approach.

    Args:
        xy: (T, 2) positions of the person, metres, every STEP_S seconds.
        other_xy: (T, 2) positions of the other agent at the same times.
        pass_distance_m: centre distance under which a predicted pass counts (encounter_distance).

    Returns:
        (approach, after), each (T-1,) bool, entry i for the step from sample i to i+1. A step is on the approach when, with the
        velocities of the step (forward differences), the two close on each other and their closest pass, between centres, is
        under pass_distance_m and at most ENCOUNTER_HORIZON_S ahead. A step is after an approach when it is not on one and
        starts less than ENCOUNTER_HORIZON_S after the first step off an approach.
    """
    relative = other_xy[:-1] - xy[:-1]
    closing_velocity = np.diff(other_xy, axis=0) / STEP_S - np.diff(xy, axis=0) / STEP_S
    rate = np.sum(relative * closing_velocity, axis=1)  # negative while the distance shrinks
    squared = np.sum(closing_velocity**2, axis=1)
    t_closest = np.where(rate < 0, -rate / np.where(rate < 0, squared, 1.0), 0.0)
    closest = np.linalg.norm(relative + closing_velocity * t_closest[:, None], axis=1)
    approach = (rate < 0) & (t_closest <= ENCOUNTER_HORIZON_S) & (closest < pass_distance_m)
    after = np.zeros_like(approach)
    window = int(np.ceil(ENCOUNTER_HORIZON_S / STEP_S - 1e-9))
    for first_off in np.flatnonzero(approach[:-1] & ~approach[1:]) + 1:
        after[first_off:first_off + window] = True
    return approach, after & ~approach


def pass_record(xy, other_xy, pass_distance_m=ENCOUNTER_DISTANCE_M):
    """How the person passed another agent.

    Args:
        xy: (T, 2) positions of the person, metres, every STEP_S seconds.
        other_xy: (T, 2) positions of the other agent at the same times.
        pass_distance_m: centre distance under which a predicted pass counts as an encounter (encounter_distance).

    Returns:
        dict with "encounter" (some step is on the approach, encounter_phases), "passed" (the distance is smallest at an inner
        sample k and the two move past each other there: along their relative motion from sample k-1 to k+1, the agent comes
        towards the person before k and goes away after it, so a person who turns back or stops short has not passed), "side" ("left" or
        "right": the side of the person's heading, from the central difference at the closest sample, that the agent is on; None
        when not passed or not moving there) and "person_first" (True when the person passes in front of the agent, ahead of it
        along its heading at the closest sample, False when behind; None unless passed at a crossing, CROSSING_MIN_SPEED_M_S and
        CROSSING_ANGLES_DEG).
    """
    approach, _ = encounter_phases(xy, other_xy, pass_distance_m)
    out = {"encounter": bool(approach.any()), "passed": False, "side": None, "person_first": None}
    distance = np.linalg.norm(other_xy - xy, axis=1)
    k = int(np.argmin(distance))
    if not 0 < k < len(xy) - 1:
        return out
    before, after = other_xy[k - 1] - xy[k - 1], other_xy[k + 1] - xy[k + 1]
    if not np.dot(before, after - before) < 0 < np.dot(after, after - before):
        return out
    out["passed"] = True
    heading = (xy[k + 1] - xy[k - 1]) / (2 * STEP_S)
    agent_velocity = (other_xy[k + 1] - other_xy[k - 1]) / (2 * STEP_S)
    relative = other_xy[k] - xy[k]
    if np.linalg.norm(heading) > 0:
        out["side"] = "left" if heading[0] * relative[1] - heading[1] * relative[0] > 0 else "right"
        agent_speed = np.linalg.norm(agent_velocity)
        if agent_speed >= CROSSING_MIN_SPEED_M_S:
            cosine = np.dot(heading, agent_velocity) / (np.linalg.norm(heading) * agent_speed)
            if CROSSING_ANGLES_DEG[0] <= np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))) <= CROSSING_ANGLES_DEG[1]:
                out["person_first"] = bool(np.dot(-relative, agent_velocity) > 0)
    return out


def trajectory_features(xy, robot_xy, other_human_xy, stratum, trial, *, min_displacement_m, person_radius_m=None, robot_radius_m=None):
    """Per-feature samples of one trajectory.

    Args:
        xy: (T, 2) positions of the person, metres, every STEP_S seconds.
        robot_xy: (T, 2) robot positions at the same times.
        other_human_xy: (T, 2) positions of the other person at the same times.
        stratum: hashable label of the move, the (start station, goal station) pair. Resampling in
            `feature_distances` stays within strata.
        trial: hashable label of the trial the move comes from (site and trial: one participant pair), which
            `feature_distances` draws reference sets by.
        min_displacement_m: a turning angle is kept only when both of its 0.8 s displacements are at least
            this long. Shorter displacements are near-stationary and their direction is noise.
        person_radius_m, robot_radius_m: body radii (m) of a person and of the robot. Given both, the record also has the
            interaction features; given neither, only FEATURE_NAMES.

    Returns:
        dict with "stratum", "trial" and one sample array per name in FEATURE_NAMES: "speed" (T-1,) in m/s,
        "turning_angle" (K,) in degrees in [0, 180] with K <= T-4, "min_distance_robot" (1,) and
        "min_distance_human" (1,) in metres. With the radii, also one per name in INTERACTION_FEATURE_NAMES and
        BREAKDOWN_FEATURE_NAMES. An approach is encounter_phases with the agent's encounter_distance. "approach_share" (1,)
        is the share of steps on the approach to the robot or the other person, and "turning_angle_approach" the turning
        angles whose class step is on such an approach: the turning angle at sample c is classed by step c-1, the last step
        of its incoming displacement. Per agent ("robot" or "human", the other person): "approach_share_<agent>" (1,) and
        "speed_<phase>_<agent>" and "turning_angle_<phase>_<agent>", the speeds and turning angles classed as on the
        approach to that agent (phase "approach") or after an approach to it (phase "after"), the speed of step i by step
        i-1. "path_efficiency" (1,) is the straight-line distance from the first to the last position over the path length
        (empty for a path of length 0). And "pass_robot" and "pass_human", each a pass_record. A share is empty for a
        trajectory of one sample.

    Raises:
        ValueError: min_displacement_m not positive, tracks of different lengths, or only one of the two radii given.
    """
    if min_displacement_m <= 0:
        raise ValueError(f"min_displacement_m must be positive, got {min_displacement_m}")
    if (person_radius_m is None) != (robot_radius_m is None):
        raise ValueError(f"give both body radii or neither, got person {person_radius_m} and robot {robot_radius_m}")
    # A (1, 2) track of another agent would broadcast against xy without an error.
    if not len(xy) == len(robot_xy) == len(other_human_xy):
        raise ValueError(
            f"tracks differ in length: {len(xy)}, {len(robot_xy)}, {len(other_human_xy)}"
        )
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / STEP_S

    # The angle at step i is between p_i - p_{i-2} and p_{i+2} - p_i.
    window = TURN_WINDOW_STEPS
    displacement = xy[window:] - xy[:-window]
    incoming, outgoing = displacement[:-window], displacement[window:]
    moving = (np.linalg.norm(incoming, axis=1) >= min_displacement_m) & (
        np.linalg.norm(outgoing, axis=1) >= min_displacement_m
    )
    cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    dot = np.sum(incoming * outgoing, axis=1)
    every_angle = np.degrees(np.abs(np.arctan2(cross, dot)))  # entry j at sample j + window

    out = {
        "stratum": stratum,
        "trial": trial,
        "speed": speed,
        "turning_angle": every_angle[moving],
        "min_distance_robot": np.array([np.linalg.norm(xy - robot_xy, axis=1).min()]),
        "min_distance_human": np.array([np.linalg.norm(xy - other_human_xy, axis=1).min()]),
    }
    if person_radius_m is None:
        return out

    def share(steps):
        return np.array([steps.mean()]) if len(steps) else np.empty(0)

    def classed_angles(steps):
        # The angle at sample j + window belongs to the step from j + window - 1 to j + window.
        return every_angle[moving & steps[window - 1:window - 1 + len(every_angle)]]

    path_length = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    out["path_efficiency"] = np.array([np.linalg.norm(xy[-1] - xy[0]) / path_length]) if path_length > 0 else np.empty(0)
    any_approach = np.zeros(len(speed), dtype=bool)
    for name, other, radius in (("robot", robot_xy, robot_radius_m), ("human", other_human_xy, person_radius_m)):
        distance = encounter_distance(person_radius_m, radius)
        phases = dict(zip(("approach", "after"), encounter_phases(xy, other, distance)))
        any_approach |= phases["approach"]
        out[f"approach_share_{name}"] = share(phases["approach"])
        for phase, steps in phases.items():
            out[f"speed_{phase}_{name}"] = speed[1:][steps[:-1]]
            out[f"turning_angle_{phase}_{name}"] = classed_angles(steps)
        out[f"pass_{name}"] = pass_record(xy, other, distance)
    out["approach_share"] = share(any_approach)
    out["turning_angle_approach"] = classed_angles(any_approach)
    return out


@dataclass(frozen=True)
class FeatureDistance:
    """W1 between a generated and a real set for one feature, in the feature's units."""

    w1: float  # NaN when either set has no sample of the feature
    w1_interval: tuple[float, float]  # bootstrap 2.5 and 97.5 percentiles over the draws used
    reference_median: float  # median over the reference draws (matched subsets of other trials) of their W1 to the real set
    reference_interval: tuple[float, float]  # 2.5 and 97.5 percentiles over the reference draws, or min and max below MIN_PERCENTILE_DRAWS
    n_generated: int
    n_real: int
    n_bootstrap_used: int  # bootstrap draws with samples of the feature in both resampled sets
    n_reference_used: int  # reference draws with samples of the feature in their matched moves
    n_reference_trials: int  # trials the reference draws come from
    reference_moves_median: float  # median number of moves in a reference draw


MIN_PERCENTILE_DRAWS = 40  # fewer reference draws than this: the interval is their min and max, as 2.5 percentiles of so few are not estimated


def feature_distances(generated, real, reference_pool, *, n_bootstrap, rng, reference_draws_per_trial, reference_seed):
    """Compare a generated set of trajectories with a real set, feature by feature.

    W1 is computed between the samples of all trajectories of each set, pooled. The bootstrap resamples
    trajectories with replacement within each stratum, in both sets. The reference has
    `reference_draws_per_trial` draws per trial of `reference_pool` that none of the generated trajectories comes
    from: each draw takes, from each stratum of the generated set, as many of that trial's trajectories as the
    generated set has there, or all it has if fewer, without replacement, and computes their W1 to `real` without
    that trial's own trajectories. All draws are pooled. A draw (bootstrap or reference) whose pooled samples of a
    feature are empty in either set is skipped for that feature only, and the draws used are counted.

    The reference subsets come from their own generator per (trial, stratum, draw), seeded from `reference_seed`,
    so they do not depend on `rng` or on the generated set beyond its count per stratum: two generated sets with
    the same counts get the same reference, and a count one higher in a stratum adds one trajectory to that
    stratum's subsets and changes nothing else.

    When the generated set is close to the real set, each bootstrap draw adds sampling noise to W1, so the
    bootstrap interval sits above W1 and can exclude it. In that range the reference interval is the
    comparison that tells a real-like set from an unlike one.

    Args:
        generated: list of records from `trajectory_features`.
        real: list of records from `trajectory_features`, the real set compared with.
        reference_pool: list of real records whose trials the reference draws come from.
        n_bootstrap: number of bootstrap draws for the W1 interval.
        rng: numpy Generator for the bootstrap draws.
        reference_draws_per_trial: matched subsets drawn per reference trial.
        reference_seed: seed of the reference subsets.

    Returns:
        dict from each name in FEATURE_NAMES to its FeatureDistance.
    """
    if n_bootstrap < 1 or reference_draws_per_trial < 1:
        raise ValueError(f"need at least one bootstrap and one reference draw per trial, got {n_bootstrap} and {reference_draws_per_trial}")

    def indices_by(records, key):
        groups = {}
        for i, record in enumerate(records):
            groups.setdefault(record[key], []).append(i)
        return {label: np.array(idx) for label, idx in groups.items()}

    generated_strata = indices_by(generated, "stratum")
    real_strata = indices_by(real, "stratum")

    def resample(strata):
        return np.concatenate([rng.choice(idx, size=len(idx), replace=True) for idx in strata.values()])

    bootstrap_draws = [(resample(generated_strata), resample(real_strata)) for _ in range(n_bootstrap)]

    generated_trials = {record["trial"] for record in generated}
    real_trial = [record["trial"] for record in real]
    def label_seed(label):
        return zlib.crc32(repr(label).encode())

    reference_draws = []  # (indices into reference_pool, indices into real) per draw
    reference_trials = set()
    for trial, idx in indices_by(reference_pool, "trial").items():
        if trial in generated_trials:
            continue
        own_strata = indices_by([reference_pool[i] for i in idx], "stratum")
        rest = np.array([i for i, r in enumerate(real_trial) if r != trial], dtype=int)
        for k in range(reference_draws_per_trial):
            chosen = [idx[np.random.default_rng([reference_seed, label_seed(trial), label_seed(stratum), k]).permutation(own_strata[stratum])[: len(want)]]
                      for stratum, want in generated_strata.items() if stratum in own_strata]  # a prefix of one permutation: a larger count only adds
            if chosen:
                reference_draws.append((np.concatenate(chosen), rest))
                reference_trials.add(trial)

    def flatten(records, name):
        lengths = np.array([len(record[name]) for record in records])
        return np.concatenate([record[name] for record in records]), np.cumsum(lengths) - lengths, lengths

    def gather(flat, starts, lengths, indices):
        """Samples of the trajectories at `indices`, concatenated in that order (repeats allowed)."""
        selected = lengths[indices]
        output_starts = np.cumsum(selected) - selected
        return flat[np.repeat(starts[indices] - output_starts, selected) + np.arange(selected.sum())]

    all_generated, all_real = np.arange(len(generated)), np.arange(len(real))
    distances = {}
    for name in FEATURE_NAMES:
        generated_flat, real_flat, pool_flat = flatten(generated, name), flatten(real, name), flatten(reference_pool, name)

        def w1(first_flat, first_indices, real_indices):
            """W1 of the two sets of trajectories, or None when either has no sample."""
            first, second = gather(*first_flat, first_indices), gather(*real_flat, real_indices)
            return wasserstein_distance(first, second) if first.size and second.size else None

        bootstrap = [d for d in (w1(generated_flat, g, r) for g, r in bootstrap_draws) if d is not None]
        reference = [d for d in (w1(pool_flat, subset, rest) for subset, rest in reference_draws) if d is not None]
        point = w1(generated_flat, all_generated, all_real)
        reference_edges = np.percentile(reference, [2.5, 97.5]) if len(reference) >= MIN_PERCENTILE_DRAWS else (min(reference, default=np.nan), max(reference, default=np.nan))
        distances[name] = FeatureDistance(
            w1=float("nan") if point is None else point,
            w1_interval=tuple(float(v) for v in np.percentile(bootstrap, [2.5, 97.5])) if bootstrap else (float("nan"),) * 2,
            reference_median=float(np.median(reference)) if reference else float("nan"),
            reference_interval=tuple(float(v) for v in reference_edges),
            n_generated=len(generated),
            n_real=len(real),
            n_bootstrap_used=len(bootstrap),
            n_reference_used=len(reference),
            n_reference_trials=len(reference_trials),
            reference_moves_median=float(np.median([len(subset) for subset, _ in reference_draws])) if reference_draws else float("nan"),
        )
    return distances
