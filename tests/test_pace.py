import re

import numpy as np
import pytest

from tests.fake_trips import SITE, person_trip
from traj_gen.harness.presets import PRESETS, Harness, parse_overrides
from traj_gen.observation.scene import Scene, track_motion

CAP = "You can walk at most 1.50 m/s."
EASY = ("Walk at the easy pace you would use walking between stations in a small lab room during a study, not in a hurry. "
        "You can walk faster, up to {speed_cap} {unit}/s, when the situation calls for it.")
NO_NUMBER = "You cannot walk faster than your top speed."


def person_system(harness: Harness) -> str:
    """The planned person's system prompt, built the way an episode builds it (Harness -> Experiment -> planner -> PromptBuilder)."""
    trip = person_trip()
    exp = harness.experiment()
    planner = exp.planner(exp, trip, harness.framing, "nothink")
    track = np.asarray(trip["tracks"]["human0"], float)[: trip["start_index"] + 1, :2]
    scene = Scene(trip, SITE, trip["start_index"], track, track_motion(track))
    return planner.prompt_builder(scene).system(scene)


def cap_in(harness: Harness) -> str:
    """The cap as the cap prompt states it, in the harness's units ("1.5 m" or the pixel length)."""
    return re.search(r"You can walk at most (\S+ \S+)/s\.", person_system(harness)).group(1)


@pytest.mark.parametrize("preset, overrides", [("pilot_v2", {}), ("harness_v2", {"output": "skills"})])
def test_pace_replaces_only_the_top_speed_sentence_of_the_person_prompt(preset, overrides):
    """A pace that did not reach the prompt, or left the old sentence beside the new one, would render without an error."""
    cap = PRESETS[preset].harness("human", overrides)
    speed_cap, unit = cap_in(cap).rsplit(" ", 1)
    cap_text = person_system(cap)
    for pace, sentence in (("easy", EASY.format(speed_cap=speed_cap, unit=unit)), ("no_number", NO_NUMBER)):
        text = person_system(PRESETS[preset].harness("human", {**overrides, "pace": pace}))
        assert sentence in text and "You can walk at most" not in text
        assert text == cap_text.replace(f"You can walk at most {speed_cap} {unit}/s.", sentence)  # nothing else changes


def test_default_pace_states_the_cap():
    assert CAP in person_system(PRESETS["pilot_v2"].harness("human", {"units": "m", "images": "text"}))


def test_pace_experiment_ids():
    assert PRESETS["pilot_v2"].harness("human", {"pace": "easy"}).id == "rh_positions_px_bev_conv_pace_easy"
    assert PRESETS["pilot_v2"].harness("human", {"pace": "no_number"}).id == "rh_positions_px_bev_conv_pace_nonumber"
    assert PRESETS["harness_v2"].harness("human", {"output": "skills", "pace": "easy"}).id == "rh_skills_px_bev_conv_pace_easy"
    assert PRESETS["harness_v2"].harness("human", {"output": "skills", "pace": "no_number"}).id == "rh_skills_px_bev_conv_pace_nonumber"
    assert PRESETS["harness_v2"].harness("human", {"output": "skills", "pace": "cap"}).id == "rh_skills_px_bev_conv"  # the default adds nothing
    assert (PRESETS["harness_v2"].harness("human", {"output": "skills", "prediction": "true_future", "pace": "easy"}).id
            == "rh_skills_px_bev_conv_true_future_pace_easy")


def test_pace_is_parsed_and_stored_only_when_not_the_default():
    assert parse_overrides(["pace=easy"]) == {"pace": "easy"}
    assert "pace" not in PRESETS["pilot_v2"].harness("human").settings()  # harness files written before the setting still match
    assert PRESETS["pilot_v2"].harness("human", {"pace": "easy"}).settings()["pace"] == "easy"


@pytest.mark.parametrize("pace", ["easy", "no_number"])
def test_pace_other_than_cap_is_refused_for_the_robot(pace):
    with pytest.raises(ValueError, match="only for a planned person"):
        PRESETS["pilot_v2"].harness("robot", {"pace": pace})
    PRESETS["pilot_v2"].harness("robot", {"pace": "cap"})


def test_unknown_pace_is_refused():
    with pytest.raises(ValueError, match="pace='slow' is not one of"):
        PRESETS["pilot_v2"].harness("human", {"pace": "slow"})
