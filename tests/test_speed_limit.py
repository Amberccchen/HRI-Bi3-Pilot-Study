import json
import re

import numpy as np
import pytest

from tests.fake_trips import SITE, person_trip
from traj_gen.harness.presets import HARNESS_FILE, PRESETS, Harness, parse_overrides, run_experiments, write_harness_file
from traj_gen.observation.scene import Scene, track_motion

STATED = "You can walk at most 1.50 m/s."
UNSTATED = "You cannot walk faster than your top speed."


def person_system(harness: Harness) -> str:
    """The planned person's system prompt, built the way an episode builds it (Harness -> Experiment -> planner -> PromptBuilder)."""
    trip = person_trip()
    exp = harness.experiment()
    planner = exp.planner(exp, trip, harness.framing, "nothink")
    track = np.asarray(trip["tracks"]["human0"], float)[: trip["start_index"] + 1, :2]
    scene = Scene(trip, SITE, trip["start_index"], track, track_motion(track))
    return planner.prompt_builder(scene).system(scene)


@pytest.mark.parametrize("preset, overrides", [("pilot_v2", {}), ("harness_v2", {}), ("harness_v2", {"output": "skills"})])
def test_speed_limit_changes_only_the_top_speed_sentence_of_the_person_prompt(preset, overrides):
    """A setting that did not reach the prompt, or left one sentence beside the other, would render without an error."""
    unstated = person_system(PRESETS[preset].harness("human", overrides))
    stated = person_system(PRESETS[preset].harness("human", {**overrides, "speed_limit": True}))
    cap = re.search(r"You can walk at most (\S+ \S+)/s\.", stated)
    assert cap and UNSTATED not in stated
    assert UNSTATED in unstated and "You can walk at most" not in unstated and not re.search(r"\d+ (px|m)/s", unstated)
    assert stated == unstated.replace(UNSTATED, cap.group(0))  # nothing else changes


def test_default_states_no_number_and_speed_limit_states_the_cap():
    assert UNSTATED in person_system(PRESETS["pilot_v2"].harness("human", {"units": "m", "images": "text"}))
    assert STATED in person_system(PRESETS["pilot_v2"].harness("human", {"units": "m", "images": "text", "speed_limit": True}))


def test_speed_limit_experiment_ids():
    assert PRESETS["pilot_v2"].harness("human").id == "rh_positions_px_bev_conv"  # the default adds nothing
    assert PRESETS["pilot_v2"].harness("human", {"speed_limit": True}).id == "rh_positions_px_bev_conv_speed_limit"
    assert PRESETS["harness_v2"].harness("human", {"output": "skills", "speed_limit": True}).id == "rh_skills_px_bev_conv_speed_limit"
    assert (PRESETS["harness_v2"].harness("human", {"prediction": "true_future", "check": 2, "execute_s": 1.2, "speed_limit": True}).id
            == "rh_steer_px_bev_conv_true_future_check_speed_limit_replan1.2s")
    assert PRESETS["pilot_v2"].harness("human", {"speed_limit": True}).experiment().speed_limit is True


def test_speed_limit_is_refused_for_the_robot():
    with pytest.raises(ValueError, match="only for a planned person"):
        PRESETS["pilot_v2"].harness("robot", {"speed_limit": True})
    assert PRESETS["pilot_v2"].harness("robot").id == "rh_positions_px_bev_conv"


def test_speed_limit_override_is_parsed_as_a_boolean():
    assert parse_overrides(["speed_limit=true"]) == {"speed_limit": True}
    assert parse_overrides(["speed_limit=False"]) == {"speed_limit": False}
    with pytest.raises(ValueError, match="speed_limit takes true or false"):
        parse_overrides(["speed_limit=yes"])
    with pytest.raises(ValueError, match="speed_limit must be true or false"):
        PRESETS["pilot_v2"].harness("human", {"speed_limit": "true"})


def test_new_harness_files_store_speed_limit(tmp_path):
    for speed_limit in (False, True):
        h = PRESETS["pilot_v2"].harness("human", {"speed_limit": speed_limit})
        write_harness_file(tmp_path, "pilot_v2", h, {})
        stored = json.loads((tmp_path / h.id / "participant" / HARNESS_FILE).read_text())
        assert stored["settings"]["speed_limit"] is speed_limit
    assert run_experiments(tmp_path) == {h.id: h.experiment() for h in (PRESETS["pilot_v2"].harness("human", {"speed_limit": s}) for s in (False, True))}


def old_harness_file(run, folder: str, pace: str | None) -> None:
    """A harness.json as written before speed_limit: no speed_limit key, and pace only when it was not cap (3ff390c)."""
    settings = {"episode": "rolling_conv", "output": "positions", "units": "px", "images": "bev", "framing": "participant", "prediction": "none",
                "check": 0, "execute_s": 0.8, **({"pace": pace} if pace else {})}
    path = run / folder / "participant" / HARNESS_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"id": folder, "preset": "pilot_v2", "overrides": {}, "settings": settings}))


def test_old_harness_files_load_under_their_folder_names(tmp_path):
    """Files from before speed_limit: no pace key (the cap was stated), pace no_number (not stated) and pace easy (stated, after an easy-pace
    sentence that this code does not reproduce). Each keeps its folder name as the experiment id."""
    old_harness_file(tmp_path, "rh_positions_px_bev_conv", None)
    old_harness_file(tmp_path, "rh_positions_px_bev_conv_pace_nonumber", "no_number")
    old_harness_file(tmp_path, "rh_positions_px_bev_conv_pace_easy", "easy")
    found = run_experiments(tmp_path)
    assert {name: (exp.id, exp.speed_limit) for name, exp in found.items()} == {
        "rh_positions_px_bev_conv": ("rh_positions_px_bev_conv", True),
        "rh_positions_px_bev_conv_pace_nonumber": ("rh_positions_px_bev_conv_pace_nonumber", False),
        "rh_positions_px_bev_conv_pace_easy": ("rh_positions_px_bev_conv_pace_easy", True)}


def test_old_harness_file_in_the_wrong_folder_is_refused(tmp_path):
    old_harness_file(tmp_path, "rh_positions_px_bev_conv_speed_limit", None)
    with pytest.raises(ValueError, match="give the folder rh_positions_px_bev_conv/participant"):
        run_experiments(tmp_path)


def test_new_harness_meeting_an_old_file_is_refused(tmp_path):
    """The default harness has the id of an old cap folder, whose prompt stated the cap: running it there must be refused, not crash."""
    old_harness_file(tmp_path, "rh_positions_px_bev_conv", None)
    with pytest.raises(ValueError, match="holds other settings"):
        write_harness_file(tmp_path, "pilot_v2", PRESETS["pilot_v2"].harness("human"), {})
