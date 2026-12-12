import json
import sys
from pathlib import Path

import pytest

import traj_gen.harness.episodes as episodes_module
import traj_gen.run as run_module
from tests.fake_trips import SITE, person_trip, robot_trip
from traj_gen.harness.episodes import Episode
from traj_gen.harness.presets import HARNESS_FILE

COMMIT = "0" * 40


@pytest.fixture
def no_episodes(monkeypatch):
    """run() up to the episode list, with fake trips and code provenance, and every episode counted as done, so no model is called."""
    trips = {t["id"]: t for t in (person_trip(), robot_trip())}

    def load_run(run: Path, trip_list: Path, config: dict | None = None):
        chosen = json.loads(trip_list.read_text())
        return config or json.loads((run / "run.json").read_text()), chosen, trips, {"um": SITE}

    monkeypatch.setattr(run_module, "load_run", load_run)
    monkeypatch.setattr(run_module, "provenance", lambda: {"git_commit": COMMIT, "git_dirty": False})
    monkeypatch.setattr(Episode, "done", lambda self: True)
    monkeypatch.setattr(sys, "argv", list(sys.argv))  # call() sets it


def call(tmp_path: Path, *argv: str) -> None:
    sys.argv = ["run.py", "--run", str(tmp_path / "run"), "run", *argv]
    run_module.main()


def trip_list(tmp_path: Path, trip: dict) -> str:
    path = tmp_path / "trips.json"
    path.write_text(json.dumps([{"id": trip["id"], "stratum": "close"}]))
    return str(path)


def test_new_run_folder_gets_run_json_trip_list_and_harness_files(tmp_path, no_episodes, capsys):
    trips = trip_list(tmp_path, person_trip())
    call(tmp_path, "--harness", "harness_v2", "--overrides", "prediction=true_future", "--trips", trips, "--samples", "2")
    run = tmp_path / "run"
    config = json.loads((run / "run.json").read_text())
    assert config["trips_dir"] == "/persistent/data/Bi3_derived/trips_v3_human" and config["git_commit"] == COMMIT and config["backend"] == "qwen"
    assert config["commands"][0]["harnesses"] == ["harness_v2"]
    assert config["commands"][0]["overrides"] == {"prediction": "true_future"} and "--overrides prediction=true_future" in config["commands"][0]["command"]
    assert json.loads((run / "test_trips.json").read_text()) == json.loads(Path(trips).read_text())
    assert [p.relative_to(run).as_posix() for p in run.glob(f"*/*/{HARNESS_FILE}")] == [f"rh_steer_px_bev_conv_true_future/scored_distances/{HARNESS_FILE}"]
    assert "0 episodes to run, 5 already done" in capsys.readouterr().out  # 2 samples of one harness, plus the three person baselines


def test_robot_flag_must_match_the_framings_and_the_trips(tmp_path, no_episodes):
    with pytest.raises(ValueError, match="pass --robot for a robot framing"):
        call(tmp_path, "--overrides", "framing=neutral")
    with pytest.raises(ValueError, match="drop --robot for a person framing"):
        call(tmp_path, "--robot", "--overrides", "framing=participant")
    with pytest.raises(ValueError, match="has trips that plan a robot, but this run plans a human"):
        call(tmp_path, "--trips", trip_list(tmp_path, robot_trip()))
    assert not (tmp_path / "run").exists()  # nothing is written before the checks pass


def test_robot_takes_the_default_presets_robot_framing_and_no_baselines(tmp_path, no_episodes, capsys):
    call(tmp_path, "--robot", "--baselines", "none", "--trips", trip_list(tmp_path, robot_trip()))
    assert (tmp_path / "run" / "rh_positions_px_bev_conv" / "neutral" / HARNESS_FILE).exists()
    assert "0 episodes to run, 3 already done" in capsys.readouterr().out
    assert json.loads((tmp_path / "run" / "run.json").read_text())["trips_dir"] == "/persistent/data/Bi3_derived/trips_v3"


def test_a_changed_harness_in_the_same_folder_is_refused(tmp_path, no_episodes):
    trips = trip_list(tmp_path, person_trip())
    call(tmp_path, "--harness", "harness_v2", "--trips", trips)
    path = tmp_path / "run" / "rh_steer_px_bev_conv" / "scored_distances" / HARNESS_FILE
    stored = json.loads(path.read_text())
    stored["settings"]["images"] = "bev_cam"
    path.write_text(json.dumps(stored))
    with pytest.raises(ValueError, match="holds other settings than harness harness_v2"):
        call(tmp_path, "--harness", "harness_v2", "--trips", trips)


def test_bad_overrides_are_refused_with_the_harness_name(tmp_path, no_episodes):
    with pytest.raises(ValueError, match="harness pilot_v2 with overrides {'check': 2}: check=2 needs prediction=true_future"):
        call(tmp_path, "--overrides", "check=2")


def test_robot_default_baselines_leave_out_velocity_obstacle_and_asking_for_it_is_refused(tmp_path, no_episodes, capsys):
    trips = trip_list(tmp_path, robot_trip())
    call(tmp_path, "--robot", "--trips", trips)
    assert "0 episodes to run, 5 already done" in capsys.readouterr().out  # 3 samples of one harness, plus straight and replay
    assert json.loads((tmp_path / "run" / "run.json").read_text())["commands"][0]["baselines"] == ["straight", "replay"]
    with pytest.raises(ValueError, match="baseline velocity_obstacle is not for a planned robot"):
        call(tmp_path, "--robot", "--baselines", "velocity_obstacle", "--trips", trips)


def test_harness_none_runs_only_the_baselines_without_a_model(tmp_path, monkeypatch, capsys):
    """Episodes really run: every model call would fail, the run records no model, and only the baseline folders are written."""
    trip = {**person_trip(), "controller": "cv", "end_index": len(person_trip()["time"]) - 1}
    monkeypatch.setattr(run_module, "load_run", lambda run, trip_list, config=None: (
        config or json.loads((run / "run.json").read_text()), json.loads(trip_list.read_text()), {trip["id"]: trip}, {"um": SITE}))
    monkeypatch.setattr(run_module, "provenance", lambda: {"git_commit": COMMIT, "git_dirty": False})
    monkeypatch.setattr(episodes_module, "make_client", lambda *a, **k: pytest.fail("a model client was made"))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    call(tmp_path, "--harness", "none", "--trips", trip_list(tmp_path, trip))
    run = tmp_path / "run"
    config = json.loads((run / "run.json").read_text())
    assert "backend" not in config and "model" not in config and config["commands"][0]["harnesses"] == []
    assert sorted(p.parent.relative_to(run).as_posix() for p in run.glob("**/manifest.json")) == sorted(
        f"{b}/{trip['id']}" for b in ("straight", "replay", "velocity_obstacle"))
    assert not list(run.glob(f"*/*/{HARNESS_FILE}"))
    out = capsys.readouterr().out
    assert "3 episodes to run" in out and "velocity_obstacle None None um_um99_cv_human0_01 s0: ok" in out
    with pytest.raises(ValueError, match="run nothing"):
        call(tmp_path, "--harness", "none", "--baselines", "none", "--trips", trip_list(tmp_path, trip))
    with pytest.raises(ValueError, match="cannot be combined"):
        call(tmp_path, "--harness", "none", "pilot_v2", "--trips", trip_list(tmp_path, trip))
