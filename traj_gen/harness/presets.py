"""Harnesses: everything that sets the model's prompts and loop, except the model, backend, effort, thinking, samples, concurrency and trips.

A harness is ten settings:
  episode     single_shot (one query at the trip start), rolling (re-plan every execute_s, each time in a fresh chat) or rolling_conv
              (the same in one growing conversation, harness.episodes.ConversationEpisode)
  output      the output mode: positions (one point per step in the world frame, outputs.positions.PositionPlanner), steer (a turn and a
              distance per step from the current heading, with the steer prompts, outputs.steer.SteerPlanner), steer_vel (a turn rate and
              a speed held for each step, a circular arc, with steer's prompts otherwise, outputs.steer.SteerVelocityPlanner), skills (a skill
              choice every step: walk, pass an agent on a side, wait or continue, person only, outputs.skills.SkillPlanner), vel1 (one
              velocity step) or velseq (a velocity sequence). vel1 and velseq (robot only) are deprecated: kept for the runs that used them, not for new runs
  units       px (pixels of the map: u right, v down) or m (metres of the room frame: x right, y up), for every number the model reads or
              writes (outputs.planner.UNITS). px needs a map (images bev or bev_cam)
  images      text (no image), bev (the top-down map) or bev_cam (the map and the camera view)
  framing     the task prompt, one of observation.prompting.FRAMINGS. Its kind (robot or human) is the planned agent's
  prediction  none, true_future (the other agents' recorded future positions in the text each turn, outputs.planner.TRUE_FUTURE_S ahead) or constvel_future (each person's
              constant-velocity position at t + 1 s and t + 2 s, in the text and on the map). constvel_future is deprecated: it is not
              confirmed to be complete
  check       plan-check revision rounds, 0 = off (each plan is tested against the recorded futures, the first conflict is reported back).
              Only with prediction=true_future
  execute_s   executed motion between queries, rolling episodes only (DEFAULT_EXECUTE_S: 0.8 s, 0.4 s for vel1 and skills, 2.0 s for velseq). None for single shot
  speed_limit whether a planned person's system prompt states the top walking speed as a number: False (the default) says only that the
              person cannot walk faster than their top speed, True gives the number. The speed cap enforced in the code is the same either
              way, and the robot's prompts always give its top speed. True goes only with a person framing
  side_words  the words of the pass sides in the skills option list (outputs.skills.SkillPlanner): pairs (the default: "in front" /
              "behind" for an agent crossing the walker's path, "left" / "right" for the others) or left_right ("left" / "right" for every
              agent, with the crossing order each side gives while the agent crosses). left_right goes only with output=skills

Pairing rules: the scored-distance framings (observation.prompting.SCORED_DISTANCE_FRAMINGS) go only with steer, steer_vel and skills, and those only with them.
The vel1 and velseq outputs have no person templates, so they go only with a robot framing, and skills only with a person framing. Skills run only in
rolling_conv episodes at 0.4 s without plan check. The px units need a map. speed_limit=True goes only with a person framing, and
side_words=left_right only with skills.

The experiment id (the run folder level above the framing) is derived from the settings (Harness.id), in this order:
  ss / rh (single_shot / rolling and rolling_conv), output, units, images, conv (rolling_conv), true_future / constvel_future, then check
  (2 rounds) or check<N> (another count), then speed_limit (the default False adds nothing), then left_right (side_words, the default
pairs adds nothing), then replan<execute_s>s when execute_s is not the output's default (for example rh_positions_px_bev_conv,
rh_steer_px_bev_conv_true_future_replan1.2s, rh_skills_px_bev_conv_speed_limit, rh_skills_px_bev_conv_left_right).
Framing is not in the id: it is the next folder level, <run>/<id>/<framing>/. Each harness writes its settings to
<run>/<id>/<framing>/harness.json (HARNESS_FILE) when it first runs there, and analysis rebuilds the experiments from these files
(run_experiments). Files written before speed_limit existed are read through stored_harness, which keeps their folder names. side_words
is stored only when it is not the default pairs, so the files of the default harnesses are the same as before side_words existed, and a
file without it loads as pairs.

PRESETS are named harnesses for either planned agent: each gives the framing per planned-agent kind. The run command takes preset names,
picks the framing of the planned agent (a person, or the robot with --robot) and applies --overrides to each of them.
"""

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from traj_gen.harness.episodes import ConversationEpisode, RollingEpisode, SingleShotEpisode
from traj_gen.harness.experiments import BASELINES, Experiment
from traj_gen.observation.prompting import FRAMINGS, SCORED_DISTANCE_FRAMINGS
from traj_gen.observation.scene import DT
from traj_gen.outputs.planner import UNITS
from traj_gen.outputs.positions import PositionPlanner
from traj_gen.outputs.skills import SIDE_WORDS, SkillPlanner
from traj_gen.outputs.steer import SteerPlanner, SteerVelocityPlanner
from traj_gen.outputs.velocity import StepVelocityPlanner, VelocityPlanner

HARNESS_FILE = "harness.json"
EPISODES = {"single_shot": SingleShotEpisode, "rolling": RollingEpisode, "rolling_conv": ConversationEpisode}
OUTPUTS = {"positions": PositionPlanner, "steer": SteerPlanner, "steer_vel": SteerVelocityPlanner, "skills": SkillPlanner, "vel1": StepVelocityPlanner,
           "velseq": VelocityPlanner}
IMAGES = {"text": (), "bev": ("bev",), "bev_cam": ("bev", "cam")}
PREDICTIONS = ("none", "true_future", "constvel_future")  # constvel_future is deprecated
# 0.8 s: 2 steps, about 5 decisions in a mean person traversal. The vel1 and skills outputs decide every step
DEFAULT_EXECUTE_S = {"positions": 0.8, "steer": 0.8, "steer_vel": 0.8, "skills": 0.4, "vel1": 0.4, "velseq": 2.0}
# Outputs with templates for one planned-agent kind only: vel1 and velseq (deprecated) have only prompts/output/robot/, skills only
# prompts/output/human/
OUTPUT_KIND = {"vel1": "robot", "velseq": "robot", "skills": "human"}
SPEED_LIMIT_ID = "speed_limit"  # the experiment id suffix of speed_limit=True


@dataclass(frozen=True)
class Harness:
    episode: str
    output: str
    units: str
    images: str
    framing: str
    prediction: str = "none"
    check: int = 0
    execute_s: float | None = None  # None: the output's default for a rolling episode
    speed_limit: bool = False
    side_words: str = SIDE_WORDS[0]

    def __post_init__(self):
        for name, value, allowed in (("episode", self.episode, EPISODES), ("output", self.output, OUTPUTS), ("units", self.units, UNITS), ("images", self.images, IMAGES),
                                     ("framing", self.framing, FRAMINGS), ("prediction", self.prediction, PREDICTIONS),
                                     ("side_words", self.side_words, SIDE_WORDS)):
            if value not in allowed:
                raise ValueError(f"{name}={value!r} is not one of {', '.join(allowed)}")
        if (self.framing in SCORED_DISTANCE_FRAMINGS) != OUTPUTS[self.output].scored_distance_framings:
            steer_outputs = ", ".join(k for k, v in OUTPUTS.items() if v.scored_distance_framings)
            raise ValueError(f"framing {self.framing!r} does not go with output {self.output!r}: the scored-distance framings ({', '.join(sorted(SCORED_DISTANCE_FRAMINGS))}) go only with {steer_outputs}, and those only with them")
        if self.output in OUTPUT_KIND and self.kind != OUTPUT_KIND[self.output]:
            raise ValueError(f"output {self.output!r} has templates for a planned {OUTPUT_KIND[self.output]} only, so it does not go with the framing {self.framing!r}")
        if self.output == "skills" and (self.episode != "rolling_conv" or self.check or self.execute_s not in (None, DEFAULT_EXECUTE_S["skills"])):
            raise ValueError(f"output 'skills' runs only with episode=rolling_conv, check=0 and execute_s={DEFAULT_EXECUTE_S['skills']} (a skill choice every "
                             f"step in one conversation), got episode={self.episode!r}, check={self.check}, execute_s={self.execute_s}")
        if not isinstance(self.speed_limit, bool):
            raise ValueError(f"speed_limit must be true or false, got {self.speed_limit!r}")
        if self.speed_limit and self.kind != "human":
            raise ValueError(f"speed_limit=True is only for a planned person: the robot's prompts always state its top speed, so leave speed_limit "
                             f"out with the framing {self.framing!r}")
        if self.side_words != SIDE_WORDS[0] and self.output != "skills":
            raise ValueError(f"side_words={self.side_words!r} words the pass sides of the skills option list, so it goes only with output=skills, "
                             f"got output={self.output!r}")
        if self.units == "px" and "bev" not in IMAGES[self.images]:
            raise ValueError(f"units px are pixels of the map, so they need a map: images={self.images!r} has none")
        if isinstance(self.check, bool) or not isinstance(self.check, int) or self.check < 0:
            raise ValueError(f"check must be a whole number of revision rounds, 0 or more, got {self.check!r}")
        if self.check and self.prediction != "true_future":
            raise ValueError(f"check={self.check} needs prediction=true_future: the plan check tests each plan against the recorded futures")
        if self.episode == "single_shot":
            if self.execute_s is not None:
                raise ValueError(f"execute_s is only for rolling episodes, got {self.execute_s} with episode=single_shot")
            return
        execute_s = DEFAULT_EXECUTE_S[self.output] if self.execute_s is None else float(self.execute_s)
        steps = round(execute_s / DT)
        if steps < 1 or abs(steps * DT - execute_s) >= 1e-9:
            raise ValueError(f"execute_s={execute_s:g} is not a positive whole number of {DT} s steps")
        object.__setattr__(self, "execute_s", execute_s)

    @property
    def kind(self) -> str:
        """The planned agent's kind (robot or human), from the framing."""
        return FRAMINGS[self.framing]

    @property
    def id(self) -> str:
        return self._id(self.prediction, self._speed_part)

    @property
    def _speed_part(self) -> str | None:
        """The id part of the speed_limit setting (None: no part)."""
        return SPEED_LIMIT_ID if self.speed_limit else None

    def _id(self, prediction: str, speed_part: str | None) -> str:
        parts = ["ss" if self.episode == "single_shot" else "rh", self.output, self.units, self.images]
        if self.episode == "rolling_conv":
            parts.append("conv")
        if prediction != "none":
            parts.append(prediction)
        if self.check:
            parts.append("check" if self.check == 2 else f"check{self.check}")
        if speed_part:
            parts.append(speed_part)
        if self.side_words != SIDE_WORDS[0]:
            parts.append(self.side_words)
        if self.execute_s is not None and self.execute_s != DEFAULT_EXECUTE_S[self.output]:
            parts.append(f"replan{self.execute_s:g}s")
        return "_".join(parts)

    def experiment(self) -> Experiment:
        """The Experiment the episodes and planners run (the framing is passed to them separately)."""
        return self._experiment(self._speed_part)

    def _experiment(self, speed_part: str | None) -> Experiment:
        """The Experiment, with speed_part as the id part of the speed setting (stored_harness passes the old part of an old file)."""
        return Experiment(self._id(self.prediction, speed_part), OUTPUTS[self.output], self.units, IMAGES[self.images], EPISODES[self.episode],
                          self.execute_s, base=self._id("none", speed_part) if self.prediction == "constvel_future" else None,
                          true_future=self.prediction == "true_future", check_rounds=self.check, speed_limit=self.speed_limit,
                          side_words=self.side_words)

    def settings(self) -> dict:
        """The settings as stored in harness.json: all of them, speed_limit included, and side_words only when it is not the default."""
        settings = asdict(self)
        if self.side_words == SIDE_WORDS[0]:
            del settings["side_words"]
        return settings


@dataclass(frozen=True)
class Preset:
    """A named harness for either planned agent: the settings other than the framing, and the framing per planned-agent kind."""
    episode: str
    output: str
    units: str
    images: str
    framings: tuple[tuple[str, str], ...]  # (kind, framing) pairs

    def harness(self, kind: str, overrides: dict | None = None) -> Harness:
        """The harness for a planned agent of this kind, with the overrides applied (a framing override replaces the kind's framing)."""
        framing = dict(self.framings)[kind]
        return Harness(**{"episode": self.episode, "output": self.output, "units": self.units, "images": self.images, "framing": framing,
                          **(overrides or {})})


# The true_future and plan-check levels are overrides of these: --overrides prediction=true_future, and prediction=true_future check=2.
PRESETS = {
    # The simple setup: map positions in one conversation, with the participant task for a person and the neutral task for the robot.
    "pilot_v2": Preset("rolling_conv", "positions", "px", "bev", (("human", "participant"), ("robot", "neutral"))),
    # Steer steps, with the scored distances in the task.
    "harness_v2": Preset("rolling_conv", "steer", "px", "bev", (("human", "scored_distances"), ("robot", "robot_scored_distances"))),
}
DEFAULT_PRESET = "pilot_v2"


def parse_overrides(items: list[str]) -> dict:
    """KEY=VALUE strings as harness settings, with check as an integer, execute_s as a number and speed_limit as true or false. Raises
    ValueError on an unknown key, a repeated key or a value of the wrong type (the allowed values are checked when the harness is made)."""
    names = [f.name for f in fields(Harness)]
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key or not value:
            raise ValueError(f"override {item!r} is not KEY=VALUE")
        if key not in names:
            raise ValueError(f"override key {key!r} is not a harness setting: {', '.join(names)}")
        if key in out:
            raise ValueError(f"override key {key!r} is given twice")
        if key == "speed_limit":
            if value.lower() not in ("true", "false"):
                raise ValueError(f"override speed_limit={value!r}: speed_limit takes true or false")
            out[key] = value.lower() == "true"
            continue
        try:
            out[key] = int(value) if key == "check" else float(value) if key == "execute_s" else value
        except ValueError:
            raise ValueError(f"override {key}={value!r}: {key} takes {'a whole number' if key == 'check' else 'a number of seconds'}") from None
    return out


def write_harness_file(run: Path, name: str, harness: Harness, overrides: dict, check_only: bool = False) -> None:
    """Write <run>/<id>/<framing>/harness.json, or check it if it exists: raises ValueError if the stored settings differ from the harness's.
    With check_only, nothing is written."""
    path = run / harness.id / harness.framing / HARNESS_FILE
    if path.exists():
        stored = json.loads(path.read_text())["settings"]
        if stored != harness.settings():
            now = harness.settings()
            changed = {k: (stored.get(k), now.get(k)) for k in {**stored, **now} if stored.get(k) != now.get(k)}
            raise ValueError(f"{path} holds other settings than harness {name} (stored, now: {changed}): start a new run folder")
        return
    if check_only:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": harness.id, "preset": name, "overrides": overrides, "settings": harness.settings()}, indent=2) + "\n")


# The pace setting of the harness files written before speed_limit (files from before pace existed have neither key) -> (speed_limit, the id
# part it gave). cap was the default and was not stored: the prompt gave the top speed as a number, and the id had no part. no_number is
# the prompt of speed_limit=False. easy also gave the number, after a sentence asking for an easy, unhurried pace: it loads as
# speed_limit=True, but this code does not reproduce that sentence. Analysis reads only an experiment's id and model fields.
LEGACY_PACE = {"cap": (True, None), "easy": (True, "pace_easy"), "no_number": (False, "pace_nonumber")}


def stored_harness(stored: dict) -> tuple[Harness, Experiment]:
    """The harness and Experiment of a harness.json's contents. A file written before speed_limit existed has no speed_limit key, and a pace
    key unless it was cap (LEGACY_PACE): it gives the speed_limit of its prompt's top-speed sentence, and an Experiment whose id is the
    folder name it was written under."""
    settings = dict(stored["settings"])
    if "speed_limit" in settings:
        harness = Harness(**settings)
        return harness, harness.experiment()
    pace = settings.pop("pace", "cap")
    if pace not in LEGACY_PACE:
        raise ValueError(f"pace={pace!r} is not one of the old pace settings {', '.join(LEGACY_PACE)}")
    speed_limit, speed_part = LEGACY_PACE[pace]
    harness = Harness(**settings, speed_limit=speed_limit)
    return harness, harness._experiment(speed_part)


def run_experiments(run: Path) -> dict[str, Experiment]:
    """Experiment folder name -> Experiment, for every experiment folder of a run: from <id>/<framing>/harness.json (through stored_harness,
    so old files load too), and the baseline folders (harness.experiments.BASELINES). Raises ValueError when a harness.json's settings give
    another folder than the one it is in."""
    out = {name: exp for name, exp in BASELINES.items() if (run / name).is_dir()}
    for path in sorted(run.glob(f"*/*/{HARNESS_FILE}")):
        stored = json.loads(path.read_text())
        exp = stored_harness(stored)[1]
        folder, framing = path.parent.parent.name, path.parent.name
        if exp.id != folder or stored["settings"]["framing"] != framing:
            raise ValueError(f"{path}: its settings give the folder {exp.id}/{stored['settings']['framing']}, not {folder}/{framing}")
        out[folder] = exp
    return out
