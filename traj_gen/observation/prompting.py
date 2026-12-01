"""Assemble the system prompt and user turns for one framing, output mode and set of images.

A PromptBuilder is made once per condition (framing x output mode x images) and then asked for
the system prompt and the first user turn of a Scene, or for the short follow-up turn of a
conversation. The output mode is an outputs.planner.QueryPlanner: it supplies the template, reply key,
example, the units (from the units setting) and how the example is written in them. Everything else is shared.
The planned agent's kind picks the templates (observation.load_prompt): a planned person reads the person version of the system
prompt, steer output format, map captions and state, and its own framings. The follow-up and the positions output format are one
template for both kinds, filled with the planned agent's words (observation.PLANNED_AGENT_WORDS).
The output mode also names its system, reply and follow-up templates, whether the text gives the scored body sizes, any extra
text after the state, and any text that closes every turn (the skills mode's options). The steer, steer_vel and skills modes use these,
and the scored-distance framings go only with them. The output mode, not the builder, reads a reply (QueryPlanner.parse and prefill).
Image kinds in a Turn are "bev" (render_bev of the turn's scene) and "cam" (camera_frame of the trip),
in the order they are described in the text.
"""

from dataclasses import dataclass

from traj_gen.agents import (ARRIVAL_RADIUS_M, PERSON_BODY_RADIUS_M, PERSON_PROMPT_RADIUS_M, PERSONAL_SPACE_RADIUS_M, ROOM_MARGIN_M, SPEED_CAP_M_S, body_radius,
                             comfort_distance, contact_distance, prompt_radius)
from traj_gen.observation import PLANNED_AGENT_WORDS, load_prompt
from traj_gen.observation.bev import GRID_M, GRID_PX, SIZE_PX
from traj_gen.observation.scene import DT, PREDICT_S, PROMPT_HISTORY_S, Scene, person_name


# Prompt framing (prompts/framing/<kind>/<framing>.txt) -> the planned-agent kind it is written for. neutral: reach the goal station efficiently, with no social instruction.
# participant: walk as a participant of the study would, given the robot's and the other person's sizes.
# scored_distances (person) and robot_scored_distances (robot): the scored contact and personal-space distances, and that waiting is allowed. Only with the steer, steer_vel and skills modes.
FRAMINGS = {"neutral": "robot", "robot_scored_distances": "robot", "participant": "human", "scored_distances": "human"}
SCORED_DISTANCE_FRAMINGS = {"scored_distances", "robot_scored_distances"}
# The sentence of a planned person's system prompt on the top walking speed (prompts/speed_limit/human/<option>.txt): stated gives the top
# speed as a number (speed_limit=True), unstated says only that the person cannot walk faster than their top speed (speed_limit=False, the
# default). The robot's prompts always give its top speed.
SPEED_LIMIT_PROMPTS = {True: "stated", False: "unstated"}


@dataclass
class Turn:
    text: str
    images: list[str]


class PromptBuilder:
    """Prompts for one framing, set of images and output mode. mode is a QueryPlanner (template, key, example, units, to_units,
    and kind, the planned agent's kind, which framing must be written for)."""

    def __init__(self, framing: str, mode, images: tuple[str, ...], max_steps: int, predict: bool, speed_limit: bool = False):
        self.framing, self.mode, self.images, self.max_steps, self.predict, self.kind = framing, mode, images, max_steps, predict, mode.kind
        self.speed_limit = speed_limit
        if speed_limit not in SPEED_LIMIT_PROMPTS:
            raise ValueError(f"speed_limit must be True or False, got {speed_limit!r}")
        if speed_limit and self.kind != "human":
            raise ValueError("speed_limit=True is only for a planned person: the robot's prompts always state its top speed")
        if FRAMINGS[framing] != self.kind:
            raise ValueError(f"framing {framing!r} is written for a planned {FRAMINGS[framing]}, not a {self.kind}")
        if (framing in SCORED_DISTANCE_FRAMINGS) != mode.scored_distance_framings:
            raise ValueError(f"framing {framing!r} does not go with the {mode.name} output mode: the scored-distance framings go only with the steer, steer_vel and skills modes")

    def output_text(self) -> str:
        u = self.mode.units
        axis_words = {"c0": u.axes[0], "c1": u.axes[1], "c0_direction": u.directions[0], "c1_direction": u.directions[1],
                      "coordinates": u.coordinates, "positive_turn": u.positive_turn, "negative_turn": u.negative_turn}
        output = load_prompt("output", self.mode.template, self.kind).format(unit=u.name, dt=DT, dt2=2 * DT, max_steps=self.max_steps,
                                                                        **axis_words, **self.mode.output_fields(), **PLANNED_AGENT_WORDS[self.kind])
        return output + "\n" + load_prompt("reply", self.mode.reply_template).format(unit=u.name, **self.mode.reply_fields())

    def system(self, scene: Scene) -> str:
        u, site = self.mode.units, scene.site
        frame = load_prompt("frame", u.name).format(image_px=SIZE_PX, **u.bounds(site["room_m"]))
        fields = {"room_side": u.len_text(site["room_m"]), "unit": u.name, "frame": frame, "stations": scene.stations_text(u),
                  "speed_cap": u.len_text(SPEED_CAP_M_S[self.kind]), "dt": DT, "goal_tol": u.len_text(ARRIVAL_RADIUS_M[self.kind])}
        radius = (body_radius if self.mode.scored_sizes else prompt_radius)(scene.agent, site)
        template = load_prompt("system", self.mode.system_template, self.kind)
        if self.kind == "robot":
            return template.format(robot_radius=u.len_text(radius), step=u.len_text(SPEED_CAP_M_S[self.kind] * DT), **fields)
        top_speed = load_prompt("speed_limit", SPEED_LIMIT_PROMPTS[self.speed_limit], self.kind).format(speed_cap=fields["speed_cap"], unit=u.name)
        return template.format(name=person_name(scene.agent), person_radius=u.len_text(radius), margin=u.len_text(ROOM_MARGIN_M[self.kind]),
                               top_speed=top_speed, **fields)

    def captions(self, scene: Scene, kinds: tuple[str, ...]) -> str:
        """The "Attached images" block for the given kinds (empty without images)."""
        if not kinds:
            return ""
        fields = {"time_s": f"{scene.time_s:.1f}", "grid": load_prompt("grid", self.mode.units.name).format(grid_px=GRID_PX, grid_m=f"{GRID_M:g}"), "hist_s": PROMPT_HISTORY_S,
                  "goal_tol": self.mode.units.len_text(ARRIVAL_RADIUS_M[self.kind]), "unit": self.mode.units.name}
        items = []
        for n, k in enumerate(kinds, 1):
            caption = load_prompt("images", k, self.kind).format(n=n, **fields)
            if k == "bev" and self.predict:
                caption += " " + load_prompt("images", "bev_constvel_future", self.kind).format(h1=f"{PREDICT_S[0]:g}", h2=f"{PREDICT_S[1]:g}")
            items.append(caption)
        return load_prompt("images", "list").format(items="\n".join(items))

    def first(self, scene: Scene) -> Turn:
        """First user turn: task, images, state, output format. With the camera, scene is the trip start (t = 0)."""
        u, r = self.mode.units, prompt_radius("robot", scene.site)
        site = scene.site
        task = load_prompt("framing", self.framing, self.kind).format(robot_radius=u.len_text(r), person_radius=u.len_text(PERSON_PROMPT_RADIUS_M), min_centre=u.len_text(r + PERSON_PROMPT_RADIUS_M), unit=u.name,
                                                       contact=u.len_text(contact_distance(site)), comfort=u.len_text(comfort_distance(site)),
                                                       contact_person=u.len_text(2 * PERSON_BODY_RADIUS_M), comfort_person=u.len_text(PERSON_BODY_RADIUS_M + PERSONAL_SPACE_RADIUS_M["human"]))
        parts = [task, self.captions(scene, self.images), self.state(scene, "\n\n", True), self.output_text(), self.mode.closing_text(scene)]
        return Turn("\n\n".join(p for p in parts if p), list(self.images))

    def followup(self, scene: Scene, executed_s: float) -> Turn:
        """Later turn of a conversation: the new state after executing the previous plan, with a one-line map caption (the camera photo is not
        repeated)."""
        kinds = tuple(k for k in self.images if k == "bev")
        captions = "\n".join(load_prompt("images", "bev_followup").format(n=n, time_s=f"{scene.time_s:.1f}") for n, _ in enumerate(kinds, 1))
        text = load_prompt("followup", self.mode.followup_template).format(executed_s=f"{executed_s:g}", **PLANNED_AGENT_WORDS[self.kind], images=captions,
                                                                           scene=self.state(scene, "\n", False), options=self.mode.closing_text(scene))
        return Turn(text.replace("\n\n\n", "\n\n"), list(kinds))

    def state(self, scene: Scene, separator: str, first_turn: bool) -> str:
        """The per-turn state block, then the output mode's extra text (the recorded futures), if any."""
        return separator.join(t for t in (scene.text(self.mode.units, self.predict, self.mode.scored_sizes, first_turn), self.mode.extra_text(scene)) if t)
