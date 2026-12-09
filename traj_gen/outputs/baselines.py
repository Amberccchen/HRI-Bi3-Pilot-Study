"""The baselines without a model: a straight line to the goal, the recorded path, and the skills arm's walk skill at a fixed walking speed."""

import numpy as np

from preprocessing.bi3_derived import SCORED_STEP
from traj_gen.agents import STRAIGHT_LINE_SPEED_M_S, VELOCITY_OBSTACLE_SPEED_M_S
from traj_gen.observation.scene import DT
from traj_gen.outputs.planner import Planner, retime
from traj_gen.outputs.skills import other_inputs, skill_others, walk_decision


def real_path(trip: dict) -> np.ndarray:
    """(n, 2) positions of the trip's planned agent, as recorded, from the trip's start to its end, in the room frame."""
    return np.asarray(trip["tracks"][trip["agent"]], float)[trip["start_index"]: trip["end_index"] + 1, :2]


class StraightPlanner(Planner):
    """Baseline: straight line to the goal at the planned agent's STRAIGHT_LINE_SPEED_M_S."""

    def positions(self, value, scene):
        return retime(scene.track[-1], scene.goal_xy[None], STRAIGHT_LINE_SPEED_M_S[self.kind] * DT)[0], None


class ReplayPlanner(Planner):
    """Baseline: the planned agent's real path, as recorded."""

    def positions(self, value, scene):
        return real_path(self.trip)[1:], None  # the scene is at start_index, so the real path after it


class VelocityObstacleWalkPlanner(Planner):
    """Baseline for a planned person: every 0.4 s step, the walk skill of the skills arm (outputs.skills.walk_decision, the velocity obstacle
    with no side) toward the goal at VELOCITY_OBSTACLE_SPEED_M_S, from what that walk reads at the step: the scene and the other agents'
    10 Hz input series up to the step's sample. Closed loop, one decision per call of positions. The first decision starts from the scene's
    motion and later ones from the velocity the last one left, as SkillPlanner does. The other agents replay their recordings and do not react."""

    def __init__(self, exp, trip, framing, thinking):
        super().__init__(exp, trip, framing, thinking)
        if self.kind != "human":
            raise ValueError(f"the velocity_obstacle baseline is for a planned person, not a {self.kind}: it executes the person walk skill")
        self.speed = VELOCITY_OBSTACLE_SPEED_M_S
        self.ids = list(skill_others(trip).values())
        self.velocity = None   # m/s, after the last sub-step; None before the first decision
        self.heading = None    # radians, the last heading while moving
        self.record = None

    def positions(self, value, scene):
        """The position after one 0.4 s walk decision from the scene, and no raw speeds. Advances the planner's state."""
        if self.velocity is None:
            self.velocity, self.heading = scene.speed * np.array([np.cos(scene.heading), np.sin(scene.heading)]), scene.heading
        series, contacts = other_inputs(self.trip, self.ids, scene.site)
        j = SCORED_STEP * (len(scene.track) - 1)  # the series sample at the scene's time
        substeps, self.velocity, avoiding = walk_decision(scene.track[-1], self.velocity, scene.goal_xy, self.speed, series, contacts, j, scene.site)
        if np.linalg.norm(self.velocity) > 0:
            self.heading = float(np.arctan2(self.velocity[1], self.velocity[0]))
        self.record = {"speed_m_s": self.speed, "substeps_m": substeps.tolist(), "walk_avoiding_substeps": avoiding}
        return substeps[-1:], None

    def motion(self, value, scene, track):
        return self.heading, float(np.linalg.norm(self.velocity))

    def plan_record(self, value) -> dict:
        return {"reply": None, **self.record}
