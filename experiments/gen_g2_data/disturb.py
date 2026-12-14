"""G2's disturbance and noise drivers (C3, C4, U9). Pure; imports no simulator.

Semantics as G0's evaluator (`gen_eval/disturbance.py`, imported read-only for its constants), with the parameters of each episode
(`plan.recovery_params`) in place of G0's fixed values. The caller calls `step` once per tick, before the policy or expert acts, with
the expert's current phase, the grasp centre's xy (the midpoint of the two fingers), the target's xyz, the target's start height and
whether a close command (`close_command`) has been applied so far; it applies the returned event itself.

`Drop`: at the first tick in `lift` at which the target is `h` or more above its start, the gripper command is forced open
(`FORCED_OPEN_COMMAND`) for `d` ticks (that tick and the d-1 after it). Fires at most once.
`Move`: at the first tick, before any close command, at which the grasp centre is within `t` of the target horizontally, the target is
teleported `D` in direction `angle`; the event carries where from, and the caller places it with `Move.place`: the slot's angle
first, then, while `move_target` refuses, up to `MOVE_ANGLE_TRIES` angles redrawn uniformly from the slot's own stream
(`move_angle_stream(identity)`), D kept (controller ruling 2026-12-07: dropping refused slots would drop outer-ring starts from the move
data). An attempt whose every angle is refused is the caller's to reject (`not_fired`). Fires at most once.
`Noise`: bursts counted in ticks of the noise phases (`approach`, `descend`, `lift`, `move`) only: burst i starts after `gap` such ticks
counted from the end of burst i-1 (burst 0: from the first), and lasts `length` of them. Each burst draws one offset of 7 values
~ N(0, sigma) from the caller's stream, added to the applied arm command on every tick of the burst; never to the gripper. A tick outside
the noise phases ends a running burst early (it is recorded with the length it had), and the next gap counts from there.
"""
import math
from collections import namedtuple

import numpy as np

from experiments.gen_eval import disturbance as g0d
from experiments.gen_g2_data import plan as p
from experiments.gen_scene import levels

OPEN_THRESHOLD = g0d.OPEN_THRESHOLD
FORCED_OPEN_COMMAND = g0d.FORCED_OPEN_COMMAND
NOISE_PHASES = ("approach", "descend", "lift", "move")
ARM_JOINTS = 7
MOVE_ANGLE_TRIES = 64

Event = namedtuple("Event", "kind tick data")


def close_command(value):
    """True if an applied gripper command counts as a close command (G0's rule: at or below the open threshold)."""
    return bool(float(value) <= OPEN_THRESHOLD)


class _Once:
    kind = None

    def __init__(self, params):
        self.params = dict(params)
        self.fired, self.tick = False, None

    def _fire(self, tick):
        if self.fired:
            raise RuntimeError("a disturbance fires at most once")
        self.fired, self.tick = True, int(tick)

    def summary(self):
        return dict(disturbance=self.kind, disturbance_fired=bool(self.fired), disturbance_tick=self.tick, params=dict(self.params))


class Drop(_Once):
    kind = "drop"

    def step(self, tick, phase, grasp_xy, target_xyz, start_z, closed_seen):
        if self.fired or phase != "lift" or float(target_xyz[2]) - float(start_z) < self.params["h"]:
            return None
        self._fire(tick)
        return Event("force_open", int(tick), dict(h=self.params["h"], d=self.params["d"], rise=float(target_xyz[2]) - float(start_z)))

    def forced_open(self, tick):
        """True on the ticks at which the fired drop overrides the gripper command with FORCED_OPEN_COMMAND."""
        return bool(self.fired and self.tick <= tick < self.tick + self.params["d"])


def move_angle_stream(identity):
    """The slot's own stream of redrawn move angles."""
    return np.random.RandomState(p.seed(f"{identity}:move_angle"))


class Move(_Once):
    kind = "move"

    def __init__(self, params, angle_rng=None):
        super().__init__(params)
        self.angle_rng = angle_rng
        self.placement = None

    def step(self, tick, phase, grasp_xy, target_xyz, start_z, closed_seen):
        if self.fired or closed_seen:
            return None
        if math.hypot(grasp_xy[0] - target_xyz[0], grasp_xy[1] - target_xyz[1]) > self.params["t"]:
            return None
        self._fire(tick)
        return Event("teleport", int(tick), dict(from_xy=(float(target_xyz[0]), float(target_xyz[1])),
                                                 distance=self.params["D"], angle=self.params["angle"]))

    def forced_open(self, tick):
        return False

    def place(self, from_xy, scene_xy, rules=None):
        """Where the fired move puts the target: `move_target` at the slot's angle, else at up to MOVE_ANGLE_TRIES angles redrawn
        from `angle_rng`; None if all are refused. Records `to_xy`, `angle_used` and `angle_redraws` (0: the slot's angle)."""
        if self.angle_rng is None:
            raise ValueError("placing a move needs the slot's angle stream (move_angle_stream)")
        if not self.fired or self.placement is not None:
            raise RuntimeError("place a move once, after it fired")
        rules = levels.MOVE_RULES if rules is None else rules
        angle, redraws = float(self.params["angle"]), 0
        to = move_target(from_xy, self.params["D"], angle, scene_xy, rules)
        while to is None and redraws < MOVE_ANGLE_TRIES:
            angle, redraws = float(self.angle_rng.uniform(0.0, 2 * math.pi)), redraws + 1
            to = move_target(from_xy, self.params["D"], angle, scene_xy, rules)
        self.placement = dict(to_xy=to, angle_used=None if to is None else angle, angle_redraws=redraws)
        return to

    def summary(self):
        return {**super().summary(), **(self.placement or dict(to_xy=None, angle_used=None, angle_redraws=None))}


class Noise:
    kind = "noise"

    def __init__(self, params, rng):
        self.params = dict(params)
        self.sigma = float(params["sigma"])
        self._bursts = [tuple(int(v) for v in b) for b in params["bursts"]]
        self._rng = rng
        self._index, self._since, self._left, self._current = 0, 0, 0, None
        self._offsets = {}       # tick -> offset of the burst running at that tick
        self._record = []        # [start tick, length] of each burst as it ran

    def step(self, tick, phase, grasp_xy, target_xyz, start_z, closed_seen):
        if phase not in NOISE_PHASES:
            self._left, self._current = 0, None
            return None
        event = None
        if self._left == 0 and self._index < len(self._bursts) and self._since >= self._bursts[self._index][0]:
            length = self._bursts[self._index][1]
            self._current = self._rng.normal(0.0, self.sigma, ARM_JOINTS)
            self._left, self._since = length, 0
            self._record.append([int(tick), 0])
            event = Event("burst", int(tick), dict(index=self._index, length=length, offset=self._current.copy()))
            self._index += 1
        if self._left > 0:
            self._offsets[int(tick)] = self._current
            self._record[-1][1] += 1
            self._left -= 1
            if self._left == 0:
                self._current = None
        else:
            self._since += 1
        return event

    def offset(self, tick):
        """The 7 arm-joint offset on `tick` if a burst ran then, else None."""
        value = self._offsets.get(int(tick))
        return None if value is None else value.copy()

    def apply(self, tick, command):
        """`command` (arm joints first, gripper last) with the tick's offset added to the arm joints; a new array."""
        out = np.array(command, dtype=float, copy=True)
        value = self._offsets.get(int(tick))
        if value is not None:
            out[:ARM_JOINTS] += value
        return out

    def forced_open(self, tick):
        return False

    def summary(self):
        return dict(disturbance=self.kind, noise_bursts=[list(b) for b in self._record], params=dict(self.params))


def move_target(start_xy, distance, angle, scene_xy, rules=levels.MOVE_RULES):
    """G0's move placement (`gen_scene.levels.disturbance`) for one drawn direction, with the distance as a parameter.

    `scene_xy`: [(name, (x, y, yaw))], the target first at its start pose, then every other object. The destination is
    `start_xy + distance * (cos angle, sin angle)`; it must lie in G0's move region, outside the inner radius, and pass the first of
    `rules` (G0's `spaced`, `free`, `physical`) that accepts it. Returns (x, y), or None if it is outside the region or every rule refuses.
    """
    x, y = start_xy[0] + distance * math.cos(angle), start_xy[1] + distance * math.sin(angle)
    if not (levels.MOVE_REGION_X_M[0] <= x <= levels.MOVE_REGION_X_M[1] and levels.MOVE_REGION_Y_M[0] <= y <= levels.MOVE_REGION_Y_M[1]
            and math.hypot(x, y) >= levels.REGION_RADIUS_MIN_M):
        return None
    (name, pose), others = scene_xy[0], list(scene_xy[1:])
    for rule in rules:
        if rule([(name, (x, y, pose[2])), *others]):
            return (x, y)
    return None
