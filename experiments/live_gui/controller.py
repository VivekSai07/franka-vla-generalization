"""The live GUI controller: one worker thread runs episodes of a loaded policy in a loaded scene. Robosuite image.

Every command returns at once and reports through `events` (a `queue.Queue` of dicts) and `latest_frame`
(`dict(seq, jpeg, info)`, overwritten each tick, so a frame no one reads is simply replaced). At most one thread ever steps the
simulation: the worker is started under `lock`, only while none is busy, and an instruction given mid-episode is handed to the
running worker, which stops its episode and runs the continuation itself. That is also what keeps `policies.raw_instruction`
(which rebinds a module global for the duration of a call) safe. Episodes are saved under `<out_root>/<session>/<NNN>/`, and each
instruction used is appended to `<session>/instructions.jsonl`. A viewer, not an evaluation.
"""
import io
import json
import logging
import queue
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from experiments.gen_eval import scenes as g0_scenes
from experiments.gen_scene.conditions import Condition
from experiments.live_gui.policies import REGISTRY, LivePolicy, RawInstructionAdapter, validate_raw
from experiments.live_gui.session import INSTRUCTION_MODES, continuation, run_episode
from experiments.props_p2_data.plan import BIN_COLOURS, HELD_OUT_PAIRS, OBJECTS, instruction
from experiments.props_scene.constants import SUCCESS_TICKS

DEFAULT_POLICY = "g2_189290"
WORKER_NAME = "live-gui-worker"
RENDER_SIZE = 512
JPEG_QUALITY = 80
log = logging.getLogger(__name__)


def jpeg_of(images):
    """The two cameras side by side, as JPEG bytes."""
    buffer = io.BytesIO()
    Image.fromarray(np.concatenate(images, axis=1)).save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


class Controller:
    def __init__(self, out_root, policy_factory=LivePolicy, default_policy=DEFAULT_POLICY):
        self.out_root, self.policy_factory, self.default_policy = Path(out_root), policy_factory, default_policy
        self.events, self.latest_frame, self.lock = queue.Queue(), None, threading.Lock()
        self.policy, self.policy_key = None, None
        self.scene = self.model = self.data = self.resolved = self.condition = None
        self.last_trial = self.last_folder = None
        self.session_dir, self.episode_count = None, 0
        self._busy, self._worker, self._pending = False, None, None
        self._fresh, self._index = False, 0
        self._stop, self._running = threading.Event(), threading.Event()
        self._running.set()
        self._episode = None
        self._seq, self._paused_seconds = 0, 0.0

    # ---- reporting

    def _emit(self, kind, **fields):
        self.events.put(dict(type=kind, **fields))

    def _error(self, message):
        log.warning("live GUI: %s", message)
        self._emit("error", message=message)
        return False

    def snapshot(self):
        """The current state, for a viewer that has just connected."""
        episode = self._episode
        return dict(type="status", state=self._state(), policy=self.policy_key, scene=self._scene_summary(),
                    episode=None if episode is None else episode["folder"],
                    instruction=None if episode is None else episode["trial"]["instruction"])

    def _state(self):
        if not self._busy:
            return "idle"
        if self._episode is None:
            return "busy"
        return "paused" if not self._running.is_set() else "running"

    def _scene_summary(self):
        if self.scene is None:
            return None
        scene, trial = self.scene, self.scene["trial"]
        return dict(source=scene["source"], label=scene["label"], seed_used=scene["seed_used"], recorded=scene["recorded"],
                    ordinal=trial.get("ordinal"), object=trial["object"], bin=trial["bin"], instruction=trial["instruction"],
                    max_ticks=trial["max_ticks"], objects=self.objects_in_scene(), bins=list(BIN_COLOURS),
                    held_out=[list(pair) for pair in HELD_OUT_PAIRS])

    def objects_in_scene(self):
        if self.resolved is None:
            return []
        return [name for name in self.resolved["names"] if name in OBJECTS]

    # ---- the worker

    def _launch(self, job):
        """Run `job` (then any pending job) in the one worker thread; call with `lock` held and no worker busy."""
        self._busy = True
        self._stop.clear()
        self._running.set()
        self._worker = threading.Thread(target=self._work, args=(job,), name=WORKER_NAME, daemon=True)
        self._worker.start()

    def _work(self, job):
        while job is not None:
            try:
                job()
            except Exception as error:
                log.exception("live GUI worker job failed")
                self._error(f"{type(error).__name__}: {error}")
            with self.lock:
                job, self._pending = self._pending, None
                self._stop.clear()
                self._running.set()
                if job is None:
                    self._busy = False
        self._emit("status", state="idle")

    def join(self, timeout=None):
        """Wait until the worker is idle; True if it is."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while self._busy:
            if deadline is not None and time.monotonic() > deadline:
                return False
            time.sleep(0.02)
        return True

    # ---- commands

    def load_policy(self, key):
        if key not in REGISTRY:
            return self._error(f"unknown policy {key!r}")
        with self.lock:
            if self._busy:
                return self._error("cannot load a policy while an episode is running")
            self._launch(lambda: self._load_policy(key))
        return True

    def _load_policy(self, key):
        if self.policy is not None:
            previous, self.policy, self.policy_key = self.policy, None, None
            previous.close()
        self._emit("policy", key=key, label=REGISTRY[key].label, state="loading")
        self.policy = self.policy_factory(REGISTRY[key])
        self.policy_key = key
        self._emit("policy", key=key, label=REGISTRY[key].label, state="loaded")

    def load_scene(self, scene):
        """Restore `scene` (`gen_eval.scenes.restore`) as the current scene; refused while the worker is busy."""
        with self.lock:
            if self._busy:
                return self._error("cannot load a scene while an episode is running")
            try:
                condition = Condition.from_dict(scene["trial"]["condition"])
                model, data, resolved = g0_scenes.restore(scene["layout"], condition)
            except Exception as error:
                return self._error(f"scene failed to restore: {type(error).__name__}: {error}")
            self.scene, self.condition, self.model, self.data, self.resolved = scene, condition, model, data, resolved
            self.last_trial = self.last_folder = None
            self._fresh, self._index = True, 0
        self._emit("scene", **self._scene_summary())
        return True

    def _request(self, mode, obj, bin_colour, text):
        """(mode, object, bin, instruction) after checks; raises ValueError."""
        if mode not in INSTRUCTION_MODES:
            raise ValueError(f"mode must be one of {INSTRUCTION_MODES}")
        if obj not in self.objects_in_scene():
            raise ValueError(f"{obj!r} is not in this scene ({self.objects_in_scene()})")
        if bin_colour not in BIN_COLOURS:
            raise ValueError(f"bin must be one of {BIN_COLOURS}")
        return mode, obj, bin_colour, (validate_raw(text or "") if mode == "raw" else instruction(obj, bin_colour))

    def start(self, mode, obj, bin_colour, text=None):
        """A first episode from the scene's initial state (restored again if an episode has moved it)."""
        with self.lock:
            if self.scene is None:
                return self._error("no scene is loaded")
            if self._busy:
                return self._error("an episode is already running")
            try:
                request = self._request(mode, obj, bin_colour, text)
            except ValueError as error:
                return self._error(str(error))
            self._launch(lambda: self._run("first", request))
        return True

    def restart(self):
        """Restore the scene and run its own trial exactly; a running episode is stopped first."""
        with self.lock:
            if self.scene is None:
                return self._error("no scene is loaded")
            job = lambda: self._run("trial", None)  # noqa: E731
            if self._busy:
                if self._episode is None:
                    return self._error("busy loading; try again when it is done")
                self._pending = job
                self._halt()
            else:
                self._launch(job)
        return True

    def instruct(self, mode, obj, bin_colour, text=None):
        """A new instruction: mid-episode, stop and continue from the current state; after an episode, continue from it."""
        with self.lock:
            if self.scene is None:
                return self._error("no scene is loaded")
            try:
                request = self._request(mode, obj, bin_colour, text)
            except ValueError as error:
                return self._error(str(error))
            kind = "first" if self._fresh and self.last_folder is None else "continuation"
            job = lambda: self._run(kind, request)  # noqa: E731
            if self._busy:
                if self._episode is None:
                    return self._error("busy loading; try again when it is done")
                self._pending = lambda: self._run("continuation", request)
                self._halt()
            else:
                self._launch(job)
        return True

    def pause(self):
        if self._episode is None:
            return self._error("no episode is running")
        self._running.clear()
        self._emit("status", state="paused", episode=self._episode["folder"])
        return True

    def resume(self):
        if self._episode is None:
            return self._error("no episode is running")
        self._running.set()
        self._emit("status", state="running", episode=self._episode["folder"])
        return True

    def stop(self):
        with self.lock:
            self._pending = None
            if not self._busy:
                return False
            self._halt()
        return True

    def _halt(self):
        self._stop.set()
        self._running.set()

    # ---- one episode, in the worker thread

    def _poll(self):
        if not self._running.is_set() and not self._stop.is_set():
            paused = time.monotonic()
            while not self._running.wait(0.05):
                pass
            self._paused_seconds += time.monotonic() - paused
        return "stop" if self._stop.is_set() else None

    def _plan(self, kind, request):
        """(trial, resolved, disturb) for the next episode."""
        scene_trial = self.scene["trial"]
        if kind == "trial" or (kind == "first" and request == ("template", scene_trial["object"], scene_trial["bin"],
                                                              scene_trial["instruction"])):
            return dict(scene_trial, parent=None, disturb=True), self.resolved, True
        mode, obj, bin_colour, text = request
        trial, resolved = continuation(scene_trial, self.resolved, obj, bin_colour, text, mode, self._index)
        trial.update(parent=self.last_folder if kind == "continuation" else None, disturb=False)
        return trial, resolved, False

    def _ensure_policy(self):
        if self.policy is None:
            self._load_policy(self.default_policy)

    def _next_folder(self):
        if self.session_dir is None:
            self.session_dir = self.out_root / time.strftime("%Y%m%d_%H%M%S")
        folder = self.session_dir / f"{self.episode_count:03d}"
        folder.mkdir(parents=True, exist_ok=False)
        self.episode_count += 1
        return folder

    def _log_instruction(self, folder, trial):
        line = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), episode=folder.name, mode=trial.get("instruction_mode", "template"),
                    text=trial["instruction"], object=trial["object"], bin=trial["bin"])
        with open(self.session_dir / "instructions.jsonl", "a") as log_file:
            log_file.write(json.dumps(line) + "\n")

    def _run(self, kind, request):
        self._ensure_policy()
        if kind in ("first", "trial"):
            if not self._fresh:
                self.model, self.data, self.resolved = g0_scenes.restore(self.scene["layout"], self.condition)
            self._fresh, self._index, self.last_folder = True, 0, None
        trial, resolved, disturb = self._plan(kind, request)
        folder = self._next_folder()
        self._log_instruction(folder, trial)
        adapter = RawInstructionAdapter(self.policy) if trial.get("instruction_mode") == "raw" else self.policy
        self._paused_seconds, frame_clock = 0.0, {}
        self._episode = dict(folder=folder.name, trial=trial)
        target_id = self.model.body(f"prop_{trial['object']}").id
        start_z = float(self.data.xpos[target_id][2])
        other_ids = [self.model.body(f"prop_{name}").id for name in resolved["names"] if name != trial["object"]]
        other_start = [float(self.data.xpos[i][2]) for i in other_ids]

        def on_frame(images, info):
            try:
                now, paused = time.monotonic(), self._paused_seconds
                previous = frame_clock.get("at")
                seconds = None if previous is None or info["tick"] == frame_clock["tick"] else \
                    now - previous[0] - (paused - previous[1])
                frame_clock.update(at=(now, paused), tick=info["tick"])
                gripper = info["gripper_open"]
                self._seq += 1
                self.latest_frame = dict(seq=self._seq, jpeg=jpeg_of(images), info=dict(
                    tick=int(info["tick"]), sim_seconds=float(info["sim_seconds"]), wall_seconds_per_tick=seconds,
                    instruction=info["instruction"], gripper_open=None if gripper is None else bool(gripper),
                    streak=int(info["streak"]), streak_needed=SUCCESS_TICKS, max_ticks=trial["max_ticks"], episode=folder.name,
                    mode=trial.get("instruction_mode", "template"), judged_against=[trial["object"], trial["bin"]],
                    lift_m=float(self.data.xpos[target_id][2]) - start_z,
                    other_lift_m=max((float(self.data.xpos[i][2]) - z for i, z in zip(other_ids, other_start)), default=0.0)))
            except Exception:
                log.exception("live GUI: frame callback failed; the episode continues")

        self._emit("status", state="running", episode=folder.name, instruction=trial["instruction"],
                   mode=trial.get("instruction_mode", "template"), judged_against=[trial["object"], trial["bin"]],
                   parent=trial["parent"], disturb=disturb)
        try:
            with mujoco.Renderer(self.model, height=RENDER_SIZE, width=RENDER_SIZE) as renderer:
                result = run_episode(adapter, self.policy.state_builder, self.model, self.data, resolved, renderer, trial, folder,
                                     self.condition, on_frame=on_frame, poll=self._poll, disturb=disturb)
        finally:
            self._episode = None
            self._fresh, self._index, self.last_folder = False, self._index + 1, folder.name
        self.last_trial = result
        self._emit("episode_end", outcome=result["outcome"], task_success=result["task_success"], ticks=result["ticks"],
                   cause=result["cause"], folder=folder.name, parent=result["parent"], instruction=result["instruction"],
                   judged_against=result["judged_against"], mode=result.get("instruction_mode", "template"),
                   max_ticks=result["max_ticks"], disturbance_fired=result["disturbance_fired"],
                   disturbance_tick=result["disturbance_tick"], first_lifted=result["first_lifted"],
                   recorded_match=self._recorded_match(disturb, result))

    def _recorded_match(self, exact, result):
        """For the scene's own trial run exactly, how the episode compares with the recorded one; otherwise None."""
        recorded = self.scene.get("recorded") if exact else None
        if not recorded or result["outcome"] == "interrupted":
            return None
        keys = ("outcome", "task_success", "ticks", "cause")
        return dict(recorded={k: recorded[k] for k in keys}, equal=all(result[k] == recorded[k] for k in keys))
