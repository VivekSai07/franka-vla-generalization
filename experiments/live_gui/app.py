"""The live GUI web app: one page, a JSON API for the scene browser, and a websocket that carries commands in and frames and events
out. Robosuite image; `main()` serves it with uvicorn (one worker, one controller, one policy at a time). A viewer, not an evaluation.

Websocket protocol. Inbound JSON `{"cmd": <one of COMMANDS>, ...args}`. Outbound: every controller event as JSON
(`{"type": "status"|"episode_end"|"error"|"scene"|"policy", ...}`), and every new frame as a JSON `{"type": "frame", ...info}`
followed by the JPEG as a binary message. Each connection has its own sender task, which looks at the latest frame at most every
33 ms (a viewer that falls behind skips frames) and ends only its own connection if a send fails; nothing here waits on a socket
from the simulation's thread. A connection whose `Origin` header names another host:port than its `Host` is refused (1008);
a missing `Origin` (a non-browser client) is allowed.
"""
import argparse
import asyncio
import collections
import contextlib
import functools
import io
import json
import logging
import os
import queue
import sys
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from experiments.live_gui import scenes
from experiments.live_gui.controller import Controller
from experiments.live_gui.policies import REGISTRY

STATIC = Path(__file__).resolve().parent / "static"
FRAME_INTERVAL_S = 0.033
PUMP_INTERVAL_S = 0.02
INBOX_LIMIT = 1000
COMMANDS = ("load_policy", "load_g0", "load_random", "start", "pause", "resume", "stop", "restart", "instruct")
DETERMINISM_ENV = dict(CUBLAS_WORKSPACE_CONFIG=":4096:8", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "LP_NUM_THREADS")
THREADS = "7"
log = logging.getLogger(__name__)


def determinism():
    """The G0 evaluator's worker settings (`gen_eval.evaluate`): offline hubs, cuBLAS workspace, deterministic algorithms.
    Overwrites any value already set, as the evaluator does. Call before anything loads a model.

    The thread counts (OMP/MKL/LP_NUM_THREADS = 7) are not set here: they must be in place before torch is imported, which
    happens when this module is imported, so the launcher passes them as `docker -e`. This only warns when they differ."""
    os.environ.update(DETERMINISM_ENV)
    for key in THREAD_ENV:
        if os.environ.get(key) != THREADS:
            print(f"WARNING: {key}={os.environ.get(key)!r}, expected {THREADS!r} (set by the launcher before torch is imported)",
                  file=sys.stderr, flush=True)
    import torch
    torch.use_deterministic_algorithms(True)


class Hub:
    """Fans controller events out to every connected viewer; each viewer has a bounded inbox and its own sender."""

    def __init__(self, controller):
        self.controller, self.inboxes = controller, []

    def join(self):
        inbox = collections.deque(maxlen=INBOX_LIMIT)
        self.inboxes.append(inbox)
        return inbox

    def leave(self, inbox):
        self.inboxes = [i for i in self.inboxes if i is not inbox]

    async def pump(self):
        while True:
            while True:
                try:
                    event = self.controller.events.get_nowait()
                except queue.Empty:
                    break
                for inbox in list(self.inboxes):
                    inbox.append(event)
            await asyncio.sleep(PUMP_INTERVAL_S)

    async def send_loop(self, socket, inbox):
        last = None
        try:
            while True:
                while inbox:
                    await socket.send_json(inbox.popleft())
                frame = self.controller.latest_frame
                if frame is not None and frame["seq"] != last:
                    last = frame["seq"]
                    await socket.send_json(dict(type="frame", **frame["info"]))
                    await socket.send_bytes(frame["jpeg"])
                await asyncio.sleep(FRAME_INTERVAL_S)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log.info("live GUI: dropping a viewer (%s: %s)", type(error).__name__, error)
            with contextlib.suppress(Exception):
                await socket.close()
        finally:
            self.leave(inbox)


def _filtered(rows, axis=None, level=None, obj=None, bin_colour=None, outcome=None):
    def keep(row):
        if outcome == "success" and not row["task_success"]:
            return False
        if outcome == "failure" and row["task_success"]:
            return False
        if outcome not in (None, "", "success", "failure") and row["cause"] != outcome:
            return False
        return all(not want or str(row[key]) == want for key, want in (("axis", axis), ("level", level), ("object", obj),
                                                                       ("bin", bin_colour)))
    return [row for row in rows if keep(row)]


@functools.lru_cache(maxsize=64)
def _poster(video):
    """JPEG bytes of a recorded video's first frame, or None if it cannot be decoded."""
    try:
        import av
        with av.open(video) as container:
            frame = next(container.decode(video=0))
        buffer = io.BytesIO()
        frame.to_image().save(buffer, format="JPEG", quality=85)
        return buffer.getvalue()
    except Exception:
        return None


def create_app(controller, campaign=scenes.DEFAULT_CAMPAIGN):
    hub = Hub(controller)
    index_cache = {}

    def g0_rows():
        if "rows" not in index_cache:
            index_cache["rows"] = scenes.g0_index(campaign)
        return index_cache["rows"]

    @contextlib.asynccontextmanager
    async def lifespan(_):
        pump = asyncio.create_task(hub.pump())
        try:
            yield
        finally:
            pump.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pump

    app = FastAPI(title="live GUI (viewer, not an evaluation)", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/api/policies")
    def policies():
        loaded = getattr(controller, "policy_key", None)
        return [dict(key=s.key, label=s.label, description=s.description, loaded=s.key == loaded) for s in REGISTRY.values()]

    @app.get("/api/g0")
    def g0(axis: str = None, level: str = None, object: str = None, bin: str = None, outcome: str = None):  # noqa: A002
        rows = _filtered(g0_rows(), axis, level, object, bin, outcome)
        return [{k: v for k, v in row.items() if k != "folder"} for row in rows]

    @app.get("/api/g0/{ordinal}/video")
    def g0_video(ordinal: int):
        rows = [row for row in g0_rows() if row["ordinal"] == ordinal]
        video = Path(rows[0]["folder"]) / "cameras.mp4" if rows else None
        if video is None or not video.is_file():
            raise HTTPException(404, f"no recorded video for trial {ordinal}")
        return FileResponse(video, media_type="video/mp4")

    @app.get("/api/g0/{ordinal}/poster")
    def g0_poster(ordinal: int):
        rows = [row for row in g0_rows() if row["ordinal"] == ordinal]
        jpeg = _poster(str(Path(rows[0]["folder"]) / "cameras.mp4")) if rows else None
        if jpeg is None:
            raise HTTPException(404, f"no poster for trial {ordinal}")
        return Response(jpeg, media_type="image/jpeg")

    def execute(message):
        cmd = message.get("cmd")
        if cmd == "load_policy":
            controller.load_policy(message["key"])
        elif cmd == "load_g0":
            controller.load_scene(scenes.g0_scene(campaign, int(message["ordinal"])))
        elif cmd == "load_random":
            controller.load_scene(scenes.random_scene(int(message["seed"])))
        elif cmd in ("start", "instruct"):
            getattr(controller, cmd)(message.get("mode", "template"), message.get("object"), message.get("bin"),
                                     message.get("text"))
        elif cmd in ("pause", "resume", "stop", "restart"):
            getattr(controller, cmd)()
        else:
            raise ValueError(f"unknown command {cmd!r}; expected one of {COMMANDS}")

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        origin = socket.headers.get("origin")
        if origin is not None and urlsplit(origin).netloc != socket.headers.get("host"):
            await socket.close(code=1008)
            return
        await socket.accept()
        inbox = hub.join()
        inbox.append(controller.snapshot())
        sender = asyncio.create_task(hub.send_loop(socket, inbox))
        try:
            while True:
                text = await socket.receive_text()
                try:
                    await asyncio.to_thread(execute, json.loads(text))
                except Exception as error:
                    controller.events.put(dict(type="error", message=f"{type(error).__name__}: {error}"))
        except WebSocketDisconnect:
            pass
        except Exception as error:
            log.info("live GUI: viewer receive ended (%s: %s)", type(error).__name__, error)
        finally:
            sender.cancel()
            hub.leave(inbox)

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description="Live GUI: watch a trained policy in the props scene (a viewer, not an evaluation)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--out", default="/out")
    parser.add_argument("--campaign", default=str(scenes.DEFAULT_CAMPAIGN))
    args = parser.parse_args(argv)
    determinism()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn
    uvicorn.run(create_app(Controller(Path(args.out)), campaign=Path(args.campaign)), host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
