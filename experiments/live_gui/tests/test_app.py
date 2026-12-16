"""The live GUI web app: routes, the G0 filter, and the websocket fan-out. A stub controller; no simulation, no policy."""
import asyncio
import io
import json
import os
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import torch
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient

from experiments.gen_eval import protocol
from experiments.live_gui import app as app_module


class StubController:
    """Publishes a new frame every 10 ms from its own thread and records the commands it gets."""

    def __init__(self):
        self.events, self.latest_frame, self.calls, self.alive = queue.Queue(), None, [], True
        self.thread = threading.Thread(target=self._frames, daemon=True)
        self.thread.start()

    def _frames(self):
        seq = 0
        while self.alive:
            seq += 1
            self.latest_frame = dict(seq=seq, jpeg=b"\xff\xd8" + seq.to_bytes(4, "big"), info=dict(tick=seq))
            time.sleep(0.01)

    def snapshot(self):
        return dict(type="status", state="idle")

    def __getattr__(self, name):
        if name not in app_module.COMMANDS and name not in ("load_scene",):
            raise AttributeError(name)
        return lambda *args, **kwargs: self.calls.append((name, args, kwargs))


def fake_campaign(root):
    stage = protocol.stage_dir(root, "A4", "benchmark", 189290)
    for ordinal, axis, level, success in ((1, "nominal", "nominal", True), (2, "distractors", "three", False),
                                          (3, "distractors", "five", True), (4, "lighting", "dark", True)):
        folder = stage / f"trial_{ordinal:04d}_x"
        folder.mkdir(parents=True)
        (folder / "episode.json").write_text(json.dumps(dict(
            ordinal=ordinal, layout_id=f"l{ordinal}", axis=axis, level=level, object="milk", bin="blue",
            instruction="put the milk in the blue bin", task_success=success, ticks=100 + ordinal,
            cause="success" if success else "timeout")))
        (folder / "cameras.mp4").write_bytes(b"video" + bytes([ordinal]))
    return root


class AppCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.controller = StubController()
        self.addCleanup(setattr, self.controller, "alive", False)
        self.client = TestClient(app_module.create_app(self.controller, campaign=fake_campaign(Path(self.tmp.name))))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)


def receive_frame(socket):
    """The next binary frame, skipping JSON messages."""
    while True:
        message = socket.receive()
        if message.get("bytes") is not None:
            return message["bytes"]


class Routes(AppCase):
    def test_index_and_policies_serve(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        for label in ("not an evaluation", "untrained wording", "training-distribution look · unverified layout", "held out"):
            self.assertIn(label, page.text)
        policies = self.client.get("/api/policies").json()
        self.assertEqual([p["key"] for p in policies], ["g2_189290"])
        font = self.client.get("/static/fonts/plex-sans-400.woff2")
        self.assertEqual(font.status_code, 200)
        self.assertEqual(font.content[:4], b"wOF2")

    def test_g0_filter(self):
        rows = self.client.get("/api/g0", params=dict(axis="distractors")).json()
        self.assertEqual([r["ordinal"] for r in rows], [2, 3])
        self.assertEqual({r["axis"] for r in rows}, {"distractors"})
        rows = self.client.get("/api/g0", params=dict(axis="distractors", outcome="success")).json()
        self.assertEqual([r["ordinal"] for r in rows], [3])
        self.assertEqual(len(self.client.get("/api/g0").json()), 4)
        video = self.client.get("/api/g0/4/video")
        self.assertEqual((video.status_code, video.content), (200, b"video\x04"))
        self.assertEqual(self.client.get("/api/g0/9/video").status_code, 404)
        self.assertEqual(self.client.get("/api/g0/4/poster").status_code, 404)  # the fixture's video is not decodable


class Socket(AppCase):
    def test_ws_forwards_commands_and_events(self):
        with self.client.websocket_connect("/ws") as socket:
            socket.send_json(dict(cmd="start", mode="template", object="milk", bin="blue"))
            socket.send_json(dict(cmd="pause"))
            self.controller.events.put(dict(type="episode_end", outcome="success"))
            received = []
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and not any(m.get("type") == "episode_end" for m in received):
                message = socket.receive()
                if message.get("text") is not None:
                    received.append(json.loads(message["text"]))
            self.assertIn(dict(type="episode_end", outcome="success"), received)
            self.assertIsInstance(receive_frame(socket), bytes)
            socket.send_json(dict(cmd="bogus"))
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                message = socket.receive()
                if message.get("text") is not None and json.loads(message["text"])["type"] == "error":
                    break
            else:
                self.fail("no error event for an unknown command")
        self.assertEqual(self.controller.calls[:2], [("start", ("template", "milk", "blue", None), {}), ("pause", (), {})])

    def test_a_dead_socket_does_not_stop_the_controller(self):
        """Review Focus 3: a tab closed mid-stream drops only that tab; the other keeps getting frames, the sim keeps running."""
        with self.client.websocket_connect("/ws") as first, self.client.websocket_connect("/ws") as second:
            receive_frame(first)
            receive_frame(second)
            first.close()
            seqs = [int.from_bytes(receive_frame(second)[2:], "big") for _ in range(5)]
            self.assertEqual(seqs, sorted(set(seqs)))
            self.assertTrue(self.controller.thread.is_alive())

    def test_origin_check(self):
        """A same-origin page and a client with no Origin connect; a foreign page is refused with 1008."""
        for headers in (dict(origin="http://testserver"), {}):
            with self.client.websocket_connect("/ws", headers=headers) as socket:
                self.assertEqual(json.loads(socket.receive_text())["type"], "status")
        with self.assertRaises(WebSocketDisconnect) as refused:
            with self.client.websocket_connect("/ws", headers=dict(origin="http://evil.example")):
                pass
        self.assertEqual(refused.exception.code, 1008)

    def test_a_failed_send_ends_only_its_sender(self):
        class Broken:
            closed = False

            async def send_json(self, message):
                raise RuntimeError("socket gone")

            async def send_bytes(self, data):
                raise RuntimeError("socket gone")

            async def close(self):
                self.closed = True

        broken = Broken()
        hub = app_module.Hub(self.controller)
        inbox = hub.join()
        inbox.append(dict(type="status", state="idle"))
        asyncio.run(asyncio.wait_for(hub.send_loop(broken, inbox), 5))
        self.assertTrue(broken.closed)
        self.assertEqual(hub.inboxes, [])
        self.assertTrue(self.controller.thread.is_alive())


class Determinism(unittest.TestCase):
    def setUp(self):
        before = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(torch.use_deterministic_algorithms, before)

    def test_determinism_sets_the_evaluators_settings(self):
        with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "0", "CUBLAS_WORKSPACE_CONFIG": ":16:8"}, clear=False):
            for key in ("TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
                os.environ.pop(key, None)
            torch.use_deterministic_algorithms(False)
            with mock.patch("sys.stderr", new_callable=io.StringIO):
                app_module.determinism()
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")      # overwritten, as the evaluator does
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual((os.environ["TRANSFORMERS_OFFLINE"], os.environ["HF_DATASETS_OFFLINE"]), ("1", "1"))
            self.assertTrue(torch.are_deterministic_algorithms_enabled())

    def test_determinism_warns_when_thread_counts_are_not_seven(self):
        threads = {"OMP_NUM_THREADS": "7", "MKL_NUM_THREADS": "4", "LP_NUM_THREADS": "7"}
        with mock.patch.dict(os.environ, threads, clear=False), mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            app_module.determinism()
        self.assertIn("MKL_NUM_THREADS", err.getvalue())
        self.assertNotIn("OMP_NUM_THREADS", err.getvalue())
        self.assertNotIn("LP_NUM_THREADS", err.getvalue())
        with mock.patch.dict(os.environ, dict(threads, MKL_NUM_THREADS="7"), clear=False), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            app_module.determinism()
        self.assertEqual(err.getvalue(), "")

if __name__ == "__main__":
    unittest.main()
