"""Browser interface: full flow over HTTP, plus the rules that keep it safe."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from facequarantine import web
from tests import test_workflow
from tests.test_workflow import FakeEngine, snapshot

image = test_workflow.WorkflowTest.image


class WebTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.engine = mock.patch.object(web, "FaceEngine", FakeEngine)
        self.engine.start()
        self.addCleanup(self.engine.stop)
        quiet = contextlib.redirect_stderr(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        self.app = web.App(self.root / "home")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), type("H", (web.Handler,), {"app": self.app}))
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_address[1]
        self.one, self.two = self.root / "one", self.root / "zwei größe"
        image(self.one / "a/me.jpg", "target")
        image(self.one / "friend.jpg", "other")
        image(self.two / "me.jpg", "target")

    def raw(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        connection.request(method, path, body, {
            "Cookie": f"fq_token={self.app.token}", "X-Face-Quarantine": "1", **(headers or {})})
        response = connection.getresponse()
        data = response.read()
        connection.close()
        return response.status, data

    def post(self, path, body, ok=200):
        code, data = self.raw("POST", path, json.dumps(body).encode())
        self.assertEqual(code, ok, data)
        return json.loads(data)

    def get(self, path):
        code, data = self.raw("GET", path)
        self.assertEqual(code, 200, data)
        return json.loads(data)

    def wait(self, state="done"):
        for _ in range(500):
            job = self.get("/api/status")
            if job["state"] != "running":
                self.assertEqual(job["state"], state, job)
                return job
            time.sleep(0.01)
        self.fail("job did not finish")

    def add_refs(self, *kinds):
        for n, kind in enumerate(kinds):
            image(self.root / "up.jpg", kind)
            self.assertEqual(self.raw("POST", f"/api/refs/add?name=p{n}.jpg", (self.root / "up.jpg").read_bytes())[0], 200)
        self.post("/api/refs/check", {})
        self.wait()

    def scan(self, *folders):
        self.add_refs("target", "target", "target", "target")
        self.post("/api/scan", {"folders": [str(f) for f in folders]})
        self.wait()
        return self.get("/api/results")["results"]

    def test_whole_flow_in_two_folders(self):
        before = snapshot(self.one), snapshot(self.two)
        results = self.scan(self.one, self.two)
        self.assertEqual([r["score"] for r in results], [1.0, 1.0, 0.4])
        previews = [self.raw("GET", f"/api/preview?id={results[0]['id']}{extra}") for extra in ("", "&face")]
        self.assertEqual([(code, data[:2]) for code, data in previews], [(200, b"\xff\xd8")] * 2)
        self.assertNotEqual(previews[0], previews[1])  # whole photo, then the face alone
        self.assertEqual((snapshot(self.one), snapshot(self.two)), before)

        self.post("/api/move", {"ids": [r["id"] for r in results if r["score"] > 0.5]})
        self.wait()
        self.assertFalse((self.one / "a/me.jpg").exists() or (self.two / "me.jpg").exists())
        self.assertTrue((self.one / "friend.jpg").exists())
        found = self.get("/api/quarantines")
        self.assertEqual([q["files"] for q in found], [1, 1])

        self.post("/api/undo", {"id": found[0]["id"]})
        self.wait()
        self.assertTrue((self.one / "a/me.jpg").exists())
        self.assertFalse((self.two / "me.jpg").exists())
        self.post("/api/delete", {"id": found[1]["id"], "confirm": "delete"}, ok=400)
        self.assertTrue((self.two / "_face_quarantine/me.jpg").exists())
        self.post("/api/delete", {"id": found[1]["id"], "confirm": "DELETE"})
        self.wait()
        self.assertFalse((self.two / "_face_quarantine/me.jpg").exists())
        self.assertEqual(self.get("/api/quarantines"), [])

    def test_only_ticked_files_move(self):
        results = self.scan(self.one, self.two)
        keep = next(r for r in results if "one" in r["path"] and r["score"] > 0.5)
        self.post("/api/move", {"ids": [r["id"] for r in results if r["id"] != keep["id"]] + [9999]})
        self.wait()
        self.assertTrue(Path(keep["path"]).exists())
        self.assertFalse((self.one / "friend.jpg").exists())

    def test_mixed_people_are_reported(self):
        # Orthogonal strangers: the fake "other" is 0.40 similar, so raise the bar.
        real = web.App.options

        def strict(app, thorough):
            a, settings = real(app, thorough)
            a.min_ref_agreement = 0.5
            return a, settings

        with mock.patch.object(web.App, "options", strict):
            self.add_refs("target", "target", "target", "other", "none")
        problems = {r["name"]: r["problem"] for r in self.get("/api/refs")["refs"]}
        self.assertEqual([problems[f"p{n}.jpg"] for n in range(3)], ["", "", ""])
        self.assertIn("different person", problems["p3.jpg"])
        self.assertIn("no face", problems["p4.jpg"])

    def test_requests_without_token_host_or_header_are_refused(self):
        for headers in ({"Cookie": ""}, {"Cookie": "fq_token=wrong"}, {"Host": f"evil.example:{self.port}"}):
            self.assertEqual(self.raw("GET", "/api/refs", headers=headers)[0], 403)
            self.assertEqual(self.raw("POST", "/api/cancel", b"{}", headers)[0], 403)
        self.assertEqual(self.raw("POST", "/api/cancel", b"{}", {"X-Face-Quarantine": ""})[0], 404)
        for path in ("/../web.py", "/api/ref-image?name=../quarantines.json", "/api/preview?id=77", "/web.py"):
            self.assertEqual(self.raw("GET", path)[0], 404, path)

    def test_upload_name_cannot_leave_folder(self):
        image(self.root / "up.jpg", "target")
        data = (self.root / "up.jpg").read_bytes()
        self.raw("POST", "/api/refs/add?name=..%2F..%2Fevil.jpg", data)
        self.raw("POST", "/api/refs/add?name=..%5C..%5Cevil.jpg", data)
        self.assertEqual({p.name for p in self.app.refs_dir.iterdir()}, {"evil.jpg", "evil-1.jpg"})
        self.assertEqual(self.raw("POST", "/api/refs/add?name=x.exe", b"x")[0], 400)

    def test_overlapping_folders_are_scanned_once(self):
        self.assertEqual(web.outermost([self.one / "a", self.one, self.one]), [self.one])
        self.assertEqual(len(self.scan(self.one, self.one / "a")), 2)

    @unittest.skipIf(sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0, "needs permissions")
    def test_read_only_folder_is_refused_before_scanning(self):
        os.chmod(self.two, 0o555)
        self.addCleanup(os.chmod, self.two, 0o755)
        self.add_refs("target")
        error = self.post("/api/scan", {"folders": [str(self.two)]}, ok=400)["error"]
        self.assertIn("Cannot write", error)
        self.post("/api/scan", {"folders": ["/"]}, ok=400)

    def test_cancel_then_continue(self):
        for n in range(60):
            image(self.one / f"many/{n}.jpg", "other")
        self.add_refs("target", "target")

        class Slow(FakeEngine):
            def faces(self, bgr):
                time.sleep(0.02)
                return super().faces(bgr)

        self.app._engine = (640, Slow())
        self.post("/api/scan", {"folders": [str(self.one)]})
        while self.get("/api/status")["done"] < 5 or self.get("/api/status")["phase"] != "Looking for faces":
            time.sleep(0.01)
        self.post("/api/scan", {"folders": [str(self.one)]}, ok=400)  # one job at a time
        self.post("/api/cancel", {})
        self.wait("cancelled")
        self.assertEqual(self.get("/api/results")["results"], [])
        self.post("/api/scan", {"folders": [str(self.one)]})
        self.wait()
        self.assertEqual(len(self.get("/api/results")["results"]), 62)


if __name__ == "__main__":
    unittest.main()
