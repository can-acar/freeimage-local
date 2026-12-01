import base64
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

OUT_DIR = Path(tempfile.mkdtemp(prefix="fi-test-out-"))
os.environ["FI_OUT"] = str(OUT_DIR)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ui"))

import serve  # noqa: E402
from PIL import Image  # noqa: E402


def touch(*names: str) -> None:
    for name in names:
        (OUT_DIR / name).write_bytes(b"x")


class OutputFilesTest(unittest.TestCase):
    def setUp(self):
        for p in OUT_DIR.iterdir():
            p.unlink()

    def test_delete_rejects_ids_that_leave_outputs(self):
        for bad in ("../x", "a/b", "..", ""):
            with self.assertRaises(ValueError, msg=bad):
                serve.delete_output_item({"id": bad})

    def test_delete_removes_only_that_items_files(self):
        touch("a.json", "a.glb", "a.texture.png", "a.orm.png", "b.json", "b.png", "cli-only.png")
        serve.delete_output_item({"id": "a"})
        self.assertEqual(sorted(p.name for p in OUT_DIR.iterdir()), ["b.json", "b.png", "cli-only.png"])

    def test_clear_keeps_files_without_history_entry(self):
        (OUT_DIR / "a.json").write_text(json.dumps({"glb_url": "/outputs/a.glb"}))
        touch("a.glb", "a.rgba.png", "cli-only.png")
        serve.clear_outputs()
        self.assertEqual([p.name for p in OUT_DIR.iterdir()], ["cli-only.png"])

    def test_save_matid_rejects_bad_id_and_writes_inside_outputs(self):
        buf = io.BytesIO()
        Image.new("RGBA", (4, 4), (255, 0, 0, 255)).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        with self.assertRaises(ValueError):
            serve.save_matid_for_item({"id": "../evil", "matid_base64": b64})
        serve.save_matid_for_item({"id": "item1", "matid_base64": b64})
        self.assertTrue((OUT_DIR / "item1.matid.png").is_file())
        self.assertFalse((OUT_DIR.parent / "evil.matid.png").exists())


class RequestGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = serve.ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def request(self, method: str, path: str, host: str, ctype: str = "application/json") -> int:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(method, path, body=b"{}", headers={"Host": host, "Content-Type": ctype})
        status = conn.getresponse().status
        conn.close()
        return status

    def test_foreign_host_is_refused(self):
        self.assertEqual(self.request("GET", "/api/history", "evil.example"), 403)
        self.assertEqual(self.request("POST", "/api/clear-outputs", f"evil.example:{self.port}"), 403)

    def test_non_json_post_is_refused(self):
        self.assertEqual(self.request("POST", "/api/clear-outputs", f"localhost:{self.port}", "text/plain"), 415)

    def test_local_json_request_is_served(self):
        self.assertEqual(self.request("GET", "/api/history", f"127.0.0.1:{self.port}"), 200)


if __name__ == "__main__":
    unittest.main()
