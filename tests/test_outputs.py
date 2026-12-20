import base64
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path

OUT_DIR = Path(tempfile.mkdtemp(prefix="fi-test-out-"))
os.environ["FI_OUT"] = str(OUT_DIR)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ui"))

import serve  # noqa: E402
from PIL import Image  # noqa: E402


def touch(*names: str) -> None:
    for name in names:
        (OUT_DIR / name).write_bytes(b"x")


def concept_then_sheet(draw_sheet, draw_concept=None, calls=None):
    def fake(prompt, w, h, steps, seed, init_image=None, mask=None, strength=None, control=None):
        if calls is not None:
            calls.append({"size": (w, h), "init": init_image, "mask": mask, "strength": strength})
        if mask is None:
            return (draw_concept(w, h) if draw_concept else draw_sheet(3 * w, h).crop((0, 0, w, h))), serve.SD_ENGINE_LABEL
        return draw_sheet(w, h), serve.SD_ENGINE_LABEL

    return fake


class OutputFilesTest(unittest.TestCase):
    def setUp(self):
        for p in OUT_DIR.iterdir():
            p.unlink()

    def test_view_sheet_splits_into_concept_rear_and_side_images(self):
        calls = []

        def red_concept(w, h):
            concept = Image.new("RGB", (w, h), "white")
            concept.paste((200, 40, 40), (w // 20, 2 * h // 5, 19 * w // 20, 3 * h // 5))
            return concept

        def sheet(w, h):
            p = w // 3
            sheet = Image.new("RGB", (w, h), "white")
            sheet.paste((200, 40, 40), (16, 200, p - 16, 312))
            sheet.paste((40, 40, 200), (p + 156, 156, 2 * p - 156, 356))
            sheet.paste((40, 200, 40), (2 * p - 100, 290, 3 * p - 20, 350))
            return sheet

        with mock.patch.object(serve, "render_2d", side_effect=concept_then_sheet(sheet, red_concept, calls)):
            meta = serve.generate_2d_image({"prompt": "battlecruiser", "width": 1024, "height": 1024, "seed": 7, "rear_view": True})
        self.assertEqual([c["size"] for c in calls], [(1024, 1024), (1920, 640)])
        locked = calls[1]
        self.assertEqual(locked["strength"], 1.0)
        self.assertEqual(locked["init"].crop((0, 0, 640, 640)).tobytes(), serve.fit_panel(red_concept(1024, 1024), 640).tobytes())
        self.assertEqual(locked["mask"].crop((0, 0, 640, 640)).getextrema(), (0, 0))
        self.assertEqual(locked["mask"].crop((640, 0, 1920, 640)).getextrema(), (255, 255))
        views = {v: Image.open(OUT_DIR / f"{meta['id']}.{v}.png") for v in ("rear", "side")}
        with Image.open(OUT_DIR / meta["name"]) as front:
            self.assertEqual(front.size, (1024, 1024))
            self.assertEqual(front.getpixel((512, 512)), (200, 40, 40))
        self.assertEqual(views["rear"].getpixel((320, 320)), (40, 40, 200))
        self.assertEqual(views["side"].getpixel((320, 320)), (40, 200, 40))
        for img in views.values():
            img.close()
        self.assertEqual(meta["rear_url"], f"/outputs/{meta['id']}.rear.png")
        self.assertEqual(meta["side_url"], f"/outputs/{meta['id']}.side.png")
        for view in ("rear", "side"):
            hit = serve.resolve_view_image(meta["url"], view)
            self.assertIsNotNone(hit)
            hit.close()
        serve.delete_output_item({"id": meta["id"]})
        self.assertFalse((OUT_DIR / f"{meta['id']}.rear.png").exists())
        self.assertFalse((OUT_DIR / f"{meta['id']}.side.png").exists())
        self.assertFalse((OUT_DIR / f"{meta['id']}.sheet.png").exists())

    def test_rear_view_drops_a_rear_panel_that_repeats_the_front_view(self):
        def same_twice(w, h):
            sheet = Image.new("RGB", (w, h), "white")
            for x0 in (0, w // 3, 2 * w // 3):
                sheet.paste((120, 120, 120), (x0 + 40, 180, x0 + w // 3 - 40, 330))
            return sheet

        with mock.patch.object(serve, "render_2d", side_effect=concept_then_sheet(same_twice)):
            meta = serve.generate_2d_image({"prompt": "cruiser", "width": 512, "height": 512, "seed": 8, "rear_view": True})
        self.assertIsNone(meta["rear_url"])
        self.assertIsNone(meta["side_url"])
        self.assertFalse((OUT_DIR / f"{meta['id']}.rear.png").exists())

    def test_view_sheet_swaps_a_side_profile_drawn_in_the_middle(self):
        def swapped(w, h):
            p = w // 3
            sheet = Image.new("RGB", (w, h), "white")
            sheet.paste((200, 40, 40), (40, 150, p - 40, 400))
            sheet.paste((40, 200, 40), (p + 10, 280, 2 * p - 10, 340))
            sheet.paste((40, 40, 200), (2 * p + 150, 180, 3 * p - 150, 380))
            return sheet

        with mock.patch.object(serve, "render_2d", side_effect=concept_then_sheet(swapped)):
            meta = serve.generate_2d_image({"prompt": "cruiser", "width": 640, "height": 640, "seed": 11, "rear_view": True})
        with Image.open(OUT_DIR / f"{meta['id']}.rear.png") as rear, Image.open(OUT_DIR / f"{meta['id']}.side.png") as side:
            self.assertEqual(rear.getpixel((320, 320)), (40, 40, 200))
            self.assertEqual(side.getpixel((320, 320)), (40, 200, 40))

    def test_sd_server_is_stopped_for_3d_and_restarted_for_2d(self):
        import socket
        import subprocess

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        fake = OUT_DIR / "fake_sd.py"
        fake.write_text(
            "import http.server, sys\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    def do_GET(self):\n"
            "        self.send_response(200); self.end_headers(); self.wfile.write(b'[]')\n"
            "    def log_message(self, *a): pass\n"
            "http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()\n"
        )
        cmd = [sys.executable, str(fake), str(port)]
        first = subprocess.Popen(cmd)
        threading.Thread(target=first.wait, daemon=True).start()
        with mock.patch.multiple(serve, SD_URL=f"http://127.0.0.1:{port}", SD_CMD=cmd, SD_CONTROLNET="cn.safetensors", _SD_CONTROL=False, _SD_PID=first.pid, _SD_PROC=None):
            try:
                for _ in range(100):
                    if serve.check_sd_server():
                        break
                    time.sleep(0.05)
                serve.unload_models(hunyuan=False, sf3d=False, rembg=False, zimage=True)
                self.assertIsNotNone(first.poll())
                self.assertFalse(serve.check_sd_server())
                self.assertTrue(serve.ensure_sd_server())
                restarted = serve._SD_PROC
                self.assertNotEqual(restarted.pid, first.pid)
                self.assertTrue(serve.ensure_sd_server(control=True))
                with_control = serve._SD_PROC
                self.assertIsNotNone(restarted.poll())
                self.assertEqual(with_control.args[-2:], ["--control-net", "cn.safetensors"])
                self.assertTrue(serve.ensure_sd_server(control=True))
                self.assertIs(serve._SD_PROC, with_control)
                self.assertTrue(serve.ensure_sd_server())
                self.assertIs(serve._SD_PROC, with_control)
                self.assertTrue(serve.ensure_sd_server(control=False))
                self.assertIsNotNone(with_control.poll())
                self.assertEqual(serve._SD_PROC.args, cmd)
                serve.stop_sd_server()
            finally:
                first.kill()
                if serve._SD_PROC is not None:
                    serve._SD_PROC.kill()
                fake.unlink(missing_ok=True)

    def test_view_sheet_with_only_two_ships_keeps_no_extra_views(self):
        def two_ships(w, h):
            sheet = Image.new("RGB", (w, h), "white")
            sheet.paste((120, 120, 120), (40, 180, w // 3 - 40, 330))
            sheet.paste((90, 90, 90), (2 * w // 3 + 30, 250, w - 30, 300))
            return sheet

        with mock.patch.object(serve, "render_2d", side_effect=concept_then_sheet(two_ships)):
            meta = serve.generate_2d_image({"prompt": "cruiser", "width": 512, "height": 512, "seed": 9, "rear_view": True})
        self.assertIsNone(meta["rear_url"])
        self.assertIsNone(meta["side_url"])
        with Image.open(OUT_DIR / meta["name"]) as concept:
            self.assertEqual(concept.size, (512, 512))

    def test_rear_view_prompt_drops_view_clauses_but_keeps_the_ship(self):
        sheet = serve.rear_view_sheet_prompt("Heavy cruiser seen from a front-left 3/4 isometric angle, twin rear engines, isolated on white background")
        subject = sheet.split("The spaceship: ", 1)[1].split(". Again:", 1)[0]
        self.assertEqual(subject, "Heavy cruiser, twin rear engines")

    def test_rear_camera_fit_stays_away_from_the_front_camera(self):
        import numpy as np
        import trimesh
        from scipy.ndimage import binary_dilation, binary_fill_holes

        hull = trimesh.creation.box(extents=(1.0, 0.4, 3.0))
        pts = np.asarray(trimesh.sample.sample_surface(hull, 20000)[0], np.float32)
        x, y, _, _ = serve.project_points_camera(pts, 180.0, 20.0, 0.0, 0.0)
        span = max(np.ptp(x), np.ptp(y))
        sil = np.zeros((200, 200), bool)
        sil[np.round((y.max() - y) / span * 199).astype(int), np.round((x - x.min()) / span * 199).astype(int)] = True
        sil = binary_fill_holes(binary_dilation(sil, iterations=2))
        sil = sil[: sil.any(axis=1).nonzero()[0].max() + 1, : sil.any(axis=0).nonzero()[0].max() + 1].astype(np.float32)
        rgb = np.ones(sil.shape + (3,), np.float32)

        def az_gap(cam, az):
            return abs((cam["az"] - az + 180.0) % 360.0 - 180.0)

        self.assertLess(az_gap(serve.fit_camera_to_rgba(hull, rgb, sil, avoid_az=0.0), 180.0), 30.0)
        self.assertLess(az_gap(serve.fit_camera_to_rgba(hull, rgb, sil, avoid_az=180.0), 0.0), 30.0)

    def test_rear_view_sheet_with_a_skeleton_locks_the_concept_over_skeleton_angles(self):
        sent = []

        def fake_urlopen(req, timeout=None):
            body = json.loads(req.data)
            sent.append((req.full_url, body))
            buf = io.BytesIO()
            Image.new("RGB", (body["width"], body["height"]), (255, 255, 255)).save(buf, format="PNG")
            return io.BytesIO(json.dumps({"images": [base64.b64encode(buf.getvalue()).decode()]}).encode())

        with mock.patch.object(serve, "ensure_sd_server", return_value=True), mock.patch.object(serve.urllib.request, "urlopen", fake_urlopen):
            serve.generate_2d_image({"prompt": "cruiser", "width": 512, "height": 512, "rear_view": True, "ship_skeleton": "cruiser"})

        decode = lambda b64: Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        (concept_url, concept_body), (sheet_url, sheet_body) = sent[:2]
        self.assertTrue(concept_url.endswith("/sdapi/v1/img2img") and sheet_url.endswith("/sdapi/v1/img2img"))
        self.assertNotIn("mask", concept_body)
        self.assertEqual(decode(concept_body["init_images"][0]).tobytes(), serve.render_skeleton("cruiser", 512, 512).tobytes())
        self.assertEqual(sheet_body["denoising_strength"], serve.SKELETON_STRENGTH)
        init, skeleton = decode(sheet_body["init_images"][0]), serve.render_skeleton_sheet("cruiser", 512, 512)
        self.assertEqual(init.size, (1536, 512))
        self.assertEqual(init.crop((512, 0, 1536, 512)).tobytes(), skeleton.crop((512, 0, 1536, 512)).tobytes())
        self.assertEqual(decode(sheet_body["mask"]).convert("L").crop((0, 0, 512, 512)).getextrema(), (0, 0))
        rear, side = (skeleton.crop((i * 512, 0, (i + 1) * 512, 512)) for i in (1, 2))
        self.assertIs(serve.order_rear_and_side(rear, side)[1], side)
        self.assertFalse(serve.view_repeats_concept(serve.render_skeleton("cruiser", 512, 512), rear))

    def test_skeleton_sheet_uses_controlnet_edges_when_the_engine_has_it(self):
        sent = []

        def fake_urlopen(req, timeout=None):
            body = json.loads(req.data)
            sent.append((req.full_url, body))
            buf = io.BytesIO()
            Image.new("RGB", (body["width"], body["height"]), (255, 255, 255)).save(buf, format="PNG")
            return io.BytesIO(json.dumps({"images": [base64.b64encode(buf.getvalue()).decode()]}).encode())

        with mock.patch.object(serve, "controlnet_ready", return_value=True), mock.patch.object(serve, "ensure_sd_server", return_value=True), mock.patch.object(serve.urllib.request, "urlopen", fake_urlopen):
            meta = serve.generate_2d_image({"prompt": "cruiser", "width": 512, "height": 512, "rear_view": True, "ship_skeleton": "cruiser"})

        decode = lambda b64: Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")

        def control_of(body):
            prompt, extra = body["prompt"].split(" <sd_cpp_extra_args>")
            args = json.loads(extra.removesuffix("</sd_cpp_extra_args>"))
            self.assertEqual(args["control_strength"], serve.CONTROL_STRENGTH)
            return decode(args["control_image"])

        (concept_url, concept_body), (sheet_url, sheet_body) = sent[:2]
        self.assertTrue(concept_url.endswith("/sdapi/v1/txt2img"))
        self.assertEqual(control_of(concept_body).tobytes(), serve.skeleton_edges(serve.render_skeleton("cruiser", 512, 512)).tobytes())
        self.assertTrue(sheet_url.endswith("/sdapi/v1/img2img"))
        self.assertEqual(sheet_body["denoising_strength"], 1.0)
        self.assertEqual(decode(sheet_body["init_images"][0]).crop((512, 0, 1536, 512)).getextrema(), ((255, 255),) * 3)
        expected = serve.skeleton_edges(serve.render_skeleton_sheet("cruiser", 512, 512))
        expected.paste((0, 0, 0), (0, 0, 512, 512))
        self.assertEqual(control_of(sheet_body).tobytes(), expected.tobytes())
        self.assertEqual(meta["mode"], "controlnet")

    def test_a_side_profile_drawn_facing_right_is_detected_for_mirroring(self):
        side = serve.render_skeleton_sheet("cruiser", 320, 320).crop((640, 0, 960, 320))
        self.assertTrue(serve.mirror_fits_better(side.transpose(Image.Transpose.FLIP_LEFT_RIGHT), side))
        self.assertFalse(serve.mirror_fits_better(side, side))
        ball = serve.render_skeleton_sheet("deathstar", 320, 320).crop((640, 0, 960, 320))
        self.assertFalse(serve.mirror_fits_better(ball.transpose(Image.Transpose.FLIP_LEFT_RIGHT), ball))

    def test_skeleton_concept_without_sheet_sends_one_controlnet_txt2img(self):
        sent = []

        def fake_urlopen(req, timeout=None):
            body = json.loads(req.data)
            sent.append((req.full_url, body))
            buf = io.BytesIO()
            Image.new("RGB", (body["width"], body["height"]), (255, 255, 255)).save(buf, format="PNG")
            return io.BytesIO(json.dumps({"images": [base64.b64encode(buf.getvalue()).decode()]}).encode())

        with mock.patch.object(serve, "controlnet_ready", return_value=True), mock.patch.object(serve, "ensure_sd_server", return_value=True), mock.patch.object(serve.urllib.request, "urlopen", fake_urlopen):
            serve.generate_2d_image({"prompt": "cruiser", "width": 512, "height": 512, "ship_skeleton": "cruiser"})
        generations = [(url, body) for url, body in sent if "/sdapi/v1/" in url]
        self.assertEqual(len(generations), 1)
        url, body = generations[0]
        self.assertTrue(url.endswith("/sdapi/v1/txt2img"))
        self.assertNotIn("init_images", body)
        self.assertIn("<sd_cpp_extra_args>", body["prompt"])

    def test_controlnet_is_only_trusted_on_a_server_we_started(self):
        with mock.patch.object(serve, "ensure_sd_server", return_value=True), mock.patch.object(serve, "SD_CONTROLNET", "cn.safetensors"):
            with mock.patch.object(serve, "_SD_PID", 0):
                self.assertFalse(serve.controlnet_ready())
            with mock.patch.object(serve, "_SD_PID", 4242):
                self.assertTrue(serve.controlnet_ready())
        with mock.patch.object(serve, "ensure_sd_server", return_value=True), mock.patch.object(serve, "SD_CONTROLNET", ""), mock.patch.object(serve, "_SD_PID", 4242):
            self.assertFalse(serve.controlnet_ready())
        with mock.patch.object(serve, "ensure_sd_server", side_effect=RuntimeError("engine did not restart")), mock.patch.object(serve, "SD_CONTROLNET", "cn.safetensors"):
            self.assertFalse(serve.controlnet_ready())

    def test_a_dead_engine_pid_stops_trusting_controlnet(self):
        dead = mock.Mock(**{"poll.return_value": 0})
        with mock.patch.multiple(serve, SD_CMD=["sd-server"], SD_CONTROLNET="cn.safetensors", _SD_PID=4242, _SD_PROC=dead), mock.patch.object(serve, "check_sd_server", return_value=True):
            self.assertFalse(serve.controlnet_ready())
            self.assertEqual(serve._SD_PID, 0)

    def test_rear_view_without_sd_cpp_keeps_the_concept_only(self):
        calls = []

        def diffusers_render(prompt, w, h, steps, seed, init_image=None, mask=None, strength=None, control=None):
            calls.append((w, h))
            return Image.new("RGB", (w, h), (90, 90, 90)), "Z-Image-Turbo (qint8 MPS)"

        with mock.patch.object(serve, "render_2d", side_effect=diffusers_render):
            meta = serve.generate_2d_image({"prompt": "cruiser", "width": 512, "height": 512, "seed": 5, "rear_view": True})
        self.assertEqual(calls, [(512, 512)])
        self.assertIsNone(meta["rear_url"])
        self.assertTrue((OUT_DIR / meta["name"]).is_file())

    def test_a_failed_view_sheet_keeps_the_concept(self):
        def sheet_fails(prompt, w, h, steps, seed, init_image=None, mask=None, strength=None, control=None):
            if mask is not None:
                raise RuntimeError("engine rejected the request")
            return Image.new("RGB", (w, h), (90, 90, 90)), serve.SD_ENGINE_LABEL

        with mock.patch.object(serve, "render_2d", side_effect=sheet_fails):
            meta = serve.generate_2d_image({"prompt": "cruiser", "width": 512, "height": 512, "seed": 6, "rear_view": True})
        self.assertIsNone(meta["rear_url"])
        self.assertIsNone(meta["side_url"])
        self.assertTrue((OUT_DIR / meta["name"]).is_file())
        self.assertFalse((OUT_DIR / f"{meta['id']}.sheet.png").exists())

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

    def test_matid_updates_refresh_2d_pbr_maps_and_delete_removes_them(self):
        Image.new("RGB", (64, 64), (255, 255, 255)).save(OUT_DIR / "img2d.png")
        (OUT_DIR / "img2d.json").write_text(json.dumps({"id": "img2d", "name": "img2d.png", "url": "/outputs/img2d.png"}))
        auto = serve.auto_matid_for_source({"id": "img2d", "source_url": "/outputs/img2d.png"})
        saved = serve.save_matid_for_item({"id": "img2d", "matid_base64": auto["matid_base64"]})
        for result in (auto, saved):
            self.assertEqual(result["orm_url"], "/outputs/img2d.orm.png")
        meta = json.loads((OUT_DIR / "img2d.json").read_text())
        self.assertEqual(meta["normal_url"], "/outputs/img2d.normal.png")
        self.assertTrue((OUT_DIR / "img2d.orm.png").is_file())
        serve.delete_output_item({"id": "img2d"})
        self.assertEqual(list(OUT_DIR.iterdir()), [])


class OgameExportTest(unittest.TestCase):
    def test_export_turns_ship_nose_to_positive_z_and_keeps_texture(self):
        import numpy as np
        import trimesh

        hull = trimesh.creation.box(extents=[4.0, 0.4, 0.6])
        wings = trimesh.creation.box(extents=[0.6, 0.3, 3.0])
        wings.apply_translation([1.7, 0.0, 0.0])
        ship = trimesh.util.concatenate([hull, wings])
        ship.visual = trimesh.visual.TextureVisuals(
            uv=np.random.default_rng(0).random((len(ship.vertices), 2)),
            image=Image.new("RGB", (8, 8), (200, 40, 40)),
        )
        ship.export(OUT_DIR / "ship.glb")

        models_dir = Path(tempfile.mkdtemp(prefix="fi-test-models-"))
        serve.OGAME_MODELS_DIR = str(models_dir)
        serve.export_to_ogame({"glb_name": "ship.glb", "ship_type": "cruiser"})

        out = trimesh.load(models_dir / "cruiser.glb", force="scene")
        verts = out.to_geometry().vertices
        ext = verts.max(axis=0) - verts.min(axis=0)
        self.assertGreater(ext[2], ext[0])
        wing_end_z = verts[np.abs(verts[:, 0]) > 1.0][:, 2].mean()
        self.assertLess(wing_end_z, 0.0)
        geom = next(iter(out.geometry.values()))
        self.assertIsNotNone(geom.visual.material.baseColorTexture)
        raw = (models_dir / "cruiser.glb").read_bytes()
        tree = json.loads(raw[20 : 20 + int.from_bytes(raw[12:16], "little")])
        self.assertEqual({img["mimeType"] for img in tree["images"]}, {"image/webp"})


    def test_export_keeps_fuselage_as_long_axis_when_wingspan_is_longer(self):
        import numpy as np
        import trimesh

        fuselage = trimesh.creation.box(extents=[3.4, 0.3, 0.4])
        wings = trimesh.creation.box(extents=[0.8, 0.05, 3.6])
        wings.apply_translation([1.0, 0.0, 0.0])
        ship = trimesh.util.concatenate([fuselage, wings])
        ship.visual = trimesh.visual.TextureVisuals(
            uv=np.random.default_rng(0).random((len(ship.vertices), 2)),
            image=Image.new("RGB", (8, 8), (200, 40, 40)),
        )
        ship.export(OUT_DIR / "fighter.glb")

        models_dir = Path(tempfile.mkdtemp(prefix="fi-test-models-"))
        with mock.patch.object(serve, "OGAME_MODELS_DIR", str(models_dir)):
            serve.export_to_ogame({"glb_name": "fighter.glb", "ship_type": "lightFighter"})

        verts = trimesh.load(models_dir / "lightFighter.glb", force="scene").to_geometry().vertices
        wide = np.abs(verts[:, 0]) > 1.0
        self.assertGreater(float(np.ptp(verts[~wide][:, 2])), 3.0)
        self.assertLess(float(verts[wide][:, 2].mean()), 0.0)

    def test_engine_anchors_skip_thin_fins_that_reach_past_the_nozzles(self):
        import numpy as np
        import trimesh

        hull = trimesh.creation.box(extents=[0.9, 0.5, 4.0])
        parts = [hull]
        for x in (-0.3, 0.3):
            nozzle = trimesh.creation.cylinder(radius=0.18, height=0.4, sections=64)
            nozzle.apply_translation([x, 0.0, -2.2])
            fin = trimesh.creation.box(extents=[0.02, 0.6, 1.0])
            fin.apply_translation([x * 2.0, 0.45, -2.3])
            parts += [nozzle, fin]
        scene = trimesh.Scene(trimesh.util.concatenate(parts))
        serve.add_engine_anchors(scene)
        engines = sorted(scene.graph[n][0][:3, 3].tolist() for n in scene.graph.nodes if str(n).startswith("engine_"))
        self.assertEqual(len(engines), 2)
        for (x, y, z), want_x in zip(engines, (-0.3, 0.3)):
            self.assertAlmostEqual(x, want_x, delta=0.05)
            self.assertAlmostEqual(z, -2.4, delta=0.05)

    def test_studio_anchors_sit_on_the_unrotated_tail_and_survive_ogame_export(self):
        import numpy as np
        import trimesh

        hull = trimesh.creation.box(extents=[4.0, 0.5, 0.9])
        parts = [hull]
        for z in (-0.3, 0.3):
            nozzle = trimesh.creation.cylinder(radius=0.18, height=0.4, sections=64, transform=trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
            nozzle.apply_translation([2.2, 0.0, z])
            parts.append(nozzle)
        scene = trimesh.Scene(trimesh.util.concatenate(parts))
        serve.add_studio_engine_anchors(scene)
        engines = [n for n in scene.graph.nodes if str(n).startswith("engine_")]
        self.assertEqual(len(engines), 2)
        for n in engines:
            matrix = scene.graph[n][0]
            self.assertAlmostEqual(matrix[0, 3], 2.4, delta=0.05)
            flame = matrix[:3, :3] @ np.array([0.0, 0.0, -1.0])
            self.assertGreater(flame[0] / np.linalg.norm(flame), 0.99)

        scene.export(OUT_DIR / "studio_engines.glb")
        models_dir = Path(tempfile.mkdtemp(prefix="fi-test-models-"))
        with mock.patch.object(serve, "OGAME_MODELS_DIR", str(models_dir)):
            serve.export_to_ogame({"glb_name": "studio_engines.glb", "ship_type": "cruiser"})
        out = trimesh.load(models_dir / "cruiser.glb", force="scene")
        tails = [out.graph[n][0][2, 3] for n in out.graph.nodes if str(n).startswith("engine_")]
        self.assertEqual(len(tails), 2)
        self.assertTrue(all(abs(z + 2.4) < 0.05 for z in tails))

    def test_round_nozzles_on_a_flat_tail_face_get_one_flame_each(self):
        import trimesh

        hull = trimesh.creation.box(extents=[1.0, 0.5, 4.0])
        parts = [hull]
        for x in (-0.25, 0.25):
            nozzle = trimesh.creation.cylinder(radius=0.12, height=0.06, sections=48)
            nozzle.apply_translation([x, 0.0, -2.01])
            parts.append(nozzle)
        scene = trimesh.Scene(trimesh.util.concatenate(parts))
        serve.add_engine_anchors(scene)
        engines = sorted(scene.graph[n][0][:3, 3].tolist() for n in scene.graph.nodes if str(n).startswith("engine_"))
        self.assertEqual(len(engines), 2)
        for (x, _, z), want_x in zip(engines, (-0.25, 0.25)):
            self.assertAlmostEqual(x, want_x, delta=0.03)
            self.assertAlmostEqual(z, -2.04, delta=0.03)

    def test_engine_anchors_ignore_a_lone_rear_spike(self):
        import numpy as np
        import trimesh

        hull = trimesh.creation.box(extents=[0.9, 0.5, 4.0])
        spike = trimesh.Trimesh(vertices=[[-0.1, -0.1, -2.6], [0.1, -0.1, -2.6], [0.0, 0.1, -2.6]], faces=[[0, 2, 1]])
        scene = trimesh.Scene(trimesh.util.concatenate([hull, spike]))
        serve.add_engine_anchors(scene)
        self.assertFalse(any(str(n).startswith("engine_") for n in scene.graph.nodes))

    def test_long_axis_keeps_extent_rule_when_the_footprint_is_clearly_long(self):
        import numpy as np
        import trimesh

        body = trimesh.creation.box(extents=[0.4, 0.4, 4.0])
        pylon = trimesh.creation.box(extents=[2.0, 0.2, 0.3])
        pylon.apply_translation([1.0, 0.0, 0.0])
        verts = np.asarray(trimesh.util.concatenate([body, pylon]).vertices)
        self.assertEqual(serve.ship_long_axis(verts), 2)

    def test_export_drops_small_floating_pieces_but_keeps_uv_seams(self):
        import numpy as np
        import trimesh

        hull = trimesh.creation.icosphere(subdivisions=3)
        hull.apply_scale([2.0, 0.5, 0.5])
        debris = trimesh.creation.box(extents=[0.05, 0.05, 0.05])
        debris.apply_translation([0.0, 2.0, 0.0])
        ship = trimesh.util.concatenate([hull, debris])
        ship.unmerge_vertices()
        ship.visual = trimesh.visual.TextureVisuals(
            uv=np.random.default_rng(0).random((len(ship.vertices), 2)),
            image=Image.new("RGB", (8, 8), (200, 40, 40)),
        )
        ship.export(OUT_DIR / "debris.glb")

        models_dir = Path(tempfile.mkdtemp(prefix="fi-test-models-"))
        serve.OGAME_MODELS_DIR = str(models_dir)
        serve.export_to_ogame({"glb_name": "debris.glb", "ship_type": "cruiser"})

        out = trimesh.load(models_dir / "cruiser.glb", force="scene").to_geometry()
        self.assertEqual(len(out.faces), len(hull.faces))
        self.assertLess(float(np.abs(out.vertices[:, 1]).max()), 1.0)


class ShipAnimationPartsTest(unittest.TestCase):
    def colony_ship(self):
        import numpy as np
        import trimesh

        hull = trimesh.creation.cylinder(radius=0.3, height=4.0, sections=24)
        ring = trimesh.creation.annulus(r_min=1.0, r_max=1.2, height=0.3, sections=48)
        mast = trimesh.creation.box(extents=[0.1, 1.6, 0.1])
        mast.apply_translation([0.0, 1.0, -1.2])
        parts = [hull, ring, mast]
        ship = trimesh.util.concatenate(parts)
        ship.unmerge_vertices()
        ship.visual = trimesh.visual.TextureVisuals(
            uv=np.random.default_rng(0).random((len(ship.vertices), 2)),
            image=Image.new("RGB", (8, 8), (200, 40, 40)),
        )
        n_hull, n_ring = len(hull.faces), len(ring.faces)
        ring_faces = np.zeros(len(ship.faces), dtype=bool)
        ring_faces[n_hull : n_hull + n_ring] = True
        return ship, ring_faces

    def test_half_painted_tilted_ring_selects_the_whole_ring_and_its_axis(self):
        import numpy as np
        import trimesh

        ship, ring_faces = self.colony_ship()
        tilt = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
        tilt[:3, 3] = [0.2, -0.1, 0.3]
        ship.apply_transform(tilt)
        seed = ring_faces & (ship.triangles_center[:, 0] > 0.2)
        mask, frame = serve.spin_part(np.asarray(ship.vertices), np.asarray(ship.faces), seed)
        np.testing.assert_array_equal(mask, ring_faces)
        self.assertAlmostEqual(abs(float(frame[:3, 2] @ tilt[:3, 2])), 1.0, places=3)
        np.testing.assert_allclose(frame[:3, 3], tilt[:3, 3], atol=0.05)

    def test_hub_and_spokes_turn_with_the_ring_but_the_hull_tube_does_not(self):
        import numpy as np
        import trimesh

        tube = trimesh.creation.cylinder(radius=0.3, height=4.0, sections=24)
        tube = tube.subdivide_to_size(0.2)
        ring = trimesh.creation.torus(major_radius=1.25, minor_radius=0.28, major_sections=48, minor_sections=12)
        hub = trimesh.creation.cylinder(radius=0.7, height=0.2, sections=32)
        spokes = [trimesh.creation.box(extents=[0.6, 0.1, 0.1]) for _ in range(4)]
        for i, spoke in enumerate(spokes):
            spoke.apply_translation([0.95, 0, 0])
            spoke.apply_transform(trimesh.transformations.rotation_matrix(i * np.pi / 2, [0, 0, 1]))
        parts = [tube, ring, hub, *spokes]
        ship = trimesh.util.concatenate(parts)
        owner = np.concatenate([np.full(len(m.faces), i) for i, m in enumerate(parts)])
        seed = (owner == 1) & (ship.triangles_center[:, 0] > 0)
        mask, _ = serve.spin_part(np.asarray(ship.vertices), np.asarray(ship.faces), seed)
        self.assertTrue(mask[owner >= 1].all())
        self.assertFalse(mask[owner == 0].any())

    def test_fat_torus_is_split_but_long_drum_is_rejected(self):
        import numpy as np
        import trimesh

        torus = trimesh.creation.torus(major_radius=0.65, minor_radius=0.2, major_sections=48, minor_sections=16)
        seed = torus.triangles_center[:, 0] > -0.3
        mask, frame = serve.spin_part(np.asarray(torus.vertices), np.asarray(torus.faces), seed)
        self.assertTrue(mask.all())
        self.assertAlmostEqual(abs(float(frame[2, 2])), 1.0, places=3)
        drum = trimesh.creation.cylinder(radius=0.4, height=2.0, sections=32)
        self.assertIsNone(serve.spin_part(np.asarray(drum.vertices), np.asarray(drum.faces), drum.triangles_center[:, 0] > 0))

    def test_split_keeps_custom_normals_and_uvs(self):
        import numpy as np

        ship, ring_faces = self.colony_ship()
        normals = np.random.default_rng(2).normal(size=(len(ship.vertices), 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        ship.vertex_normals = normals
        uv = np.asarray(ship.visual.uv)
        ship.metadata["spin_part"] = serve.spin_part(np.asarray(ship.vertices), np.asarray(ship.faces), ring_faces)
        scene = serve.ship_parts_for_glb(ship)
        self.assertNotIn("spin_part", ship.metadata)
        for name, keep in (("hull", ~ring_faces), ("spin", ring_faces)):
            part = scene.geometry[name]
            rot = scene.graph[name][0][:3, :3]
            corners = ship.faces[keep].reshape(-1)
            np.testing.assert_allclose(part.vertex_normals @ rot.T, normals[corners], atol=1e-6)
            np.testing.assert_allclose(part.visual.uv, uv[corners], atol=1e-6)

    def test_ogame_export_keeps_spin_node_and_adds_tail_engine(self):
        import numpy as np
        import trimesh

        ship, ring_faces = self.colony_ship()
        ship.metadata["spin_part"] = serve.spin_part(np.asarray(ship.vertices), np.asarray(ship.faces), ring_faces)
        serve.ship_parts_for_glb(ship).export(OUT_DIR / "colony.glb")
        models_dir = Path(tempfile.mkdtemp(prefix="fi-test-models-"))
        with mock.patch.object(serve, "OGAME_MODELS_DIR", str(models_dir)):
            serve.export_to_ogame({"glb_name": "colony.glb", "ship_type": "colonyShip"})

        raw = (models_dir / "colonyShip.glb").read_bytes()
        tree = json.loads(raw[20 : 20 + int.from_bytes(raw[12:16], "little")])
        nodes = {n.get("name"): n for n in tree["nodes"]}
        self.assertIn("spin", nodes)
        self.assertIn("hull", nodes)
        self.assertEqual(len(tree["images"]), 1)
        out = trimesh.load(models_dir / "colonyShip.glb", force="scene")
        self.assertEqual(len(out.geometry["spin"].faces), int(ring_faces.sum()))
        spin_world = out.graph["spin"][0]
        self.assertAlmostEqual(abs(float(spin_world[2, 2])), 1.0, places=3)
        engine = np.array(nodes["engine_0"]["matrix"]).reshape(4, 4).T
        z_min = out.to_geometry().bounds[0][2]
        self.assertAlmostEqual(engine[2, 3], z_min, delta=0.05)
        self.assertLess(abs(engine[0, 3]) + abs(engine[1, 3]), 0.05)
        self.assertGreater(engine[0, 0], 0.0)


class GlassCanopyTest(unittest.TestCase):
    def canopy_ship(self):
        import numpy as np
        import trimesh

        ship = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        ship.unmerge_vertices()
        uvs = np.clip(ship.vertices[:, :2] * 0.5 + 0.5, 0.0, 1.0)
        ship.visual = trimesh.visual.TextureVisuals(uv=uvs, image=Image.new("RGB", (8, 8), (200, 200, 200)))
        res = 128
        matid = np.ones((res, res), dtype=np.int32)
        matid[:, int(0.6 * res) :] = serve.GLASS_MATID
        return ship, uvs, matid

    def glass(self, ship, uvs, matid):
        import numpy as np

        return serve.glass_part(uvs, np.asarray(ship.faces), serve.glass_texel_mask(matid), np.asarray(ship.vertices))

    def test_glass_texels_select_canopy_faces(self):
        import numpy as np

        ship, uvs, matid = self.canopy_ship()
        self.assertIsNone(serve.glass_texel_mask(np.ones_like(matid)))
        keep = self.glass(ship, uvs, matid)
        x = ship.triangles_center[:, 0]
        self.assertTrue(keep[x > 0.4].all())
        self.assertFalse(keep[x < -0.2].any())

    def test_glass_seen_on_top_is_mirrored_to_the_hidden_underside_but_not_to_the_tail(self):
        import numpy as np
        import trimesh

        ship = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
        ship.apply_scale([2.0, 1.0, 1.0])
        ship.unmerge_vertices()
        uvs = np.clip(np.c_[ship.vertices[:, 0] / 4.0 + 0.5, ship.vertices[:, 1] / 2.0 + 0.5], 0.0, 1.0)
        ship.visual = trimesh.visual.TextureVisuals(uv=uvs, image=Image.new("RGB", (8, 8), (200, 200, 200)))
        on_top = ship.triangles_center[:, 1] > 0.15
        res = 128
        top_only = np.zeros((res, res), dtype=bool)
        for tri in uvs[np.asarray(ship.faces)[on_top & (ship.triangles_center[:, 0] > 1.2)]]:
            px = np.round([tri[:, 0].mean() * (res - 1), (1 - tri[:, 1].mean()) * (res - 1)]).astype(int)
            top_only[px[1], px[0]] = True
        soft = np.clip(top_only.astype(np.float32), 0, 1)
        keep = serve.glass_part(uvs, np.asarray(ship.faces), soft, np.asarray(ship.vertices))
        x, y = ship.triangles_center[:, 0], ship.triangles_center[:, 1]
        self.assertGreater(int((keep & (y < -0.3) & (x > 1.5)).sum()), 0)
        self.assertFalse(keep[x < -1.0].any())

    def test_light_blue_canopy_is_glass_but_small_lights_and_cool_shadow_are_not(self):
        import numpy as np
        from PIL import ImageDraw

        img = Image.new("RGB", (400, 400), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 120, 360, 280], fill=(230, 230, 232))
        draw.rectangle([200, 220, 340, 270], fill=(105, 110, 125))
        draw.ellipse([60, 150, 150, 250], fill=(107, 143, 168))
        for x in (250, 280, 310):
            draw.ellipse([x, 140, x + 6, 146], fill=(70, 150, 230))
        draw.ellipse([300, 180, 350, 215], fill=(90, 170, 255))
        cls = serve.decode_material_id_image(serve.generate_material_id_map(img))
        self.assertEqual(cls[200, 105], serve.GLASS_MATID)
        self.assertEqual(cls[197, 325], 5)
        self.assertNotEqual(cls[143, 253], serve.GLASS_MATID)
        self.assertNotEqual(cls[245, 270], serve.GLASS_MATID)

    def test_every_lid_of_a_two_window_ship_faces_its_own_window(self):
        import numpy as np
        import trimesh

        ship = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
        ship.unmerge_vertices()
        y = ship.triangles_center[:, 1]
        _, lids = serve.glass_bulkhead(ship, np.abs(y) > 0.6)
        self.assertEqual(len(lids), 2)
        for centre, normal, _, depth, *_ in lids:
            self.assertGreater(float(normal @ np.sign(centre)), 0.9)
            self.assertLess(depth, 0.5)

    def test_opaque_highlight_islands_inside_a_canopy_become_glass(self):
        import numpy as np
        import trimesh

        ship = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
        ship.unmerge_vertices()
        c = ship.triangles_center
        canopy = c[:, 1] > 0.5
        highlight = canopy & (np.linalg.norm(c[:, [0, 2]] - [0.25, 0.0], axis=1) < 0.15)
        closed = serve.close_canopy(ship, canopy & ~highlight, np.zeros(len(c), dtype=bool))
        self.assertTrue(closed[highlight].all())
        self.assertFalse(closed[c[:, 1] < 0.4].any())

    def test_flush_strip_window_on_a_noisy_flat_deck_does_not_grow(self):
        import numpy as np
        import trimesh

        deck = trimesh.creation.box(extents=[4.0, 0.2, 2.0]).subdivide_to_size(0.08)
        deck.unmerge_vertices()
        rng = np.random.default_rng(3)
        top = deck.vertices[:, 1] > 0.09
        deck.vertices[top, 1] += rng.normal(0, 0.003, int(top.sum()))
        c = deck.triangles_center
        strip = (c[:, 1] > 0.09) & (np.abs(c[:, 2]) < 0.15) & (np.abs(c[:, 0]) < 1.5)
        closed = serve.close_canopy(deck, strip, np.zeros(len(c), dtype=bool))
        np.testing.assert_array_equal(closed, strip)

    def test_glass_skips_spinning_faces_and_keeps_three_nodes(self):
        import numpy as np

        ship, uvs, matid = self.canopy_ship()
        keep = self.glass(ship, uvs, matid)
        spin = ship.triangles_center[:, 1] > 0.5
        frame = np.eye(4)
        ship.metadata["spin_part"] = (spin, frame)
        ship.metadata["glass_part"] = keep
        scene = serve.ship_parts_for_glb(ship)
        self.assertEqual(set(scene.geometry), {"hull", "spin", "glass", "glass_bulkhead", "cockpit", "cockpit_screens"})
        glass_centres = scene.geometry["glass"].triangles_center
        self.assertGreaterEqual(len(glass_centres), int((keep & ~spin).sum()))
        self.assertFalse((glass_centres[:, 1] > 0.5 + 1e-6).any())
        self.assertEqual(len(scene.geometry["glass"].faces) + len(scene.geometry["hull"].faces), int((~spin).sum()))

    def test_glass_pane_replaces_hull_faces_is_sealed_and_survives_ogame_export(self):
        import numpy as np
        import trimesh

        ship, uvs, matid = self.canopy_ship()
        keep = self.glass(ship, uvs, matid)
        ship.metadata["glass_part"] = keep
        scene = serve.ship_parts_for_glb(ship)
        self.assertEqual(len(scene.geometry["hull"].faces), int((~keep).sum()))
        pane = scene.geometry["glass"]
        self.assertEqual(pane.visual.material.alphaMode, "BLEND")
        self.assertTrue(pane.visual.material.doubleSided)
        sealed = trimesh.util.concatenate([scene.geometry["hull"], scene.geometry["glass_bulkhead"]])
        sealed.merge_vertices(merge_tex=True, merge_norm=True)
        self.assertTrue(sealed.is_watertight)
        self.assertTrue(sealed.is_winding_consistent)
        _, lids = serve.glass_bulkhead(ship, keep)
        centre, normal, _, depth, *_ = lids[0]
        for name in ("cockpit", "cockpit_screens"):
            height = (scene.geometry[name].vertices - centre) @ normal
            self.assertGreaterEqual(float(height.min()), -1e-6)
            self.assertLessEqual(float(height.max()), depth)
        wall = Image.new("RGB", (64, 64), (20, 30, 40))
        walled, _ = serve.glass_bulkhead(ship, keep, wall)
        self.assertIs(walled.visual.material.baseColorTexture, wall)
        np.testing.assert_allclose(walled.visual.uv[0], [0.5, 0.5])
        self.assertTrue(((walled.visual.uv >= 0) & (walled.visual.uv <= 1)).all())
        scene.export(OUT_DIR / "canopy.glb")
        models_dir = Path(tempfile.mkdtemp(prefix="fi-test-models-"))
        with mock.patch.object(serve, "OGAME_MODELS_DIR", str(models_dir)):
            serve.export_to_ogame({"glb_name": "canopy.glb", "ship_type": "colonyShip"})
        out = trimesh.load(models_dir / "colonyShip.glb", force="scene")
        self.assertEqual(out.geometry["glass"].visual.material.alphaMode, "BLEND")
        self.assertLess(int(out.geometry["glass"].visual.material.baseColorFactor[3]), 70)
        self.assertIsNone(out.geometry["glass"].visual.material.baseColorTexture)
        self.assertIn("glass_bulkhead", out.geometry)


class SkeletonSpinSeedTest(unittest.TestCase):
    def test_colony_ring_core_is_marked_spin_and_nothing_else(self):
        import numpy as np

        concept = serve.render_skeleton("colonyShip", 512, 512)
        spin = serve.skeleton_spin_mask("colonyShip", 512, 512)
        cls = serve.decode_material_id_image(serve.mark_skeleton_spin(serve.generate_material_id_map(concept), spin))
        marked = cls == serve.SPIN_MATID
        self.assertGreater(int(marked.sum()), 0.6 * int(spin.sum()))
        self.assertFalse((marked & ~spin).any())
        self.assertFalse(serve.skeleton_spin_mask("cruiser", 256, 256).any())


class ShipPlatingTest(unittest.TestCase):
    def ship(self, engine_z: float):
        import trimesh

        hull = trimesh.creation.box(extents=[0.6, 0.4, 4.0])
        engines = trimesh.creation.box(extents=[2.4, 0.8, 0.6])
        engines.apply_translation([0.0, 0.0, engine_z])
        return trimesh.util.concatenate([hull, engines])

    def test_tail_sign_follows_the_wide_engine_end(self):
        import numpy as np

        self.assertEqual(serve.ship_tail_sign(np.asarray(self.ship(1.7).vertices), 2), 1.0)
        self.assertEqual(serve.ship_tail_sign(np.asarray(self.ship(-1.7).vertices), 2), -1.0)

    def test_plating_gives_colour_and_relief_for_every_point(self):
        import numpy as np
        import trimesh

        mesh = self.ship(-1.7)
        pts, fids = trimesh.sample.sample_surface(mesh, 2000, seed=0)
        rgb, grad = serve.sample_ship_plating(np.asarray(mesh.vertices), pts, mesh.face_normals[fids])
        self.assertEqual(rgb.shape, (2000, 3))
        self.assertTrue(((rgb >= 0) & (rgb <= 1)).all())
        self.assertGreater(float(rgb.std()), 0.01)
        self.assertGreater(float(np.abs(grad).mean()), 0.0)


    def test_relief_maps_exactly_into_a_rotated_and_unevenly_scaled_bake_frame(self):
        import numpy as np

        rng = np.random.default_rng(1)
        world = rng.normal(size=(500, 3))
        rot = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
        lin = rot @ np.diag([1.25, 0.8, 1.0])
        bake = world @ lin + np.array([0.3, -0.2, 0.1])
        grad_world = rng.normal(size=(500, 3))
        got = serve.world_gradient_to_bake(grad_world, world, bake)
        moved = rng.normal(size=(500, 3)) * 1e-3
        dh_world = (grad_world * moved).sum(axis=1)
        dh_bake = (got * (moved @ lin)).sum(axis=1)
        scale = np.linalg.norm(grad_world, axis=1) / np.linalg.norm(grad_world @ np.linalg.inv(lin).T, axis=1)
        np.testing.assert_allclose(dh_bake, dh_world * scale, rtol=1e-4, atol=1e-9)


class ShipSkeletonTest(unittest.TestCase):
    def test_ship_skeletons_are_mirror_symmetric_with_engines_at_negative_z(self):
        import numpy as np
        from scipy.spatial import cKDTree

        import ship_skeletons

        for name in ship_skeletons.SKELETONS:
            verts = np.asarray(ship_skeletons.skeleton_mesh(name).vertices)
            if name != "deathstar":
                mirrored = verts * [-1.0, 1.0, 1.0]
                self.assertLess(float(cKDTree(verts).query(mirrored)[0].max()), 1e-6, name)
                self.assertEqual(serve.ship_tail_sign(verts, 2), -1.0, name)
            img = np.asarray(ship_skeletons.render_skeleton(name, 320, 256))
            self.assertEqual(img.shape, (256, 320, 3))
            covered = float((img.min(axis=2) < 250).mean())
            self.assertTrue(0.05 < covered < 0.7, (name, covered))

    def test_hull_tone_follows_first_hull_colour_not_the_background(self):
        import ship_skeletons

        self.assertEqual(ship_skeletons.hull_tone_for("white cruiser, dark armored cockpit"), ship_skeletons.HULL)
        self.assertEqual(ship_skeletons.hull_tone_for("armored battlecruiser, isolated on pure white background"), ship_skeletons.MID_GREY)
        self.assertNotEqual(ship_skeletons.hull_tone_for("dark grey sphere, plain white studio background"), ship_skeletons.MID_GREY)

    def test_generate_sends_skeleton_render_to_img2img(self):
        sent = {}
        buf = io.BytesIO()
        Image.new("RGB", (256, 256), (255, 255, 255)).save(buf, format="PNG")
        reply = json.dumps({"images": [base64.b64encode(buf.getvalue()).decode()]}).encode()

        def fake_urlopen(req, timeout=None):
            sent["url"] = req.full_url
            sent["body"] = json.loads(req.data)
            return io.BytesIO(reply)

        with mock.patch.object(serve, "check_sd_server", return_value=True), mock.patch.object(serve.urllib.request, "urlopen", fake_urlopen):
            with self.assertRaises(ValueError):
                serve.generate_2d_image({"prompt": "ship", "width": 256, "height": 256, "ship_skeleton": "../x"})
            meta = serve.generate_2d_image({"prompt": "ship", "width": 256, "height": 256, "ship_skeleton": "cruiser"})

        self.assertTrue(sent["url"].endswith("/sdapi/v1/img2img"))
        self.assertEqual(sent["body"]["denoising_strength"], serve.SKELETON_STRENGTH)
        init = Image.open(io.BytesIO(base64.b64decode(sent["body"]["init_images"][0])))
        self.assertEqual(init.size, (256, 256))
        self.assertEqual(meta["ship_skeleton"], "cruiser")
        self.assertEqual(meta["mode"], "img2img")

    def test_diffusers_fallback_runs_img2img_on_the_shared_components(self):
        import diffusers

        calls = {}

        class FakeImg2Img:
            def __init__(self, **components):
                calls["components"] = components

            def __call__(self, **kwargs):
                calls["kwargs"] = kwargs
                return mock.Mock(images=[Image.new("RGB", (320, 256), (255, 255, 255))])

        base = mock.Mock(components={"vae": object(), "transformer": object()})
        with mock.patch.object(serve, "check_sd_server", return_value=False), mock.patch.object(serve, "get_zimage_pipeline", return_value=base), mock.patch.object(diffusers, "ZImageImg2ImgPipeline", FakeImg2Img):
            serve.generate_2d_image({"prompt": "ship", "width": 320, "height": 256, "ship_skeleton": "lightFighter"})

        self.assertEqual(calls["components"], base.components)
        self.assertEqual(calls["kwargs"]["strength"], serve.SKELETON_STRENGTH)
        self.assertEqual(calls["kwargs"]["image"].size, (320, 256))
        base.assert_not_called()


def blank_rgba() -> Path:
    path = OUT_DIR / "blank.rgba.png"
    Image.new("RGBA", (64, 64)).save(path)
    return path


class Trellis2EngineTest(unittest.TestCase):
    def setUp(self):
        no_fit = mock.patch.object(serve, "project_photo_onto_uv_pixels", side_effect=lambda mesh, pos, nrm, albedo, source: (albedo, 0.0, 0.0, False, None, None, 1.0, {}))
        no_fit.start()
        self.addCleanup(no_fit.stop)

    def fake_trellis(self, cmd, env, **kwargs):
        import trimesh

        self.env = env
        box = trimesh.creation.box(extents=[0.7, 0.25, 1.0])
        uv = box.vertices[:, [0, 2]] - box.vertices[:, [0, 2]].min(axis=0)
        material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (8, 8), (200, 10, 10)))
        box.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
        box.apply_translation([5.0, 1.0, -2.0])
        box.export(cmd[cmd.index("--output") + 1] + ".glb")
        return mock.Mock(returncode=0, stdout="", stderr="")

    def test_trellis_mesh_is_centered_scaled_and_keeps_its_texture(self):
        with mock.patch.object(serve, "TRELLIS_BIN", Path(sys.executable)), mock.patch.object(serve.subprocess, "run", side_effect=self.fake_trellis):
            mesh, albedo = serve.generate_trellis2_mesh(blank_rgba(), 7, 6000)
        self.assertEqual(self.env["BAKE_MAX_FACES"], "6000")
        self.assertAlmostEqual(float(mesh.extents.max()), 3.6, places=4)
        self.assertTrue(abs(mesh.bounds.mean(axis=0)).max() < 1e-5)
        self.assertEqual(albedo.size, (8, 8))
        self.assertEqual([c for _, c in albedo.convert("RGB").getcolors()], [(200, 10, 10)])

    def test_trellis_mesh_gets_creased_normals_that_reach_the_glb(self):
        import json as _json
        import struct

        import numpy as np
        import trimesh

        def fake(cmd, env, **kwargs):
            box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
            ball = trimesh.creation.icosphere(subdivisions=3, radius=0.4)
            ball.apply_translation([0.0, 0.0, -2.0])
            ship = trimesh.util.concatenate([box, ball])
            uv = ship.vertices[:, [0, 2]] - ship.vertices[:, [0, 2]].min(axis=0)
            material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (8, 8), (200, 10, 10)))
            ship.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
            ship.export(cmd[cmd.index("--output") + 1] + ".glb")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(serve, "TRELLIS_BIN", Path(sys.executable)), mock.patch.object(serve.subprocess, "run", side_effect=fake):
            mesh, _ = serve.generate_trellis2_mesh(blank_rgba(), 7, 6000)
        corner_normals = np.asarray(mesh.vertex_normals)[mesh.faces]
        face_normals = np.repeat(np.asarray(mesh.face_normals)[:, None, :], 3, axis=1)
        dots = np.einsum("fcj,fcj->fc", corner_normals, face_normals)
        on_box = mesh.triangles_center[:, 2] > 0.0
        self.assertGreater(float(dots[on_box].min()), 0.999)
        self.assertLess(float(dots[~on_box].mean()), 0.999)
        glb = OUT_DIR / "trellis-normals.glb"
        mesh.export(str(glb))
        raw = glb.read_bytes()
        gltf = _json.loads(raw[20 : 20 + struct.unpack("<I", raw[12:16])[0]])
        self.assertIn("NORMAL", gltf["meshes"][0]["primitives"][0]["attributes"])

    def test_a_sideways_trellis_ship_is_turned_nose_first_along_pos_z(self):
        import numpy as np
        import trimesh

        def fake(cmd, env, **kwargs):
            ship = trimesh.creation.cone(radius=0.5, height=3.0)
            ship.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
            ship.apply_scale([1.0, 0.3, 1.0])
            uv = ship.vertices[:, [0, 2]] - ship.vertices[:, [0, 2]].min(axis=0)
            ship.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (8, 8))))
            ship.export(cmd[cmd.index("--output") + 1] + ".glb")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(serve, "TRELLIS_BIN", Path(sys.executable)), mock.patch.object(serve.subprocess, "run", side_effect=fake):
            mesh, _ = serve.generate_trellis2_mesh(blank_rgba(), 7, 6000)
        ext = mesh.extents
        self.assertGreater(ext[2], 2 * ext[0])
        self.assertLess(float(mesh.triangles_center[:, 2].mean()), -0.3)

    def test_the_concept_is_projected_into_the_trellis_texture_when_the_camera_fits(self):
        import numpy as np

        def projection(coverage):
            def fake(mesh, pos, nrm, albedo, source):
                return np.tile([0.0, 0.0, 1.0], (len(albedo), 1)), 0.9, coverage, True, None, None, 1.0, {}

            return fake

        for coverage, expected in ((0.4, (0, 0, 255)), (0.0, (200, 10, 10))):
            with mock.patch.object(serve, "TRELLIS_BIN", Path(sys.executable)), mock.patch.object(serve.subprocess, "run", side_effect=self.fake_trellis), mock.patch.object(serve, "project_photo_onto_uv_pixels", side_effect=projection(coverage)):
                mesh, albedo = serve.generate_trellis2_mesh(blank_rgba(), 7, 6000)
            self.assertIn(expected, [c for _, c in albedo.convert("RGB").getcolors()])
            self.assertIs(mesh.visual.material.baseColorTexture, albedo)

    def test_a_failing_projection_keeps_the_trellis_texture(self):
        with mock.patch.object(serve, "TRELLIS_BIN", Path(sys.executable)), mock.patch.object(serve.subprocess, "run", side_effect=self.fake_trellis), mock.patch.object(serve, "project_photo_onto_uv_pixels", side_effect=ValueError("no camera")):
            _, albedo = serve.generate_trellis2_mesh(blank_rgba(), 7, 6000)
        self.assertEqual([c for _, c in albedo.convert("RGB").getcolors()], [(200, 10, 10)])

    def test_uv_gbuffer_rows_match_a_glb_texture_after_export_and_load(self):
        import numpy as np
        import trimesh

        quad = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], faces=[[0, 1, 2], [0, 2, 3]], process=False)
        quad.visual = trimesh.visual.TextureVisuals(uv=[[0, 0], [1, 0], [1, 1], [0, 1]], material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (4, 4))))
        path = OUT_DIR / "uv-roundtrip.glb"
        quad.export(str(path))
        loaded = trimesh.load(str(path), force="mesh")
        mask, pos, _ = serve.rasterize_uv_gbuffer(loaded, 4, 4)
        grid = np.zeros((4, 4, 3), dtype=np.float32)
        grid[mask] = pos
        self.assertLess(float(grid[3, 0, 2]), 0.25)
        self.assertGreater(float(grid[0, 0, 2]), 0.75)

    def test_uv_gbuffer_interpolates_position_and_normal_per_texel(self):
        import numpy as np
        import trimesh

        quad = trimesh.Trimesh(vertices=[[0, 0, 0], [2, 0, 0], [2, 0, 4], [0, 0, 4]], faces=[[0, 1, 2], [0, 2, 3]], process=False)
        quad.visual = trimesh.visual.TextureVisuals(uv=[[0, 0], [1, 0], [1, 1], [0, 1]])
        mask, pos, nrm = serve.rasterize_uv_gbuffer(quad, 8, 4)
        self.assertEqual(int(mask.sum()), 32)
        grid = np.zeros((8, 4, 3), dtype=np.float32)
        grid[mask] = pos
        self.assertAlmostEqual(float(grid[7, 0, 0]), 0.25, places=4)
        self.assertAlmostEqual(float(grid[7, 0, 2]), 0.25, places=4)
        self.assertAlmostEqual(float(grid[0, 3, 2]), 3.75, places=4)
        self.assertTrue(np.allclose(np.abs(nrm[:, 1]), 1.0, atol=1e-5))

    def test_trellis_failure_raises_with_its_log(self):
        failed = mock.Mock(returncode=1, stdout="", stderr="GatedRepoError: dinov3")
        with mock.patch.object(serve, "TRELLIS_BIN", Path(sys.executable)), mock.patch.object(serve.subprocess, "run", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "GatedRepoError"):
                serve.generate_trellis2_mesh(blank_rgba(), 7, 6000)


class XatlasUnwrapTest(unittest.TestCase):
    @staticmethod
    def unwrap(hull, resolution):
        import numpy as np
        import torch
        from sf3d.models.mesh import Mesh

        mesh = Mesh(torch.from_numpy(np.asarray(hull.vertices, np.float32)), torch.from_numpy(np.asarray(hull.faces, np.int64)))
        mesh.unwrapper = serve.xatlas_unwrapper(resolution)
        mesh.unwrap_uv()
        return mesh.v_tex.numpy().reshape(-1, 3, 2), mesh.v_pos.numpy().reshape(-1, 3, 3)

    def test_xatlas_uvs_follow_face_order_and_fill_the_atlas(self):
        import numpy as np
        from PIL import ImageDraw
        from ship_skeletons import skeleton_mesh

        hull = skeleton_mesh("cruiser")
        uv, pos = self.unwrap(hull, 1024)
        self.assertEqual(len(uv), len(hull.faces))
        self.assertTrue(((uv >= 0) & (uv <= 1)).all())

        def angles(tri):
            e = [tri[:, (k + 1) % 3] - tri[:, k] for k in range(3)]
            cos = [np.sum(-e[k - 1] * e[k], axis=1) / (np.linalg.norm(e[k - 1], axis=1) * np.linalg.norm(e[k], axis=1) + 1e-12) for k in range(3)]
            return np.degrees(np.arccos(np.clip(np.stack(cos, 1), -1, 1)))

        self.assertLess(float(np.median(np.abs(angles(pos) - angles(uv)))), 5.0)
        img = Image.new("L", (512, 512))
        draw = ImageDraw.Draw(img)
        for tri in uv:
            draw.polygon([tuple(p) for p in tri * 511], fill=255)
        self.assertGreater(np.asarray(img).mean() / 255, 0.4)

    def test_non_square_atlas_keeps_u_and_v_texel_density_equal(self):
        import numpy as np
        import trimesh

        uv, pos = self.unwrap(trimesh.creation.box(), 256)
        e1, e2 = pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]
        x = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
        y = np.cross(np.cross(e1, e2), e1)
        y /= np.linalg.norm(y, axis=1, keepdims=True)
        local = np.stack([np.stack([np.sum(e * x, 1), np.sum(e * y, 1)], 1) for e in (e1, e2)], 2)
        flat = np.stack([uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]], 2)
        jac = flat @ np.linalg.inv(local)
        u_scale, v_scale = np.linalg.norm(jac[:, 0], axis=1), np.linalg.norm(jac[:, 1], axis=1)
        self.assertLess(abs(float(np.log(np.median(u_scale) / np.median(v_scale)))), 0.05)


class PhotoUpscaleTest(unittest.TestCase):
    @unittest.skipUnless(serve.ESRGAN_WEIGHTS.is_file(), "RealESRGAN weights not installed")
    def test_upscaled_photo_stays_aligned_with_source_pixels(self):
        import numpy as np

        blue, orange = [0.1, 0.3, 0.8], [0.9, 0.5, 0.1]
        edges = []
        for left, right in ((blue, orange), (orange, blue)):
            rgb = np.zeros((64, 64, 3), dtype=np.float32)
            rgb[:, :32], rgb[:, 32:] = left, right
            up = serve.upscale_photo_rgb(rgb)
            self.assertEqual(up.shape, (128, 128, 3))
            k = up.shape[0] / rgb.shape[0]
            row = up[32:96, :, 0].mean(axis=0)
            mid = (row[:20].mean() + row[-20:].mean()) / 2
            j = int(np.argmax((row >= mid) if right[0] > left[0] else (row <= mid)))
            crossing = j - 1 + (mid - row[j - 1]) / (row[j] - row[j - 1])
            edges.append(float(np.interp(crossing, serve.upscaled_coord(np.arange(64.0), k), np.arange(64.0))))
        self.assertAlmostEqual(float(np.mean(edges)), 31.5, delta=0.1)

    @unittest.skipUnless(serve.ESRGAN_WEIGHTS.is_file(), "RealESRGAN weights not installed")
    def test_tiles_cover_the_whole_photo(self):
        import numpy as np

        rgb = np.full((300, 520, 3), [0.55, 0.4, 0.25], dtype=np.float32)
        up = serve.upscale_photo_rgb(rgb)
        self.assertEqual(up.shape, (600, 1040, 3))
        self.assertLess(float(np.abs(up - rgb[0, 0]).max()), 0.06)

    def test_oversized_photo_is_not_upscaled(self):
        import numpy as np

        rgb = np.zeros((serve.PHOTO_UPSCALE_MAX_SIDE + 1, 8, 3), dtype=np.float32)
        self.assertIs(serve.upscale_photo_rgb(rgb), rgb)

    def test_missing_weights_leave_the_photo_untouched(self):
        import numpy as np
        from pathlib import Path

        rgb = np.random.default_rng(0).random((16, 16, 3)).astype(np.float32)
        with mock.patch.object(serve, "ESRGAN_WEIGHTS", Path("/nonexistent/esrgan.pth")):
            self.assertIs(serve.upscale_photo_rgb(rgb), rgb)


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
