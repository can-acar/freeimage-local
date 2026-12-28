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
        sheet = serve.rear_view_sheet_prompt("Heavy cruiser seen from a front-left 3/4 isometric angle, twin rear engines, isolated on white background", True)
        subject = sheet.split("The spaceship: ", 1)[1].split(". Again:", 1)[0]
        self.assertEqual(subject, "Heavy cruiser, twin rear engines")

    def test_only_ships_are_called_a_spaceship_in_the_view_sheet(self):
        turret = "Heavy planetary defense twin plasma cannon turret on an octagonal bunker base, isometric 3/4 view"
        for prompt, skeleton, want in (
            (turret, "", False),
            ("Crystal refinery building with glowing prism", "", False),
            ("Compact reconnaissance probe drone", "", False),
            ("Heavy cruiser", "", True),
            ("Small mining ship", "", True),
            ("Kırmızı bir gemi", "", True),
            ("Two starfighters", "", True),
            ("Sci-fi carrier", "", True),
            ("Mining hauler", "", True),
            ("Uzay mekiği", "", True),
            ("Large cargo", "", True),
            ("Recycler with scoop arms", "", True),
            ("Large cargo container", "", False),
            ("Anti-ship missile turret", "", False),
            ("Pressure vessel reactor", "", False),
            ("Gemini satellite of fine craftsmanship", "", False),
            (turret, "cruiser", True),
        ):
            with self.subTest(prompt=prompt, skeleton=skeleton):
                self.assertEqual(serve.shows_a_ship(prompt, skeleton), want)
                sent = []

                def blank(prompt, w, h, *rest, **named):
                    sent.append(prompt)
                    return Image.new("RGB", (w, h), "white"), serve.SD_ENGINE_LABEL

                with mock.patch.object(serve, "render_2d", side_effect=blank), mock.patch.object(serve, "ensure_sd_server", return_value=True), mock.patch.object(serve, "controlnet_ready", return_value=False):
                    serve.generate_2d_image({"prompt": prompt, "width": 512, "height": 512, "seed": 3, "rear_view": True, "ship_skeleton": skeleton})
                self.assertEqual("spaceship" in sent[1] and "engine nozzles" in sent[1], want)
                self.assertIn(prompt.split(",")[0], sent[1])

    def test_an_object_keeps_a_square_side_view_and_loses_a_rear_view_that_repeats_it(self):
        def sheet_with(rear_box, side_box):
            def draw(w, h):
                p = w // 3
                sheet = Image.new("RGB", (w, h), "white")
                sheet.paste((200, 40, 40), (40, 220, p - 40, 330))
                for panel, colour, boxes in ((1, (40, 40, 200), rear_box), (2, (40, 200, 40), side_box)):
                    for x0, y0, x1, y1 in boxes:
                        sheet.paste(colour, (panel * p + x0, y0, panel * p + x1, y1))
                return sheet

            return draw

        gun_left = [(100, 150, 300, 220), (240, 220, 400, 400)]
        gun_right = [(200, 150, 400, 220), (100, 220, 260, 400)]
        tower = [(200, 60, 300, 450)]
        for case, rear, want_rear in (("different", tower, True), ("same", gun_left, False), ("mirrored", gun_right, False)):
            with self.subTest(case), mock.patch.object(serve, "render_2d", side_effect=concept_then_sheet(sheet_with(rear, gun_left))):
                meta = serve.generate_2d_image({"prompt": "plasma turret", "width": 512, "height": 512, "seed": 4, "rear_view": True})
                self.assertIsNotNone(meta["side_url"])
                self.assertEqual(meta["rear_url"] is not None, want_rear)

    def test_every_multi_view_shape_is_painted_from_its_views(self):
        import trimesh

        box = trimesh.creation.box(extents=[1.0, 0.5, 2.0])
        ref = mock.Mock()
        ref.v_pos.detach().cpu().numpy.return_value = box.vertices
        ref.t_pos_idx.detach().cpu().numpy.return_value = box.faces
        sf3d = mock.Mock(**{"triplane_to_meshes.return_value": [ref]})
        painted = trimesh.Trimesh(box.vertices, box.faces)
        drawing = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        drawing.paste((90, 60, 200, 255), (8, 16, 56, 48))
        for engine in ("hunyuan_pbr", "hunyuan_sf3d"):
            for asked, views in ((True, True), (True, False), (False, False)):
                with self.subTest(engine=engine, asked=asked, views=views):
                    drawing.save(OUT_DIR / "gun.png")
                    for view in ("rear", "side"):
                        (OUT_DIR / f"gun.{view}.png").unlink(missing_ok=True)
                        if views:
                            Image.new("RGB", (64, 64), (90, 60, 200)).save(OUT_DIR / f"gun.{view}.png")
                    with (
                        mock.patch.object(serve, "get_hunyuan_pipeline", return_value=lambda **kw: [box.copy()]),
                        mock.patch.object(serve, "clean_trimesh", side_effect=lambda m: m),
                        mock.patch.object(serve, "unload_models"),
                        mock.patch.object(serve, "get_background_remover", return_value=lambda image: image),
                        mock.patch.object(serve, "get_sf3d_pipeline", return_value=sf3d),
                        mock.patch.object(serve, "run_sf3d_triplane_encoding", return_value=([], {})),
                        mock.patch.object(serve, "bake_sf3d_triplane_onto_mesh", return_value=(painted.copy(), Image.new("RGB", (8, 8)))) as bake,
                    ):
                        meta = serve.generate_3d_mesh({"source_url": "/outputs/gun.png", "engine_3d": engine, "rear_view": asked, "seed": 6})
                    self.assertEqual(bake.called, asked or engine == "hunyuan_sf3d")
                    self.assertEqual("Atlas" in meta["engine"], not bake.called)
                    if views:
                        self.assertEqual(bake.call_args.kwargs["rear_rgba"].size, (64, 64))
                        self.assertEqual(bake.call_args.kwargs["side_rgba"].size, (64, 64))

    def test_the_obj_download_packs_the_shown_model_with_its_colours(self):
        import http.client
        import io
        import tempfile
        import threading
        import zipfile

        import numpy as np
        import trimesh
        from trimesh.visual.material import PBRMaterial

        def box(at, material, colours=None):
            part = trimesh.creation.box(transform=trimesh.transformations.translation_matrix([at, 0, 0]))
            part.visual = trimesh.visual.TextureVisuals(uv=np.full((8, 2), 0.5), material=material)
            if colours is not None:
                part.visual.vertex_attributes["color"] = np.array(colours, np.uint8)
            return part

        for item, paint in {"red": (200, 10, 10), "blue": (10, 10, 200)}.items():
            scene = trimesh.Scene()
            scene.add_geometry(box(0, PBRMaterial(baseColorTexture=Image.new("RGB", (8, 8), paint))), geom_name="geometry_0")
            scene.add_geometry(box(2, PBRMaterial(), [[255, 128, 0, 255]] * 4 + [[51, 26, 0, 255]] * 4), geom_name="fittings_0")
            scene.add_geometry(box(4, PBRMaterial(baseColorFactor=[0, 0, 0, 255], emissiveFactor=[1.0, 0.6, 0.2])), geom_name="windows")
            scene.add_geometry(box(6, PBRMaterial(baseColorFactor=[0, 0, 0, 255], emissiveFactor=[0.2, 0.8, 1.0])), geom_name="nozzle_glow")
            scene.add_geometry(box(8, PBRMaterial(baseColorFactor=[184, 219, 255, 51], alphaMode="BLEND")), geom_name="glass")
            scene.add_geometry(box(10, PBRMaterial(baseColorTexture=Image.new("RGB", (8, 8), "white"), emissiveFactor=[0.06, 0.08, 0.1])), geom_name="glass_bulkhead")
            scene.export(str(OUT_DIR / f"{item}.glb"))
        (OUT_DIR / "red.obj").write_text("an old file from before the hull was rebuilt")

        server = serve.ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def download(name):
            link = http.client.HTTPConnection("127.0.0.1", server.server_address[1])
            self.addCleanup(link.close)
            link.request("GET", f"/outputs/{name}?dl=1")
            reply = link.getresponse()
            return reply, reply.read()

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for item in ("red", "blue"):
            reply, data = download(f"{item}.obj")
            self.assertEqual((reply.status, reply.headers["content-type"], reply.headers["content-disposition"]), (200, "application/zip", f'attachment; filename="{item}-obj.zip"'))
            zipfile.ZipFile(io.BytesIO(data)).extractall(folder)
        for item, paint in {"red": (200, 10, 10), "blue": (10, 10, 200)}.items():
            loaded = {g.visual.material.name: g for g in trimesh.load(folder / f"{item}.obj", force="scene").geometry.values()}
            self.assertEqual(sorted(loaded), [f"{item}_{n}" for n in ("fittings_0", "geometry_0", "glass", "glass_bulkhead", "nozzle_glow", "windows")])
            self.assertEqual({len(g.faces) for g in loaded.values()}, {12})
            self.assertEqual(loaded[f"{item}_geometry_0"].visual.material.image.convert("RGB").getpixel((4, 4)), paint)
            self.assertEqual(loaded[f"{item}_windows"].visual.material.diffuse[:3].tolist(), [255, 153, 51])
            self.assertEqual(loaded[f"{item}_glass_bulkhead"].visual.material.diffuse[:3].tolist(), [255, 255, 255])
            fitting = loaded[f"{item}_fittings_0"]
            shades = fitting.visual.to_color().vertex_colors[:, :3].astype(int)
            for vertex, shade in zip(fitting.vertices, shades):
                linear = np.array([255, 128, 0] if vertex[0] < 2 else [51, 26, 0]) / 255
                np.testing.assert_allclose(shade, linear ** (1 / 2.2) * 255, atol=4)
            self.assertIn("d 0.2000", (folder / f"{item}.mtl").read_text().split(f"newmtl {item}_glass\n")[1].split("newmtl")[0])
        for name in ("missing.obj", "/", ""):
            self.assertEqual(download(name)[0].status, 404)

    def test_deleting_an_item_removes_the_obj_files_of_older_versions(self):
        for name in ("red.obj", "red.mtl", "blue.obj"):
            (OUT_DIR / name).write_text("x")
        serve.delete_output_item({"id": "red"})
        self.assertEqual([f.name for f in OUT_DIR.iterdir()], ["blue.obj"])

    def test_hull_plating_is_kept_off_objects_that_are_not_ships(self):
        import trimesh

        box = trimesh.creation.box()
        (OUT_DIR / "skel.json").write_text(json.dumps({"ship_skeleton": "cruiser"}))
        for name in ("plain", "skel"):
            Image.new("RGBA", (64, 64), (90, 60, 200, 255)).save(OUT_DIR / f"{name}.png")
        for prompt, source, asked, want in (
            ("plasma turret", "plain", True, False),
            ("plasma turret", "skel", True, True),
            ("heavy cruiser", "plain", True, True),
            ("heavy cruiser", "plain", False, False),
            ("", "plain", True, True),
        ):
            with self.subTest(prompt=prompt, source=source, asked=asked), mock.patch.object(serve, "unload_models"), mock.patch.object(serve, "generate_sf3d_mesh_and_texture", return_value=(box.copy(), Image.new("RGB", (8, 8)))) as made:
                serve.generate_3d_mesh({"source_url": f"/outputs/{source}.png", "prompt": prompt, "engine_3d": "sf3d", "remove_bg": False, "material_regions": {"plating": asked, "hull": "auto"}})
                self.assertEqual(made.call_args.kwargs["material_regions"], {"plating": want, "hull": "auto"})

    def test_a_ship_made_without_a_prompt_keeps_its_plating_when_rendered_again(self):
        import trimesh

        Image.new("RGBA", (64, 64), (90, 60, 200, 255)).save(OUT_DIR / "largeCargo.png")
        body = {"source_url": "/outputs/largeCargo.png", "engine_3d": "sf3d", "remove_bg": False, "material_regions": {"plating": True}}
        with mock.patch.object(serve, "unload_models"), mock.patch.object(serve, "generate_sf3d_mesh_and_texture", side_effect=lambda *a, **k: (trimesh.creation.box(), Image.new("RGB", (8, 8)))) as made:
            for prompt in ("", "largeCargo"):
                with self.subTest(prompt=prompt):
                    item = serve.generate_3d_mesh(body | {"prompt": prompt})
                    self.assertEqual((item["prompt"], item["title"]), ("", "largeCargo"))
                    self.assertTrue(made.call_args.kwargs["material_regions"]["plating"])

    def test_the_concept_gets_a_white_background_with_and_without_extra_views(self):
        for rear_view in (True, False):
            for prompt, isolate, want in (("plasma turret", True, 1), ("plasma turret on a white background", True, 1), ("plasma turret", False, 0)):
                with self.subTest(prompt=prompt, isolate=isolate, rear_view=rear_view), mock.patch.object(serve, "generate_2d_image", return_value={"url": "/outputs/x.png", "seed": 1}) as drawn, mock.patch.object(serve, "generate_3d_mesh", side_effect=InterruptedError):
                    with self.assertRaises(InterruptedError):
                        serve.generate_text_to_3d({"prompt": prompt, "rear_view": rear_view, "auto_isolate_prompt": isolate, "engine_3d": "hunyuan_sf3d"})
                    sent = drawn.call_args.args[0]["prompt"]
                    self.assertEqual(sent.count("white"), want)
                    self.assertNotIn("white studio", serve.rear_view_sheet_prompt(sent, False).split("The object: ")[1])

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

    def test_small_twin_nozzles_under_a_wide_wing_each_get_an_anchor(self):
        import trimesh

        parts = [trimesh.creation.box(extents=[0.6, 0.4, 4.0]), trimesh.creation.box(extents=[7.0, 0.04, 1.5])]
        for x in (-0.18, 0.18):
            nozzle = trimesh.creation.cylinder(radius=0.09, height=0.3, sections=64)
            nozzle.apply_translation([x, 0.0, -2.15])
            parts.append(nozzle)
        scene = trimesh.Scene(trimesh.util.concatenate(parts))
        serve.add_engine_anchors(scene)
        engines = sorted(scene.graph[n][0][:3, 3].tolist() for n in scene.graph.nodes if str(n).startswith("engine_"))
        self.assertEqual(len(engines), 2)
        for (x, _, z), want_x in zip(engines, (-0.18, 0.18)):
            self.assertAlmostEqual(x, want_x, delta=0.03)
            self.assertAlmostEqual(z, -2.3, delta=0.05)

    def test_a_tiny_tail_stub_does_not_shrink_the_nozzle_search_to_a_fake_nozzle(self):
        import numpy as np
        import trimesh

        body = trimesh.creation.box(extents=[0.6, 0.4, 2.4])
        body.apply_translation([0.0, 0.0, 0.4])
        stub = trimesh.creation.cylinder(radius=0.05, height=1.2, sections=32)
        stub.apply_translation([0.0, 0.1, -1.4])
        parts = [body, stub, trimesh.creation.box(extents=[4.0, 0.04, 1.0])]
        for x in (-0.5, 0.5):
            nacelle = trimesh.creation.cylinder(radius=0.15, height=1.0, sections=48)
            nacelle.apply_translation([x, 0.0, -0.3])
            parts.append(nacelle)
        scene = trimesh.Scene(trimesh.util.concatenate(parts))
        stub_end_only = lambda mesh, rear, lo, width, res=160: rear & (mesh.triangles_center[:, 2] < lo[2] + 0.01)
        with mock.patch.object(serve, "faces_in_thick_rear_parts", stub_end_only):
            nozzles = serve.rear_nozzles(scene)
        self.assertFalse([n for n in nozzles if n[3] < 0.02 * 3.6], nozzles)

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

    def test_dark_saturated_teal_canopy_is_glass_while_a_bright_vivid_glow_stays_emissive(self):
        from PIL import ImageDraw

        img = Image.new("RGB", (400, 400), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 120, 360, 280], fill=(150, 152, 158))
        draw.ellipse([60, 150, 150, 250], fill=(45, 105, 112))
        draw.ellipse([300, 180, 350, 215], fill=(90, 170, 255))
        cls = serve.decode_material_id_image(serve.generate_material_id_map(img))
        self.assertEqual(cls[200, 105], serve.GLASS_MATID)
        self.assertEqual(cls[197, 325], 5)

    def test_shaded_teal_joined_to_a_canopy_is_glass_but_a_loose_patch_and_blue_grey_spine_are_not(self):
        from PIL import ImageDraw

        img = Image.new("RGB", (400, 400), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 120, 360, 280], fill=(150, 152, 158))
        draw.rectangle([150, 195, 340, 205], fill=(60, 72, 78))
        draw.ellipse([60, 160, 140, 240], fill=(15, 45, 50))
        draw.pieslice([60, 160, 140, 240], 180, 360, fill=(45, 105, 112))
        draw.ellipse([280, 140, 320, 170], fill=(15, 45, 50))
        cls = serve.decode_material_id_image(serve.generate_material_id_map(img))
        self.assertEqual(cls[180, 100], serve.GLASS_MATID)
        self.assertEqual(cls[220, 100], serve.GLASS_MATID)
        self.assertNotEqual(cls[155, 300], serve.GLASS_MATID)
        self.assertNotEqual(cls[200, 250], serve.GLASS_MATID)

    def test_navy_and_mid_blue_paint_stay_paint_not_glass(self):
        from PIL import ImageDraw

        for paint in ((20, 40, 120), (30, 60, 140), (40, 60, 110), (40, 90, 150)):
            img = Image.new("RGB", (400, 400), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            draw.rectangle([40, 120, 360, 280], fill=(150, 152, 158))
            draw.rectangle([60, 190, 340, 210], fill=paint)
            draw.ellipse([200, 140, 260, 180], fill=paint)
            cls = serve.decode_material_id_image(serve.generate_material_id_map(img))
            self.assertNotEqual(cls[200, 150], serve.GLASS_MATID, paint)
            self.assertNotEqual(cls[160, 230], serve.GLASS_MATID, paint)

    def test_a_long_muted_blue_stripe_is_paint_while_a_short_patch_of_that_colour_is_glass(self):
        from PIL import ImageDraw

        img = Image.new("RGB", (400, 400), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 120, 360, 280], fill=(225, 226, 228))
        draw.rectangle([50, 255, 350, 267], fill=(90, 125, 165))
        draw.ellipse([90, 150, 170, 210], fill=(90, 125, 165))
        cls = serve.decode_material_id_image(serve.generate_material_id_map(img))
        self.assertNotEqual(cls[261, 200], serve.GLASS_MATID)
        self.assertEqual(cls[180, 130], serve.GLASS_MATID)

        slender = Image.new("RGB", (800, 200), (255, 255, 255))
        draw = ImageDraw.Draw(slender)
        draw.rectangle([50, 55, 750, 145], fill=(225, 226, 228))
        draw.ellipse([300, 82, 485, 118], fill=(90, 125, 165))
        cls = serve.decode_material_id_image(serve.generate_material_id_map(slender))
        self.assertEqual(cls[100, 390], serve.GLASS_MATID)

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

    def test_top_canopy_lid_is_plain_dark_even_with_a_cockpit_wall(self):
        import numpy as np
        import trimesh

        ship = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
        ship.unmerge_vertices()
        wall = Image.new("RGB", (64, 64), (230, 230, 230))
        top = ship.triangles_center[:, 1] > 0.6
        lid, lids = serve.glass_bulkhead(ship, top, wall, sink=0.5)
        self.assertIsNone(lid.visual.material.baseColorTexture)
        self.assertEqual(list(lid.visual.material.baseColorFactor), serve.GLASS_BULKHEAD_COLOR)
        _, flush = serve.glass_bulkhead(ship, top)
        centre, normal, radius, depth = lids[0][:4]
        self.assertGreater(depth, flush[0][3] + 0.2 * radius)
        np.testing.assert_allclose((flush[0][0] - centre) @ normal, depth - flush[0][3], atol=1e-9)
        self.assertGreater(float(centre[1]), -1.0)

    def test_flat_top_window_lid_stays_inside_a_thin_deck(self):
        import numpy as np
        import trimesh

        deck = trimesh.creation.box(extents=[2.0, 0.1, 2.0]).subdivide_to_size(0.1)
        deck.unmerge_vertices()
        c = deck.triangles_center
        window = (c[:, 1] > 0.04) & (np.linalg.norm(c[:, [0, 2]], axis=1) < 0.5)
        sag = (deck.vertices[:, 1] > 0.04) & (np.linalg.norm(deck.vertices[:, [0, 2]], axis=1) < 0.4)
        for flip in (False, True):
            ship = deck.copy()
            ship.vertices[sag, 1] -= 0.004
            if flip:
                ship.vertices[:, 1] *= -1
            lid, lids = serve.glass_bulkhead(ship, window, sink=0.5)
            top = float(ship.vertices[:, 1].max()) if not flip else float(-ship.vertices[:, 1].min())
            ys = lid.vertices[:, 1] * (-1 if flip else 1)
            self.assertLessEqual(float(ys.max()), top + 1e-6)
            self.assertGreaterEqual(float(ys.min()), -top - 1e-6)
            for name, part in serve.cockpit_interior(*lids[0][:5]):
                pys = part.vertices[:, 1] * (-1 if flip else 1)
                self.assertLessEqual(float(pys.max()), top + 1e-6, name)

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
        _, lids = serve.glass_bulkhead(ship, keep, sink=0.5)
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


class Sf3dTiltTest(unittest.TestCase):
    def turret(self):
        import trimesh

        def at(part, x, y, z):
            part.apply_translation([x, y, z])
            return part

        return trimesh.util.concatenate([
            at(trimesh.creation.box(extents=[2.0, 0.4, 1.8]), 0, 0.2, 0),
            at(trimesh.creation.box(extents=[0.6, 0.6, 0.6]), 0, 0.7, 0),
            at(trimesh.creation.box(extents=[0.3, 0.3, 1.4]), 0, 1.0, 0.3),
        ])

    def test_a_shape_leaning_with_the_drawing_is_stood_level(self):
        import numpy as np
        import trimesh

        turn = trimesh.transformations.rotation_matrix
        for lean in (0, 25, 35, 50):
            with self.subTest(lean=lean):
                mesh = self.turret()
                frame = turn(0.0, [0, 1, 0])
                frame[:3, 3] = [0.0, 1.0, 1.0]
                back = turn(np.radians(-lean), [1, 0, 0])
                mesh.apply_transform(back)
                self.assertAlmostEqual(float(np.degrees(serve.camera_tilt(mesh))), lean, delta=1)
                marked = np.zeros(len(mesh.faces), bool)
                mesh.metadata["spin_part"] = marked, back @ frame
                pivot = mesh.triangles_center[-1] - (back @ frame)[:3, 3]
                serve.stand_level(mesh)
                kept, placed = mesh.metadata["spin_part"]
                self.assertIs(kept, marked)
                np.testing.assert_allclose(placed[:3, :3] @ placed[:3, :3].T, np.eye(3), atol=1e-6)
                np.testing.assert_allclose(np.abs(placed[:3, 1]), [0, 1, 0], atol=0.03)
                scale = 3.6 / max(self.turret().extents)
                self.assertAlmostEqual(float(np.linalg.norm(mesh.triangles_center[-1] - placed[:3, 3])), scale * float(np.linalg.norm(pivot)), delta=1e-4)
                np.testing.assert_allclose(mesh.extents, self.turret().extents * scale, atol=0.1)
                floor = mesh.triangles_center[:, 1] < mesh.bounds[0, 1] + 0.05
                self.assertAlmostEqual(float(mesh.area_faces[floor].sum()), 3.6 * scale**2, delta=0.6)

    def test_a_shape_without_level_surfaces_stays_as_drawn(self):
        import trimesh

        self.assertEqual(serve.camera_tilt(trimesh.creation.icosphere(subdivisions=4)), 0.0)

    def test_the_sf3d_engine_delivers_a_level_model(self):
        import numpy as np
        import trimesh

        mesh = self.turret()
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-35), [1, 0, 0]))
        Image.new("RGBA", (64, 64), (90, 60, 200, 255)).save(OUT_DIR / "plain.png")
        with mock.patch.object(serve, "unload_models"), mock.patch.object(serve, "generate_sf3d_mesh_and_texture", return_value=(mesh, Image.new("RGB", (8, 8)))):
            item = serve.generate_3d_mesh({"source_url": "/outputs/plain.png", "engine_3d": "sf3d", "remove_bg": False})
        shown = trimesh.load(OUT_DIR / item["name"], force="mesh")
        up = np.abs(shown.face_normals[:, 1]) > 0.99
        self.assertGreater(float(shown.area_faces[up].sum() / shown.area), 0.4)


class BlueprintSheetTest(unittest.TestCase):
    def test_crop_picks_the_biggest_drawing_on_a_white_sheet(self):
        import numpy as np
        sheet = np.full((400, 300, 3), 255, np.uint8)
        sheet[20:40, 200:280] = 90
        sheet[100:350, 30:150] = 60
        sheet[360:380, 20:60] = 0
        crop = np.asarray(serve.largest_view_crop(Image.fromarray(sheet)))
        dark = crop.min(axis=2) < 200
        ys, xs = np.where(dark)
        self.assertAlmostEqual(np.ptp(ys) / np.ptp(xs), 250 / 120, delta=0.1)
        self.assertEqual(crop.shape[0], crop.shape[1])

    def test_nose_up_top_view_lands_nose_forward_and_paints_from_the_top_view(self):
        import numpy as np
        import trimesh
        rotation = serve.BLUEPRINT_NOSE_UP_TO_SHIP
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0)
        nose_up_tip, camera_side = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
        np.testing.assert_allclose(rotation @ nose_up_tip, [0, 0, 1])
        np.testing.assert_allclose(rotation @ camera_side, [0, 1, 0])
        top = np.zeros((100, 100, 4), np.uint8)
        top[10:90, 30:70, 3] = 255
        top[10:30, 30:70, :3] = [255, 0, 0]
        top[30:90, 30:50, :3] = [0, 255, 0]
        top[30:90, 50:70, :3] = [0, 0, 255]
        verts = np.array([[0.0, 0.0, 1.0], [0.9, 0.0, -1.0], [-0.9, 0.0, -1.0]])
        painted, texture = serve.top_view_texture(trimesh.Trimesh(verts, [[0, 1, 2], [0, 2, 1]], process=False), Image.fromarray(top))
        uv = painted.visual.uv[painted.faces[0]]
        pixels = np.asarray(texture)
        def colour_at(u, v):
            return tuple(pixels[int((1 - v) * pixels.shape[0]), int(u * pixels.shape[1])])
        self.assertEqual(colour_at(*uv[0]), (255, 0, 0))
        self.assertEqual(colour_at(*uv[1]), (0, 255, 0))
        self.assertEqual(colour_at(*uv[2]), (0, 0, 255))
        self.assertEqual(colour_at(*(0.75 * uv[1] + 0.25 * uv[2])), (0, 255, 0))

    def test_a_sideways_top_view_is_turned_nose_up(self):
        import numpy as np
        from PIL import ImageDraw
        upright = Image.new("RGBA", (300, 300))
        draw = ImageDraw.Draw(upright)
        draw.polygon([(150, 20), (210, 240), (90, 240)], fill=(120, 120, 120, 255))
        draw.rectangle((80, 200, 100, 270), fill=(60, 60, 60, 255))
        draw.rectangle((200, 200, 220, 270), fill=(60, 60, 60, 255))
        for turn in (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270):
            with self.subTest(turn=turn):
                drawn = upright if turn is None else upright.transpose(turn)
                np.testing.assert_array_equal(np.asarray(serve.nose_up(drawn)), np.asarray(upright))
        square = Image.new("RGBA", (60, 60), (90, 90, 90, 255))
        self.assertIs(serve.nose_up(square), square)
        side_module = Image.new("RGBA", (600, 600))
        draw = ImageDraw.Draw(side_module)
        draw.rectangle((200, 60, 300, 540), fill=(120, 120, 120, 255))
        draw.rectangle((300, 270, 340, 330), fill=(120, 120, 120, 255))
        self.assertIs(serve.nose_up(side_module), side_module)
        empty = Image.new("RGBA", (60, 60))
        self.assertIs(serve.nose_up(empty), empty)

    def test_the_belly_does_not_repeat_the_details_drawn_on_top(self):
        import numpy as np
        import trimesh
        top = np.full((200, 200, 4), [150, 150, 150, 255], np.uint8)
        top[96:104, 96:104, :3] = [255, 0, 0]
        plate = trimesh.creation.box(extents=[2.0, 0.2, 2.0]).subdivide().subdivide()
        painted, texture = serve.top_view_texture(plate, Image.fromarray(top))
        np.testing.assert_allclose(painted.triangles, plate.triangles)
        pixels, colours = np.asarray(texture).astype(int), {}
        for side in (1, -1):
            facing = painted.face_normals[:, 1] * side > 0.9
            uv = painted.visual.uv[painted.faces[facing]].mean(axis=1)
            middle = np.array([(uv[:, 0].min() + uv[:, 0].max()) / 2, 0.5])
            colours[side] = pixels[int((1 - middle[1]) * 200), int(middle[0] * 400)]
        self.assertEqual(colours[1].tolist(), [255, 0, 0])
        self.assertLess(np.ptp(colours[-1]), 60)
        self.assertLess(colours[-1].max(), 150)

    def test_a_huge_blueprint_keeps_its_texture_within_gpu_limits(self):
        import trimesh
        _, texture = serve.top_view_texture(trimesh.creation.box(), Image.new("RGBA", (4900, 4900), (90, 90, 90, 255)))
        self.assertEqual(texture.size, (4096, 2048))

    def test_the_blueprint_engine_turns_the_drawing_before_building(self):
        import numpy as np
        import trimesh
        from PIL import ImageDraw
        drawing = Image.new("RGB", (300, 300), "white")
        ImageDraw.Draw(drawing).polygon([(280, 150), (40, 220), (40, 80)], fill=(90, 90, 90))
        ImageDraw.Draw(drawing).rectangle((96, 146, 104, 154), fill=(190, 20, 20))
        drawing.save(OUT_DIR / "side.png")
        seen, redness = [], {}

        def pipeline(image, **named):
            seen.append(np.asarray(image["front"].getchannel("A")) > 128)
            np.testing.assert_array_equal(np.asarray(image["back"].getchannel("A")) > 128, seen[0][:, ::-1])
            for side, view in image.items():
                pixels = np.asarray(view.convert("RGB")).astype(int)
                redness[side] = (pixels[:, :, 0] - pixels[:, :, 1]).max()
            return [trimesh.creation.box(extents=[0.5, 1.0, 0.2])]

        cut_out = lambda image: Image.fromarray(np.dstack([np.asarray(image), np.where(np.asarray(image).min(axis=2) < 200, 255, 0).astype(np.uint8)]))
        with mock.patch.object(serve, "get_hunyuan_pipeline", return_value=pipeline), mock.patch.object(serve, "unload_models"), mock.patch.object(serve, "get_background_remover", return_value=cut_out):
            item = serve.generate_3d_mesh({"source_url": "/outputs/side.png", "engine_3d": "blueprint_mv", "remove_bg": False})
        self.assertGreater(redness["front"], 150)
        self.assertLess(redness["back"], 50)
        rows = np.flatnonzero(seen[0].any(axis=1))
        widths = seen[0][rows].sum(axis=1)
        self.assertLess(widths[: len(rows) // 10].mean(), 0.3 * widths[-len(rows) // 10 :].mean())
        self.assertEqual(int(np.argmax(item["extents"])), 2)

    def test_exploded_parts_joined_by_thin_arrows_lose_to_the_solid_top_view(self):
        import numpy as np
        sheet = np.full((800, 600, 3), 255, np.uint8)
        sheet[40:300, 200:360] = 80
        for y in range(350, 760, 80):
            for x in (60, 260, 460):
                sheet[y:y + 45, x:x + 70] = 80
        sheet[350:760, 94:96] = 0
        sheet[350:760, 294:296] = 0
        sheet[370:372, 60:530] = 0
        crop = np.asarray(serve.largest_view_crop(Image.fromarray(sheet)))
        ys, xs = np.where(crop.min(axis=2) < 200)
        self.assertAlmostEqual(np.ptp(ys) / np.ptp(xs), 260 / 160, delta=0.1)

    def test_thin_line_art_sheet_still_crops_the_biggest_outline(self):
        import numpy as np
        from PIL import ImageDraw
        sheet = Image.new("RGB", (2400, 1600), "white")
        draw = ImageDraw.Draw(sheet)
        draw.rectangle((200, 200, 900, 1400), outline="black", width=3)
        draw.rectangle((1400, 300, 1800, 500), outline="black", width=3)
        crop = np.asarray(serve.largest_view_crop(sheet))
        self.assertEqual(crop.shape[0], crop.shape[1])
        ys, xs = np.where(crop.min(axis=2) < 200)
        self.assertAlmostEqual(np.ptp(ys) / np.ptp(xs), 1200 / 700, delta=0.1)

    def test_text_to_3d_rejects_the_blueprint_engine_before_drawing(self):
        with mock.patch.object(serve, "generate_2d_image") as draw:
            with self.assertRaises(ValueError):
                serve.generate_text_to_3d({"prompt": "fighter", "engine_3d": "blueprint_mv"})
        draw.assert_not_called()

    def test_transparent_single_top_view_keeps_its_drawing(self):
        import numpy as np
        top = np.zeros((200, 200, 4), np.uint8)
        top[40:160, 80:120] = [90, 90, 90, 255]
        crop = np.asarray(serve.largest_view_crop(Image.fromarray(top)))
        ys, xs = np.where(crop.min(axis=2) < 200)
        self.assertAlmostEqual(np.ptp(ys) / np.ptp(xs), 120 / 40, delta=0.2)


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
        no_fit = mock.patch.object(serve, "project_photo_onto_uv_pixels", side_effect=lambda mesh, pos, nrm, albedo, source, **kw: (albedo, 0.0, 0.0, False, None, None, 1.0, {}))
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

    def test_a_skeleton_switches_trellis_to_the_guided_runner_with_skeleton_points(self):
        import numpy as np

        seen = {}

        def fake(cmd, env, **kwargs):
            seen["cmd"] = cmd
            seen["points"] = np.load(cmd[cmd.index("--skeleton-points") + 1])
            return self.fake_trellis(cmd, env, **kwargs)

        with mock.patch.object(serve, "TRELLIS_BIN", Path(sys.executable)), mock.patch.object(serve.subprocess, "run", side_effect=fake):
            serve.generate_trellis2_mesh(blank_rgba(), 7, 6000, skeleton="lightFighter")
        self.assertEqual(seen["cmd"][0], str(Path(sys.executable).parent / "python"))
        self.assertTrue(seen["cmd"][1].endswith("trellis_guided.py"))
        self.assertEqual(seen["points"].shape[1], 3)
        self.assertGreater(len(seen["points"]), 1000)
        self.assertGreater(float(np.ptp(seen["points"][:, 2])), 3.0)

    def test_a_slow_trellis_run_is_repeated_at_512(self):
        import subprocess

        for skeleton, slow, want in ((None, (), "1024"), (None, ("1024",), "512"), ("lightFighter", ("1024",), "512"), (None, ("1024", "512"), None)):
            tried = []

            def fake(cmd, env, timeout, **kwargs):
                resolution = cmd[cmd.index("--pipeline-type") + 1]
                tried.append(resolution)
                if resolution in slow:
                    Path(cmd[cmd.index("--output") + 1] + ".glb").write_bytes(b"half written")
                    raise subprocess.TimeoutExpired(cmd, timeout)
                self.assertEqual("--skeleton-points" in cmd, skeleton is not None)
                return self.fake_trellis(cmd, env, **kwargs)

            with self.subTest(skeleton=skeleton, slow=slow), mock.patch.object(serve, "TRELLIS_BIN", Path(sys.executable)), mock.patch.object(serve.subprocess, "run", side_effect=fake):
                if want is None:
                    with self.assertRaisesRegex(RuntimeError, "both 1024 and 512"):
                        serve.generate_trellis2_mesh(blank_rgba(), 7, 6000, skeleton=skeleton)
                else:
                    mesh, _ = serve.generate_trellis2_mesh(blank_rgba(), 7, 6000, skeleton=skeleton)
                    self.assertEqual(mesh.metadata["trellis_resolution"], want)
                self.assertEqual(tried, ["1024", "512"] if slow else ["1024"])

    def test_only_a_known_skeleton_from_an_outputs_item_guides_trellis(self):
        import json as _json

        (OUT_DIR / "skel-item.json").write_text(_json.dumps({"ship_skeleton": "lightFighter"}))
        (OUT_DIR / "odd-item.json").write_text(_json.dumps({"ship_skeleton": "../x"}))
        self.assertEqual(serve.source_ship_skeleton("/outputs/skel-item.png"), "lightFighter")
        self.assertIsNone(serve.source_ship_skeleton("/outputs/odd-item.png"))
        self.assertIsNone(serve.source_ship_skeleton("/outputs/missing.png"))
        self.assertIsNone(serve.source_ship_skeleton("/samples/skel-item.png"))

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

    def test_a_diagonal_trellis_ship_is_straightened_and_round_or_straight_shapes_keep_their_yaw(self):
        import numpy as np
        import trimesh

        def turned(shape, degrees):
            return shape.copy().apply_transform(trimesh.transformations.rotation_matrix(np.radians(degrees), [0, 1, 0]))

        hull = trimesh.creation.box(extents=[1.0, 0.5, 4.0]).subdivide_to_size(0.2)
        for degrees in (42, -30, 62):
            with self.subTest(degrees=degrees):
                ship = turned(hull, degrees)
                extents = sorted(turned(ship, np.degrees(serve.diagonal_yaw(ship))).extents)
                self.assertAlmostEqual(extents[2], 4.0, delta=0.05)
                self.assertAlmostEqual(extents[1], 1.0, delta=0.05)
        self.assertEqual(serve.diagonal_yaw(turned(hull, 3)), 0.0)
        pod = trimesh.creation.box(extents=[1.2, 0.4, 1.6]).subdivide_to_size(0.2).apply_translation([1.1, 0.0, -1.2])
        spear = trimesh.creation.box(extents=[0.1, 0.1, 3.0]).subdivide_to_size(0.1)
        body = trimesh.creation.box(extents=[0.6, 2.0, 0.4]).subdivide_to_size(0.2)
        for case, shape in {"side pod": trimesh.util.concatenate([hull, pod]), "spear": trimesh.util.concatenate([body, turned(spear, 40)])}.items():
            with self.subTest(case):
                self.assertEqual(serve.diagonal_yaw(shape), 0.0)
        self.assertEqual(serve.diagonal_yaw(turned(trimesh.creation.box(extents=[1.0, 2.0, 1.1]).subdivide_to_size(0.2), 30)), 0.0)

    def test_the_concept_is_projected_into_the_trellis_texture_when_the_camera_fits(self):
        import numpy as np

        def projection(coverage):
            def fake(mesh, pos, nrm, albedo, source, **kw):
                return np.tile([0.0, 0.0, 1.0], (len(albedo), 1)), 0.9, coverage, True, None, None, 1.0, {}

            return fake

        for coverage, expected in ((0.4, (0, 0, 255)), (0.0, (200, 10, 10))):
            with mock.patch.object(serve, "TRELLIS_BIN", Path(sys.executable)), mock.patch.object(serve.subprocess, "run", side_effect=self.fake_trellis), mock.patch.object(serve, "project_photo_onto_uv_pixels", side_effect=projection(coverage)):
                mesh, albedo = serve.generate_trellis2_mesh(blank_rgba(), 7, 6000)
            self.assertIn(expected, [c for _, c in albedo.convert("RGB").getcolors()])
            self.assertIs(mesh.visual.material.baseColorTexture, albedo)

    def test_projected_canopy_glass_becomes_a_glass_part_and_detail_maps_reach_the_material(self):
        import numpy as np

        def fake(mesh, pos, nrm, albedo, source, **kw):
            self.assertIn("material_id_2d", kw)
            matid = np.where(pos[:, 2] > 0.0, serve.GLASS_MATID, 1)
            return albedo, 0.9, 0.5, True, matid, None, 1.0, {}

        def fake_trellis(cmd, env, **kwargs):
            import trimesh

            box = trimesh.creation.box(extents=[0.7, 0.25, 1.0]).subdivide().subdivide().subdivide()
            uv = (box.vertices[:, [0, 2]] - box.vertices[:, [0, 2]].min(axis=0)) / [0.7, 1.0]
            box.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (64, 64), (200, 200, 200))))
            box.export(cmd[cmd.index("--output") + 1] + ".glb")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(serve, "TRELLIS_BIN", Path(sys.executable)), mock.patch.object(serve.subprocess, "run", side_effect=fake_trellis), mock.patch.object(serve, "project_photo_onto_uv_pixels", side_effect=fake):
            mesh, _ = serve.generate_trellis2_mesh(blank_rgba(), 7, 6000, np.ones((64, 64), dtype=np.int32))
        glass = mesh.metadata["glass_part"]
        self.assertTrue(glass.any())
        self.assertGreater(float(mesh.triangles_center[glass, 2].mean()), 0.15)
        upward = glass & (mesh.face_normals[:, 1] > 0.5)
        self.assertTrue(upward.any())
        self.assertGreater(float(mesh.triangles_center[upward, 1].min()), float(mesh.bounds[1, 1]) - 0.05)
        self.assertIsNotNone(mesh.visual.material.normalTexture)

    def test_a_failing_projection_keeps_the_trellis_texture(self):
        with mock.patch.object(serve, "TRELLIS_BIN", Path(sys.executable)), mock.patch.object(serve.subprocess, "run", side_effect=self.fake_trellis), mock.patch.object(serve, "project_photo_onto_uv_pixels", side_effect=ValueError("no camera")):
            mesh, albedo = serve.generate_trellis2_mesh(blank_rgba(), 7, 6000)
        self.assertEqual([c for _, c in albedo.convert("RGB").getcolors()], [(200, 10, 10)])
        self.assertIsNone(getattr(mesh.visual.material, "emissiveTexture", None))
        self.assertIsNone(getattr(mesh.visual.material, "normalTexture", None))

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

    def test_canopy_cut_follows_the_field_and_shares_points_across_an_edge(self):
        import numpy as np

        pos = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 1], [0, 0, 1]], dtype=np.float32)
        uv = pos[:, [0, 2]].copy()
        nrm = np.tile([0.0, 1.0, 0.0], (6, 1))
        welded_index = np.array([0, 1, 2, 1, 3, 2])
        out_pos, out_uv, _, inside = serve.cut_corners_along_field(pos, uv, nrm, welded_index, np.array([0.0, 0.5, 3.0, 2.0]))
        self.assertEqual(len(inside), 6)
        shared = np.float32(0.8) * pos[1] + np.float32(0.2) * pos[2]
        first, second = out_pos[:9], out_pos[9:]
        self.assertTrue(any(np.array_equal(p, shared) for p in first))
        self.assertTrue(any(np.array_equal(p, shared) for p in second))
        self.assertTrue(np.allclose(out_uv[:, 0], out_pos[:, 0]))

        out_pos, _, _, inside = serve.cut_corners_along_field(pos, uv, nrm, welded_index, np.array([0.0, 2.0, 2.0, 2.0]))
        lone = out_pos.reshape(-1, 3, 3)[inside][0]
        self.assertTrue(np.allclose(sorted(map(tuple, lone.round(4))), [(0, 0, 0), (0, 0, 0.5), (0.5, 0, 0)]))

    def test_smoothed_canopy_keeps_only_the_top_skin_inside_an_ellipse(self):
        import numpy as np
        import trimesh

        hull = trimesh.creation.box(extents=[1.0, 0.4, 3.0]).subdivide().subdivide().subdivide()
        hull = trimesh.Trimesh(hull.vertices[hull.faces].reshape(-1, 3), np.arange(len(hull.faces) * 3).reshape(-1, 3), process=False)
        hull.visual = trimesh.visual.TextureVisuals(uv=hull.vertices[:, [0, 2]], material=trimesh.visual.material.PBRMaterial())
        c = hull.triangles_center
        rng = np.random.default_rng(0)
        ragged = (np.abs(c[:, 0]) < 0.3 + 0.1 * rng.random(len(c))) & (np.abs(c[:, 2] - 0.5) < 0.6) & (c[:, 1] > -0.1)
        cut, glass = serve.smooth_canopy_outline(hull, ragged)
        top = cut.triangles_center[glass]
        self.assertTrue((top[:, 1] > 0.19).all())
        self.assertLess(float(np.abs(top[:, 0]).max()), 0.45)
        self.assertGreater(float(cut.area_faces[glass].sum()), 0.3)
        self.assertAlmostEqual(float(cut.area), float(hull.area), places=4)
        self.assertEqual(len(serve.glass_bulkhead(cut, glass)[1]), 1)
        underside = c[:, 1] < -0.19
        same, kept = serve.smooth_canopy_outline(hull, underside)
        self.assertIs(same, hull)
        self.assertIs(kept, underside)
        both, kept = serve.smooth_canopy_outline(hull, ragged | underside)
        self.assertTrue((both.triangles_center[kept][:, 1] > 0.19).all())
        from scipy.spatial import ConvexHull

        framed = ragged & (np.abs(c[:, 2] - 0.5) > 0.15)
        split, kept = serve.smooth_canopy_outline(hull, framed)
        plan = split.triangles[kept][:, :, [0, 2]]
        plan_area = 0.5 * np.abs(np.cross(plan[:, 1] - plan[:, 0], plan[:, 2] - plan[:, 0])).sum()
        self.assertGreater(plan_area / ConvexHull(plan.reshape(-1, 2)).volume, 0.95)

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


def inside_showing(scene, hull_faces):
    import numpy as np
    import ship_refit

    triangles = np.concatenate([g.vertices[g.faces] for g in scene.geometry.values()])
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    showing = total = 0
    for toward in ship_refit.sphere_directions(16):
        right = np.cross([0, 1, 0], toward) / np.linalg.norm(np.cross([0, 1, 0], toward))
        screen = np.stack([triangles @ right, triangles @ np.cross(toward, right)], axis=-1)
        screen = (screen - screen.min(axis=(0, 1))) / 0.008 + 2
        width, height = (screen.max(axis=(0, 1)) + 3).astype(int)
        face, _, _ = ship_refit.raster(screen, triangles @ -toward, int(width), int(height))
        hit = face[face >= 0]
        showing += np.sum((hit < hull_faces) & (np.einsum("ij,j->i", normals[hit], toward) < -1e-12))
        total += len(hit)
    return showing / total


class ShipRefitTest(unittest.TestCase):
    def ship(self, nozzles=(-0.3, 0.3), height=0.5, detail=0.12, width=1.1, wing=0.0, bridge=False, fin=0.0, square=False, low=False, bore=0.17):
        import numpy as np
        import trimesh

        parts = [trimesh.creation.box(extents=[width, height, 3.0]).subdivide_to_size(detail)]
        if wing:
            parts.append(trimesh.creation.box(extents=[2.4, wing, 0.5]).subdivide_to_size(detail).apply_translation([0, 0, -1.4]))
        if fin:
            parts.append(trimesh.creation.box(extents=[0.08, fin, 0.4]).subdivide_to_size(detail).apply_translation([0, height / 2 + fin / 2, -1.2]))
        if bridge:
            parts.append(trimesh.creation.box(extents=[0.3, 0.3, 1.2]).subdivide_to_size(detail).apply_translation([0, height / 2 + 0.1, -0.6]))
        for x in nozzles:
            barrel = (trimesh.creation.box(extents=[0.34, 0.34, 0.6]) if square else trimesh.creation.cylinder(radius=bore, height=0.6, sections=48)).subdivide_to_size(0.12)
            barrel.apply_translation([x, 0.4 if bridge and not low else 0.0, -1.5])
            parts.append(barrel)
        hull = trimesh.util.concatenate(parts)
        corners = hull.vertices[hull.faces].reshape(-1, 3)
        columns = int(np.ceil(np.sqrt(len(hull.faces))))
        cell = np.stack(np.divmod(np.arange(len(hull.faces)), columns), axis=1)[:, None]
        uv = ((cell + [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]) / columns).reshape(-1, 2)
        mesh = trimesh.Trimesh(corners, np.arange(len(corners)).reshape(-1, 3), process=False)
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (64, 64), (120, 124, 130))))
        scene = trimesh.Scene()
        scene.add_geometry(mesh, geom_name="hull", node_name="hull")
        return scene

    def refit(self, scene, name):
        import ship_refit

        with mock.patch.object(ship_refit, "TEXTURE_SIZE", 512):
            return serve.refit_large_ship(scene, 3, OUT_DIR / name)

    def test_a_large_ship_gets_fittings_and_engines_and_keeps_its_place_and_raw_copy(self):
        import numpy as np
        import trimesh

        scene = self.ship()
        scene.add_geometry(trimesh.creation.box(extents=[0.06, 0.02, 0.06]), geom_name="glass", node_name="glass")
        glow = scene.geometry["hull"].visual.material
        glow.emissiveTexture, glow.emissiveFactor = Image.new("RGB", (64, 64), (0, 90, 255)), [1.0, 1.0, 1.0]
        before = scene.bounds
        refitted, note = self.refit(scene, "big.raw.glb")
        self.assertEqual(note, " + refit")
        self.assertTrue((OUT_DIR / "big.raw.glb").is_file())
        self.assertLessEqual({"hull", "fittings_0", "nozzle_glow"}, set(refitted.geometry))
        self.assertLess(float(np.abs(refitted.geometry["hull"].bounds[1] - before[1]).max()), 0.05)
        engines = sorted(refitted.graph[n][0][:3, 3].tolist() for n in refitted.graph.nodes if str(n).startswith("engine_"))
        self.assertEqual(len(engines), 2)
        for (x, y, z), want in zip(engines, (-0.3, 0.3)):
            self.assertAlmostEqual(x, want, delta=0.04)
            self.assertAlmostEqual(y, 0.0, delta=0.04)
            self.assertLess(z, -1.5)

        refitted.export(OUT_DIR / "big.glb", extension_webp=True)
        models_dir = Path(tempfile.mkdtemp(prefix="fi-test-models-"))
        with mock.patch.object(serve, "OGAME_MODELS_DIR", str(models_dir)):
            serve.export_to_ogame({"glb_name": "big.glb", "ship_type": "battleship"})
        exported = trimesh.load(models_dir / "battleship.glb", force="scene")
        faces = lambda s: sum(len(g.faces) for g in s.geometry.values())
        self.assertEqual(faces(exported), faces(refitted))
        lit = np.asarray(exported.geometry["hull"].visual.material.emissiveTexture.convert("RGB"), float).reshape(-1, 3)
        self.assertLess(float(np.abs(lit - [0, 90, 255]).max()), 12)
        self.assertGreater(max(exported.geometry["hull"].visual.material.emissiveFactor), 0)
        self.assertTrue(np.allclose(exported.graph["engine_0"][0], refitted.graph["engine_0"][0], atol=1e-4))

    def test_turrets_stand_upright_and_clear_of_a_sloped_deck_with_a_tower(self):
        import numpy as np
        import ship_refit
        import trimesh

        deck = trimesh.creation.box(extents=[1.2, 0.4, 3.2]).subdivide_to_size(0.1)
        deck.vertices[:, 1] -= 0.35 * np.abs(deck.vertices[:, 0]) * (deck.vertices[:, 1] > 0)
        tower = trimesh.creation.box(extents=[1.0, 0.8, 0.1]).subdivide_to_size(0.1).apply_translation([0, 0.1, 0.9])
        hull = trimesh.util.concatenate([deck, tower])
        views, frames, taken, kit = ship_refit.ship_views(hull.vertices, hull.faces), [], ship_refit.Taken(), ship_refit.Kit()
        build = ship_refit.build_turret
        with mock.patch.object(ship_refit, "build_turret", lambda kit, size, drop: (frames.append((kit.matrix.copy(), size, drop)), build(kit, size, drop))):
            ship_refit.add_turrets(kit, views, taken, [], 3.6)

        def inside(points):
            x, y, z = np.abs(np.array(points)[:, 0]), np.array(points)[:, 1], np.array(points)[:, 2]
            return (x < 0.6) & (abs(z) < 1.6) & (y > -0.2) & (y < 0.2 - 0.35 * x) | (x < 0.5) & (abs(z - 0.9) < 0.05) & (abs(y - 0.1) < 0.4)

        self.assertGreater(len(frames), 20)
        self.assertGreater(max(drop for *_, drop in frames), 0.3)
        for frame, size, drop in frames:
            up = frame[1, 1]
            self.assertAlmostEqual(abs(up), 1.0)
            x, y, z = frame[:3, 3]
            rim = [[x + size * a, y + up * 0.15 * size, z + size * b] for a, b in ((1.1, 0), (-1.1, 0), (0, 1.1), (0, -1.1))]
            foot = [[a, y - up * (0.5 + drop) * size, b] for a, _, b in rim]
            guns = [[x + side * size, y + up * 0.5 * size, z + reach * size] for side in (-0.3, 0.3) for reach in np.arange(1.2, 3.8, 0.2)]
            self.assertFalse(inside(rim + guns).any(), (x, y, z, size))
            self.assertTrue(inside(foot).all(), (x, y, z, size))
            self.assertLess(z + 3.7 * size, 1.6)

    def test_smaller_turrets_stand_in_straight_even_rows_that_avoid_what_is_there(self):
        import numpy as np
        import ship_refit
        import trimesh

        hull = trimesh.creation.box(extents=[1.2, 0.4, 3.2]).subdivide_to_size(0.1)
        hull.vertices[:, 0] *= 0.7 - 0.2 * hull.vertices[:, 2]
        raised = trimesh.creation.box(extents=[0.9, 0.1, 0.8]).subdivide_to_size(0.1).apply_translation([-0.5, 0.22, -0.75])
        hull = trimesh.util.concatenate([hull, raised])
        views, turrets, taken = ship_refit.ship_views(hull.vertices, hull.faces), [], ship_refit.Taken()
        obstacles = [np.array([side * 0.3, 0.2, z]) for side in (1, -1) for z in (-0.9, 0.1, 0.8)]
        for obstacle in obstacles:
            taken.add(obstacle, 0.05)
        with mock.patch.object(ship_refit, "build_turret", lambda kit, size, drop: turrets.append((*kit.matrix[:3, 3], size))):
            ship_refit.add_turrets(ship_refit.Kit(), views, taken, [], 3.6)

        turrets = np.array(turrets)
        x, y, z, size = turrets.T
        reach = np.linspace(0, 3.5, 15)[:, None] * [0, 0, 1]
        barrels = turrets[:, None, :3] + reach * size[:, None, None]
        for i, barrel in enumerate(barrels):
            for obstacle in obstacles:
                self.assertGreater(np.linalg.norm(barrel - obstacle, axis=1).min(), 0.05 + 0.5 * size[i])
            others = np.arange(len(turrets)) != i
            gaps = np.linalg.norm(barrel[:, None] - turrets[others, :3], axis=2)
            self.assertTrue((gaps > 1.1 * size[others] + 0.3 * size[i]).all(), turrets[i])
        smaller = turrets[(x > 1e-6) & (size < 0.05)]
        self.assertGreater(len(smaller), 20)
        mirrored = turrets[x < -1e-6] * [-1, 1, 1, 1]
        for spot in smaller:
            twin = np.abs(mirrored - spot)[:, [0, 2, 3]].max(axis=1)
            self.assertLess(twin[np.sign(mirrored[:, 1]) == np.sign(spot[1])].min(), 1e-6)
            steps = smaller[(smaller[:, 3] == spot[3]) & (np.sign(smaller[:, 1]) == np.sign(spot[1]))][:, :3] - spot[:3]
            pitch = 0.02 * np.ceil(6 * spot[3] / 0.02)
            near = steps[np.isclose(np.abs(steps[:, 2]), pitch) & (np.abs(steps[:, 0]) < 0.045)]
            ahead, behind = near[near[:, 2] > 0], near[near[:, 2] < 0]
            self.assertGreater(len(near), 0, spot)
            if len(ahead) and len(behind):
                self.assertAlmostEqual(min(abs(a[0] + b[0]) for a in ahead for b in behind), 0, places=6)
        for row_side in (smaller, mirrored):
            for spot in row_side:
                steps = row_side[(row_side[:, 3] == spot[3]) & (np.sign(row_side[:, 1]) == np.sign(spot[1]))][:, :3] - spot[:3]
                near = steps[np.isclose(np.abs(steps[:, 2]), 0.02 * np.ceil(6 * spot[3] / 0.02)) & (np.abs(steps[:, 0]) < 0.045)]
                self.assertLess(np.abs(near[:, 1]).max(), 0.6 * spot[3], spot)

    def test_plates_keep_every_corner_away_from_what_is_already_there(self):
        import numpy as np
        import ship_refit
        import trimesh

        hull = trimesh.creation.box(extents=[1.2, 0.4, 3.2]).subdivide_to_size(0.1)
        plan, views = ship_refit.PanelPlan(hull.vertices, 0.2, 1), ship_refit.ship_views(hull.vertices, hull.faces)
        count = 3 * plan.STRIDE
        taken, spots = ship_refit.Taken(), [np.array([x, 0.2, z]) for x in (-0.3, 0.3) for z in np.arange(-1.4, 1.5, 0.4)]
        for spot in spots:
            taken.add(spot, 0.03)
        kit = ship_refit.Kit()
        self.assertGreater(ship_refit.add_plates(kit, views, plan, np.full((count, 3), 0.5), lambda points, normals: np.full((len(points), 3), [0.5, 1.0, 1.0]), np.ones(count, bool), np.random.default_rng(1), taken, 1.0, 0.008), 20)
        for finish, _ in kit.finishes:
            self.assertAlmostEqual(finish.rgb[0] / finish.rgb[1], 0.5, delta=0.02)
        vertices, faces, _, _ = kit.mesh()
        plates = ship_refit.ship_views(vertices, faces)["top"]
        over = plates.point[plates.hit & (plates.point[..., 1] > 0.19)]
        for spot in spots:
            self.assertGreater(np.linalg.norm(over - spot, axis=1).min(), 0.02, spot)

    def test_only_detailed_ships_are_refitted_whatever_the_engine_and_the_record_counts_the_fittings(self):
        mesh = self.ship().geometry["hull"]
        Image.open(blank_rgba()).save(OUT_DIR / "refit-source.png")
        body = {"source_url": "/outputs/refit-source.png", "engine_3d": "trellis2", "remove_bg": False, "seed": 5}
        import ship_refit

        turret = {"target_faces": 60000, "prompt": "twin plasma cannon turret"}
        for case, extra, want in (
            ("detail", {"target_faces": 60000}, True), ("low poly", {"target_faces": 6000}, False), ("off", {"target_faces": 60000, "refit": False}, False), ("turret", turret, False),
            ("SF3D", {"target_faces": 60000, "engine_3d": "sf3d"}, True), ("SF3D turret", turret | {"engine_3d": "sf3d"}, False),
        ):
            made = lambda *a, **k: (mesh.copy(), Image.new("RGB", (8, 8)))
            with self.subTest(case), mock.patch.object(ship_refit, "TEXTURE_SIZE", 256), mock.patch.multiple(serve, unload_models=mock.DEFAULT, stand_level=mock.DEFAULT, generate_trellis2_mesh=made, generate_sf3d_mesh_and_texture=made):
                meta = serve.generate_3d_mesh(body | extra)
                self.assertEqual(meta["engine"].endswith("+ refit"), want)
                self.assertEqual(meta["faces"] > len(mesh.faces), want)
                self.assertEqual((OUT_DIR / f"{meta['id']}.raw.glb").is_file(), want)
                self.assertEqual("does not name a ship" in meta["engine"], "turret" in case)
                serve.delete_output_item({"id": meta["id"]})

    def test_a_ship_that_is_not_rebuilt_keeps_the_pose_the_engine_gave_it(self):
        import numpy as np
        import trimesh

        mesh = self.ship(nozzles=()).geometry["hull"]
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        Image.open(blank_rgba()).save(OUT_DIR / "pose-source.png")
        with mock.patch.multiple(serve, unload_models=mock.DEFAULT, stand_level=mock.DEFAULT, generate_sf3d_mesh_and_texture=lambda *a, **k: (mesh.copy(), Image.new("RGB", (8, 8)))):
            meta = serve.generate_3d_mesh({"source_url": "/outputs/pose-source.png", "engine_3d": "sf3d", "remove_bg": False, "seed": 5, "target_faces": 60000})
        self.assertIn("surface rebuild skipped: no engine pair", meta["engine"])
        np.testing.assert_allclose(trimesh.load(OUT_DIR / f"{meta['id']}.glb").bounds, mesh.bounds, atol=1e-5)
        serve.delete_output_item({"id": meta["id"]})

    def test_guns_at_the_bow_do_not_turn_the_ship_but_engines_do_and_lining_up_leaves_the_original_alone(self):
        import numpy as np
        import ship_refit
        import trimesh

        guns = self.ship(bore=0.045).geometry["hull"]
        self.assertEqual(len(ship_refit.find_engines(guns.vertices, guns.faces)), 2)
        with self.assertRaisesRegex(ValueError, "no engine pair"):
            ship_refit.read_ship(trimesh.Scene(guns))
        guns.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 1, 0]))
        self.assertGreater(serve.straightened(guns)[2, 2], 0)
        mesh = self.ship().geometry["hull"]
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi + 0.06, [0, 1, 0]))
        frame = np.eye(4)
        frame[:3, 3] = mesh.vertices[0]
        mesh.metadata["spin_part"] = np.zeros(len(mesh.faces), bool), frame
        before = mesh.vertices.copy()
        self.assertGreater(serve.line_up(mesh, nose_known=True).bounds[1, 2], 1.7)
        with mock.patch.object(serve, "face_forward", return_value=np.eye(4)):
            turned = serve.line_up(mesh, nose_known=False)
        self.assertLess(turned.bounds[0, 2], -1.7)
        self.assertLess(np.ptp(turned.vertices[:, 0]), np.ptp(before[:, 0]) - 0.05)
        np.testing.assert_allclose(turned.metadata["spin_part"][1][:3, 3], turned.vertices[0], atol=1e-6)
        np.testing.assert_array_equal(mesh.vertices, before)
        np.testing.assert_array_equal(mesh.metadata["spin_part"][1], frame)

    def test_a_shaded_hull_side_read_as_glass_does_not_stop_the_rebuild_but_a_canopy_does(self):
        import numpy as np
        import ship_refit
        import trimesh

        mesh = self.ship().geometry["hull"]
        Image.open(blank_rgba()).save(OUT_DIR / "shade-source.png")
        body = {"source_url": "/outputs/shade-source.png", "engine_3d": "trellis2", "remove_bg": False, "seed": 5, "target_faces": 60000}
        middle, up = mesh.triangles_center, mesh.face_normals[:, 1] > 0.5
        nose = np.abs(middle[:, 2] - 1.2) < 0.15
        for case, glass, want in (
            ("shade", up & (np.abs(middle[:, 0]) > 0.15), True),
            ("shade with a small patch across the nose", up & ((middle[:, 0] > 0.02) & (middle[:, 2] < 0.8) | (np.abs(middle[:, 0]) < 0.2) & nose), True),
            ("canopy", up & (np.abs(middle[:, 0]) < 0.15), False),
        ):
            glazed = mesh.copy()
            glazed.metadata["glass_part"] = glass
            self.assertGreater(mesh.area_faces[glass].sum(), ship_refit.CANOPY_SHARE * mesh.area)
            with self.subTest(case), mock.patch.object(ship_refit, "TEXTURE_SIZE", 256), mock.patch.object(serve, "unload_models"), mock.patch.object(serve, "generate_trellis2_mesh", lambda *a: (glazed, Image.new("RGB", (8, 8)))):
                meta = serve.generate_3d_mesh(body)
                self.assertEqual(meta["engine"].endswith("+ refit"), want, meta["engine"])
                self.assertEqual("glass" in trimesh.load(OUT_DIR / f"{meta['id']}.glb").geometry, not want)
                serve.delete_output_item({"id": meta["id"]})
        glazed = mesh.copy()
        glazed.metadata["glass_part"] = up & (np.abs(middle[:, 0]) > 0.15)
        with self.subTest("refused"), mock.patch.object(serve, "refit_ship", side_effect=ValueError("no")), mock.patch.object(serve, "unload_models"), mock.patch.object(serve, "generate_trellis2_mesh", lambda *a: (glazed, Image.new("RGB", (8, 8)))):
            meta = serve.generate_3d_mesh(body)
            self.assertIn("glass", trimesh.load(OUT_DIR / f"{meta['id']}.glb").geometry)
            serve.delete_output_item({"id": meta["id"]})

    def test_a_grey_canopy_in_the_drawing_keeps_a_trellis_ship_as_generated(self):
        import numpy as np
        import ship_refit
        import trimesh
        from PIL import ImageDraw

        def drawing(canopy=(60, 62, 66), hull=(225, 226, 228), spot=(130, 187), size=(40, 27)):
            img = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)
            draw.rectangle([40, 120, 360, 280], fill=hull)
            draw.ellipse([spot[0] - size[0], spot[1] - size[1], spot[0] + size[0], spot[1] + size[1]], fill=canopy)
            return img

        self.assertTrue(serve.shows_a_grey_canopy(drawing()))
        for case, img in {
            "no patch": drawing(canopy=(225, 226, 228)), "light patch": drawing(canopy=(170, 172, 176)), "dark hull": drawing(hull=(110, 112, 116)),
            "nozzle at the edge": drawing(spot=(350, 187)), "small hatch": drawing(size=(12, 9)), "long slot": drawing(size=(90, 9)),
            "nothing drawn": Image.new("RGBA", (400, 400), (0, 0, 0, 0)), "no background removed": drawing().convert("RGB"),
        }.items():
            self.assertFalse(serve.shows_a_grey_canopy(img), case)

        drawing().save(OUT_DIR / "canopy-source.png")
        mesh = self.ship().geometry["hull"]
        shade = (mesh.face_normals[:, 1] > 0.5) & (np.abs(mesh.triangles_center[:, 0]) > 0.15)
        mesh.metadata["glass_part"] = shade
        made = lambda *a, **k: (mesh.copy(), Image.new("RGB", (8, 8)))
        for engine, kept in (("trellis2", True), ("sf3d", False)):
            body = {"source_url": "/outputs/canopy-source.png", "engine_3d": engine, "remove_bg": False, "seed": 5, "target_faces": 60000, "build_hull": True}
            with self.subTest(engine), mock.patch.object(ship_refit, "TEXTURE_SIZE", 256), mock.patch.multiple(serve, unload_models=mock.DEFAULT, stand_level=mock.DEFAULT, generate_trellis2_mesh=made, generate_sf3d_mesh_and_texture=made):
                meta = serve.generate_3d_mesh(body)
            self.assertEqual("ships with a cockpit canopy keep their generated surface" in meta["engine"], kept, meta["engine"])
            self.assertEqual(meta["faces"] > len(mesh.faces), not kept)
            self.assertNotIn("glass", trimesh.load(OUT_DIR / f"{meta['id']}.glb").geometry)
            serve.delete_output_item({"id": meta["id"]})

    def test_square_engines_are_recognised_and_get_square_nozzles_while_round_ones_stay_round(self):
        import numpy as np
        import ship_builder
        import ship_refit

        for square in (False, True):
            with self.subTest(square=square):
                ship = ship_refit.read_ship(self.ship(bridge=True, detail=0.05, square=square))
                self.assertEqual([e[5] for e in ship.engines], [square, square])
                for x, y, r, *_ in ship.engines:
                    self.assertAlmostEqual(abs(x), 0.3, delta=0.02)
                    self.assertAlmostEqual(r, 0.17, delta=0.02)
                kit, shell = ship_refit.Kit(), ship_refit.Kit()
                ship_refit.build_nozzle(kit, 0.17, 0.6, ship_refit.Kit(), square=square)
                lines = ship_builder.measured_lines(ship.vertices, ship.faces, ship.engines)
                ship_builder.fit_engines(shell, lines, [(0.0, 0.0, 0.17, 0.0, 0.6, square)], np.array([0.5, 0.2, 0.2]), 0.4)
                for part in (kit, shell):
                    out = np.abs(part.mesh()[0][:, :2]) / 0.17
                    self.assertLess(out.max(), 1.35)
                    self.assertEqual(bool(np.linalg.norm(out, axis=1).max() > 1.3), square)

    def test_engine_fronts_are_closed_by_an_armoured_cap(self):
        import numpy as np
        import ship_refit

        for square in (False, True):
            with self.subTest(square=square):
                kit = ship_refit.Kit()
                ship_refit.build_nozzle(kit, 0.17, 0.6, ship_refit.Kit(), square=square)
                points, faces, _, _ = kit.mesh()
                bow = ship_refit.ship_views(points, faces)["bow"]
                inside = ship_refit.shaped_radius(bow.point[..., 0], bow.point[..., 1], square) < 0.16
                self.assertGreater((bow.hit & inside).sum(), 1000)
                self.assertGreater(bow.point[bow.hit & inside][:, 2].min(), 0.6)
                self.assertGreater(bow.normal[bow.hit & inside][:, 2].min(), -1e-6)

    def test_orientation_and_engines_hold_when_round_and_square_shapes_are_mixed(self):
        import numpy as np
        import ship_refit
        import trimesh

        def hull(rounds, squares, width=0.7):
            parts = [trimesh.creation.box(extents=[width, 0.4, 2.6])]
            parts += [trimesh.creation.cylinder(radius=r, height=0.6, sections=48).apply_translation([x, 0.0, z]) for x, r, z in rounds]
            parts += [trimesh.creation.box(extents=[2 * r, 2 * r, 0.6]).apply_translation([x, 0.0, z]) for x, r, z in squares]
            ship = trimesh.util.concatenate(parts).subdivide_to_size(0.1)
            ship.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(ship.vertices), 2)))
            return ship

        stern, bow, back = -1.4, 1.4, np.diag([-1.0, 1.0, -1.0, 1.0])
        for case, ship in (
            ("small pods", hull([(0, 0.17, stern)], [(-0.25, 0.12, bow), (0.25, 0.12, bow)])),
            ("large pods", hull([(0, 0.12, stern)], [(-0.25, 0.14, bow), (0.25, 0.14, bow)])),
            ("large pods, twin engines", hull([(-0.2, 0.11, stern), (0.2, 0.11, stern)], [(-0.2, 0.17, bow), (0.2, 0.17, bow)], 0.8)),
            ("square engines, round guns", hull([(-0.2, 0.08, bow), (0.2, 0.08, bow)], [(-0.2, 0.13, stern), (0.2, 0.13, stern)])),
        ):
            with self.subTest(case):
                self.assertGreater(ship_refit.straightened(ship)[2, 2], 0)
        with self.subTest("backwards"):
            self.assertLess(ship_refit.straightened(hull([], [(-0.2, 0.13, stern), (0.2, 0.13, stern)]).apply_transform(back))[2, 2], 0)
        podded = hull([(-0.25, 0.12, stern), (0.25, 0.12, stern)], [(-0.65, 0.17, stern), (0.65, 0.17, stern)])
        self.assertEqual([(round(abs(e[0]), 2), e[5]) for e in ship_refit.find_engines(podded.vertices, podded.faces)], [(0.25, False), (0.25, False)])
        boxy = hull([(-0.4, 0.15, stern), (0.4, 0.15, stern)], [(-0.4, 0.17, stern), (0.4, 0.17, stern)])
        rounds, squares = ship_refit.engine_rims(boxy.vertices, boxy.faces)
        self.assertEqual((len(rounds), len(squares)), (2, 2))
        self.assertEqual([e[5] for e in ship_refit.find_engines(boxy.vertices, boxy.faces)], [True, True])
        mixed = hull([(0, 0.12, stern)], [(-0.4, 0.15, stern), (0.4, 0.15, stern)])
        self.assertEqual(sorted((round(e[0], 1), e[5]) for e in ship_refit.find_engines(mixed.vertices, mixed.faces)), [(-0.4, True), (0.0, False), (0.4, True)])

    def test_a_hollow_engine_box_is_measured_by_its_outer_shell(self):
        import ship_refit
        import trimesh

        parts = [trimesh.creation.box(extents=[0.6, 0.3, 2.6])]
        for x in (-0.5, 0.5):
            parts.append(trimesh.creation.box(extents=[0.34, 0.38, 0.6]).apply_translation([x, 0.0, -1.4]))
        hull = trimesh.util.concatenate(parts).subdivide_to_size(0.1)
        opening = [(x, 0.0, 0.12, -1.67, -1.13, True) for x in (0.5, -0.5)]
        ring = [(x, 0.0, 0.13, -1.67, -1.13, False) for x in (0.5, -0.5)]
        self.assertLess(ship_refit.rim_share(hull.vertices, hull.faces, opening[0]), ship_refit.LEAST_RIM)
        with mock.patch.object(ship_refit, "engine_rims", return_value=(ring, opening)):
            engines = ship_refit.find_engines(hull.vertices, hull.faces)
        self.assertEqual([e[5] for e in engines], [True, True])
        for engine in engines:
            self.assertAlmostEqual(engine[2], 0.17, delta=0.02)
        shell = (0.5, 0.0, 0.17, -1.67, -1.13, True)
        self.assertEqual(ship_refit.outer_box(hull.vertices, hull.faces, shell)[1], shell)

    def test_a_bridge_that_rises_slowly_is_found_but_an_even_slope_is_not_a_bridge(self):
        import numpy as np
        import ship_builder
        import ship_refit

        def shaped(rise):
            ship = ship_refit.read_ship(self.ship(detail=0.05))
            top = ship.vertices[:, 1] > 0.2
            ship.vertices[top, 1] += rise(ship.vertices[top, 2])
            return ship_builder.measured_lines(ship.vertices, ship.faces, ship.engines)

        self.assertAlmostEqual(shaped(lambda z: np.interp(z, [-0.4, 0.2], [0.09, 0.0])).bridge, -0.1, delta=0.25)
        for deck in (([-1.5, 1.5], [0.45, 0.0]), ([-0.62, -0.58, 1.5], [0.003, 0.0, 0.25])):
            with self.subTest(deck=deck), self.assertRaisesRegex(ValueError, "no raised bridge"):
                shaped(lambda z: np.interp(z, *deck))

    def test_ribs_across_the_stern_are_not_taken_for_engines(self):
        import numpy as np
        import ship_refit
        import trimesh

        parts = [trimesh.creation.box(extents=[1.5, 0.4, 3.0]).apply_translation([0, -0.2, 0.3])]
        parts += [trimesh.creation.cylinder(radius=0.17, height=0.8, sections=48).apply_translation([x, 0.25, -1.4]) for x in (-0.35, 0.35)]
        parts += [trimesh.creation.box(extents=[0.004, 0.36, 0.7]).apply_translation([x, -0.2, -1.4]) for x in np.arange(-0.7, 0.7, 0.02)]
        hull = trimesh.util.concatenate(parts)
        circles, sort = [], np.argsort
        with mock.patch.object(ship_refit.np, "argsort", lambda a, **k: circles.append(len(a)) or sort(a, **k)):
            engines = ship_refit.find_engines(hull.vertices, hull.faces)
        self.assertLess(circles[0], 5000)
        self.assertEqual(len(engines), 2)
        for x, y, r, *_ in engines:
            self.assertAlmostEqual(abs(x), 0.35, delta=0.02)
            self.assertAlmostEqual(y, 0.25, delta=0.02)
            self.assertAlmostEqual(r, 0.17, delta=0.02)

    def test_a_ship_that_comes_out_turned_or_backwards_is_straightened(self):
        import numpy as np
        import trimesh
        import ship_refit

        turned = lambda angle: trimesh.transformations.translation_matrix([0.03, 0, 0]) @ trimesh.transformations.rotation_matrix(np.radians(angle), [0, 1, 0])
        for angle in (1.5, 181.5):
            with self.subTest(angle):
                hull = self.ship(height=0.4, detail=0.05).geometry["hull"]
                hull.apply_transform(turned(angle))
                turn = ship_refit.straightened(hull)
                self.assertTrue(np.allclose((turn @ turned(angle))[:3, :3], np.eye(3), atol=0.01))
                self.assertAlmostEqual(float((turn @ turned(angle))[0, 3]), 0.0, delta=0.01)

    def test_wings_outside_the_engines_stay_on_the_ship(self):
        import numpy as np
        import ship_refit

        for wing in (0.05, 0.1):
            with self.subTest(wing):
                ship = ship_refit.read_ship(self.ship(nozzles=(-0.75, 0.75), height=0.4, detail=0.05, width=0.8, wing=wing))
                self.assertEqual(len(ship.engines), 2)
                points, _ = ship_refit.wrapped_hull(ship.raw, ship.engines)
                self.assertGreater(float(np.ptp(points[:, 0])), 2.3)

    def test_a_ship_built_from_measurements_has_closed_bodies_of_the_measured_size(self):
        import trimesh
        import ship_builder

        built, joined = [], ship_builder.joined
        with mock.patch.object(ship_builder, "joined", lambda bodies: built.extend(bodies) or joined(bodies)), mock.patch("ship_refit.TEXTURE_SIZE", 512):
            ship = ship_builder.build_ship(self.ship(bridge=True, detail=0.05), 3)
        for body in built:
            mesh = trimesh.Trimesh(body.points, body.faces, process=False)
            self.assertTrue(mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0)
        lo, hi = ship.geometry["hull"].bounds
        self.assertAlmostEqual(float(hi[0]), 0.55, delta=0.04)
        self.assertAlmostEqual(float(hi[2]), 1.5, delta=0.04)
        self.assertAlmostEqual(float(hi[1]), 0.5, delta=0.06)
        self.assertEqual(sum(str(n).startswith("engine_") for n in ship.graph.nodes), 2)

    def test_a_built_hull_has_a_dark_deck_light_bridge_and_painted_keel(self):
        import numpy as np
        import ship_builder
        import ship_refit

        fitted = mock.Mock(side_effect=ship_builder.fit_out)
        with mock.patch.object(ship_builder, "fit_out", fitted), mock.patch("ship_refit.TEXTURE_SIZE", 1024):
            hull = ship_builder.build_ship(self.ship(bridge=True, detail=0.05), 3).geometry["hull"]
        livery = fitted.call_args.args[4]
        lines = livery.lines
        centres, normals, areas = hull.triangles_center, hull.face_normals, hull.area_faces
        uv = hull.visual.uv[hull.faces].mean(axis=1)
        rgb = ship_refit.texture_at(np.asarray(hull.visual.material.baseColorTexture.convert("RGB")) / 255.0, uv)
        x, y, z = np.abs(centres[:, 0]), centres[:, 1], centres[:, 2]
        ahead = (z > lines.bridge + 0.15) & (z < lines.bow - 0.2)
        ridge = lines.deck_edges(z, lines.lip(z))[1]
        typical = lambda at: np.median(rgb[at & (areas > 1e-6)], axis=0)
        deck = typical(ahead & (normals[:, 1] > 0.9) & (x < ridge - 0.02) & (y > lines.lip_top(z) - 0.02))
        slope = typical(ahead & (normals[:, 1] > 0.3) & (x > ridge + 0.04) & (y > lines.lip_top(z) - 0.02))
        tower = (z < lines.bridge - 0.1) & (np.abs(normals[:, 1]) < 0.7) & (y > lines.shoulder_top(z) + 0.03)
        keel = typical(ahead & (normals[:, 1] < -0.9) & (y < lines.chine_low(z)))
        self.assertLess(ship_refit.luma(deck), 0.75 * ship_refit.luma(slope))
        self.assertGreater(tower.sum(), 100)
        self.assertTrue((livery.zones(centres[tower], normals[tower]) == ship_builder.TOWER).all())
        roof = (z < lines.bridge - 0.1) & (normals[:, 1] > 0.95) & (y > lines.shoulder_top(z) + 0.03)
        side = ahead & (np.abs(normals[:, 1]) < 0.2) & (y < lines.sill_low(z) + 0.05) & (y > lines.chine_low(z) + 0.03)
        for part, shade in ((roof, ship_builder.DECK), (side, ship_builder.LOWER_HULL)):
            self.assertGreater(part.sum(), 20)
            self.assertTrue((livery.zones(centres[part], normals[part]) == shade).all())
        self.assertGreater(keel[0], 2 * keel[2])
        self.assertLess(slope.max() - slope.min(), 0.05)

    def test_a_built_hull_gets_rails_ladders_and_doors_that_stand_on_it(self):
        import numpy as np
        import trimesh
        import ship_builder
        from scipy.spatial import cKDTree

        spies = {name: mock.Mock(side_effect=getattr(ship_builder, name)) for name in ("railing", "ladder", "door")} | {"fit_out": mock.Mock()}
        with mock.patch.multiple(ship_builder, **spies):
            ship_builder.build_ship(self.ship(bridge=True, detail=0.05), 3)
        points, faces, _, engines, livery = spies["fit_out"].call_args.args[:5]
        surface = cKDTree(trimesh.sample.sample_surface(trimesh.Trimesh(points, faces, process=False), 600000, seed=1)[0])
        away = lambda spots: surface.query(np.array(spots, float))[0].max()
        ladders = [call.args[1:] for call in spies["ladder"].call_args_list]
        doors = [call.args[2:] for call in spies["door"].call_args_list]
        self.assertEqual(spies["railing"].call_count, 4)
        for call in spies["railing"].call_args_list:
            _, feet, closed = call.args
            self.assertGreater(closed.sum(), 20)
            self.assertLess(away(feet[closed]), 0.012)
            for x, y, r, _, front, _ in engines:
                self.assertFalse((closed & (np.hypot(feet[:, 0] - x, feet[:, 1] - y) < r) & (feet[:, 2] < front)).any())
            for low, high, z in ladders:
                self.assertFalse((closed & (np.linalg.norm(feet - [*high, z], axis=1) < 0.012)).any())
        self.assertLess(away([[*end, z] for low, high, z in ladders for end in (low, high)]), 0.015)
        for foot, depth, z in doors:
            low, high = ship_builder.tower_wall(livery.lines, z)
            wall_at = lambda y: np.interp(y, [low[1], high[1]], [low[0], high[0]])
            kit, lamps = ship_builder.Kit(), ship_builder.Kit()
            ship_builder.door(kit, lamps, foot, depth, z)
            points, faces, finishes, which = kit.mesh()
            leaf = points[faces[which == finishes.index(ship_builder.FRAME)]].reshape(-1, 3)
            shown = np.concatenate([leaf[np.abs(leaf[:, 0]) > np.median(np.abs(leaf[:, 0]))], lamps.mesh()[0]])
            self.assertTrue((shown[:, 0] * np.sign(foot[0]) > np.maximum(wall_at(shown[:, 1]), abs(foot[0]))).all())
            self.assertLess(abs(foot[0]) - depth, wall_at(foot[1] + np.array([0, ship_builder.DOOR_HEIGHT])).min())
        wall = [part for part in ladders if part[1][1] > livery.lines.lip_top(part[2]) + 0.05]
        self.assertLess(away([[*((low + high) / 2), z] for low, high, z in wall]), 0.012)
        for parts in (ladders, wall, doors):
            sides = [part[0][0] for part in parts]
            self.assertGreater(len(sides), 1)
            self.assertAlmostEqual(sum(sides), 0.0)

    def test_a_built_hull_has_a_rounded_raked_bow_and_stern_blocks_beside_the_engine(self):
        import numpy as np
        import trimesh
        import ship_builder
        from scipy.spatial import cKDTree

        spies = {name: mock.Mock(side_effect=getattr(ship_builder, name)) for name in ("fit_mouth", "fit_forecastle", "fit_stern")} | {"fit_out": mock.Mock()}
        with mock.patch.multiple(ship_builder, **spies):
            ship_builder.build_ship(self.ship(bridge=True, detail=0.05), 3)
        points, faces, _, engines, livery = spies["fit_out"].call_args.args[:5]
        lines, x, y, z = livery.lines, np.abs(points[:, 0]), points[:, 1], points[:, 2]
        for name in ("fit_mouth", "fit_forecastle", "fit_stern"):
            self.assertEqual(spies[name].call_count, 1, name)
        skin = trimesh.sample.sample_surface(trimesh.Trimesh(points, faces, process=False), 600000, seed=1)[0]
        surface = cKDTree(skin)
        away = lambda spots: surface.query(spots)[0].max()
        self.assertAlmostEqual(z.max(), lines.bow, places=5)
        widths = [x[z > lines.bow - back].max() for back in (0.01, 0.05, 0.12)]
        self.assertTrue(widths[0] < widths[1] - 0.01 < widths[2] - 0.02, widths)
        self.assertLess(widths[0], 0.8 * x[np.abs(z - lines.bow + 0.35) < 0.03].max())
        high, low = float(lines.lip_top(lines.bow)), float(lines.sill_low(lines.bow))
        for beyond in (y > high - 0.005, y < low + 0.005):
            self.assertTrue(beyond.any())
            self.assertLess(z[beyond].max(), lines.bow - 0.03)

        kit, lamps, taken = ship_builder.Kit(), ship_builder.Kit(), ship_builder.Taken()
        ship_builder.fit_mouth(kit, lamps, lines, taken)
        for part in (kit, lamps):
            grille = part.mesh()[0]
            self.assertTrue((np.abs(grille[:, 0]) < np.minimum(lines.lip(grille[:, 2]), lines.sill(grille[:, 2]))).all())
            self.assertLess(grille[:, 2].max(), lines.bow)
            self.assertGreater(grille[:, 1].min(), low + 0.1 * (high - low))
            self.assertLess(grille[:, 1].max(), high - 0.1 * (high - low))
        kit, lamps, taken = ship_builder.Kit(), ship_builder.Kit(), ship_builder.Taken()
        ship_builder.fit_forecastle(kit, lamps, lines, taken)
        self.assertLess(away(np.array([spot for spot, _ in taken.spots])), 0.012)
        parts, triangles, finishes, which = kit.mesh()
        mast = parts[triangles[which == finishes.index(ship_builder.GUNMETAL)]].reshape(-1, 3)
        root = mast[mast[:, 1].argmin()]
        deck = skin[np.linalg.norm(skin[:, [0, 2]] - root[[0, 2]], axis=1) < 0.01][:, 1].max()
        self.assertLess(root[1], deck - 0.015)
        self.assertGreater(mast[:, 1].max(), deck + 0.05)

        quarters = spies["fit_stern"].call_args.args[-1]
        self.assertEqual(len(quarters), 2)
        self.assertAlmostEqual(sum(body.points[:, 0].mean() for body in quarters), 0.0, places=6)
        for body in quarters:
            self.assertLess(body.points[:, 2].min(), lines.stern - 0.1)
            self.assertGreater(body.points[:, 2].max(), lines.stern + 0.02)
            self.assertLess(body.points[:, 1].max(), lines.lip_top(lines.stern))
            self.assertGreater(body.points[:, 1].min(), lines.chine_low(lines.stern))
        r = 0.4 * float(lines.lip(lines.stern))
        beside = ship_builder.stern_quarters(lines, [(0.0, 0.0, r, -1.8, -1.2)])
        self.assertEqual(len(beside), 2)
        for body in beside:
            self.assertGreater(np.abs(body.points[:, 0]).min(), 1.2 * r)
            self.assertLess(np.abs(body.points[:, 0]).max(), float(lines.lip(lines.stern)))
        self.assertEqual(ship_builder.stern_quarters(lines, [(0.0, 0.0, 2 * r, -1.8, -1.2)]), [])
        for body in quarters:
            kit, lamps = ship_builder.Kit(), ship_builder.Kit()
            ship_builder.fit_stern(kit, lamps, [body])
            face = body.points[body.points[:, 2] < body.points[:, 2].min() + 1e-6]
            vent = kit.mesh()[0]
            self.assertTrue((vent[:, :2].min(axis=0) > face[:, :2].min(axis=0)).all() and (vent[:, :2].max(axis=0) < face[:, :2].max(axis=0)).all())
            self.assertLess(vent[:, 2].min(), face[:, 2].min() - 0.005)
            self.assertLess(away(lamps.mesh()[0]), 0.015)

    def test_a_hull_is_built_in_code_only_when_it_stays_close_to_the_generated_ship(self):
        import trimesh

        with self.subTest("close"), mock.patch("ship_refit.TEXTURE_SIZE", 512):
            _, note = serve.refit_large_ship(self.ship(bridge=True, detail=0.05), 3, OUT_DIR / "built.raw.glb", True)
            self.assertEqual(note, " + hull built in code")
            self.assertTrue((OUT_DIR / "built.raw.glb").is_file())
        with self.subTest("small canopy"), mock.patch.object(serve, "build_ship", side_effect=lambda parts, seed: parts):
            glazed = self.ship()
            glazed.add_geometry(trimesh.creation.box(extents=[0.06, 0.02, 0.06]), geom_name="glass", node_name="glass")
            self.assertEqual(serve.refit_large_ship(glazed, 3, OUT_DIR / "kept.raw.glb", True)[1], " + hull built in code (small canopy left out)")
        with mock.patch.object(serve, "refit_ship", side_effect=lambda parts, seed: parts):
            for case, ship, why in (
                ("no bridge", self.ship(detail=0.05), "bridge"),
                ("low engines", self.ship(bridge=True, detail=0.05, low=True), "too low"),
                ("tall fin", self.ship(bridge=True, detail=0.05, fin=0.9), "would be lost"),
                ("wide wings", self.ship(nozzles=(-0.2, 0.2), height=0.4, detail=0.05, width=0.5, wing=0.2, bridge=True), "would be lost"),
            ):
                with self.subTest(case):
                    _, note = serve.refit_large_ship(ship, 3, OUT_DIR / "kept.raw.glb", True)
                    self.assertTrue(note.startswith(" + refit (hull not built in code"), note)
                    self.assertIn(why, note)
            with self.subTest("different shape"), mock.patch("ship_builder.MOST_UNLIKE", 0.1):
                _, note = serve.refit_large_ship(self.ship(bridge=True, detail=0.05), 3, OUT_DIR / "kept.raw.glb", True)
                self.assertIn("far from the generated ship", note)

    def test_the_studio_page_loads_nothing_from_the_internet(self):
        import re

        page = (serve.HERE / "index.html").read_text()
        links = [u for u in re.findall(r"https?://[^\"' )]+", page) if not u.startswith(("http://www.w3.org/", "http://localhost"))]
        self.assertEqual(links, [])
        wanted = re.findall(r"from '(three/addons/[^']+)'", page)
        self.assertTrue(wanted)
        for name in ["three/three.module.min.js", *wanted]:
            self.assertIn(f"/{name}", serve.THREE_FILES)
            for near in re.findall(r"from '(\.[^']+)'", serve.THREE_FILES[f"/{name}"].read_text()):
                self.assertTrue((serve.THREE_FILES[f"/{name}"].parent / near).is_file(), near)

    def test_new_engines_leave_no_holes_in_a_flat_hull_around_them(self):
        scene = self.ship(height=0.4, detail=0.05)
        self.assertLess(inside_showing(scene, len(scene.geometry["hull"].faces)), 0.001)
        refitted, note = self.refit(scene, "flat.raw.glb")
        self.assertEqual(note, " + refit")
        self.assertEqual(next(iter(refitted.geometry)), "hull")
        self.assertLess(inside_showing(refitted, len(refitted.geometry["hull"].faces)), 0.002)

    def test_the_hull_is_cut_in_a_clean_circle_around_each_new_engine(self):
        import numpy as np

        refitted, note = self.refit(self.ship(height=0.4, detail=0.05), "cut.raw.glb")
        self.assertEqual(note, " + refit")
        hull = refitted.geometry["hull"]
        for engine in ("engine_0", "engine_1"):
            matrix = refitted.graph[engine][0]
            near = hull.vertices[hull.vertices[:, 2] < -1.3]
            reach = np.linalg.norm(near[:, :2] - matrix[:2, 3], axis=1) / matrix[0, 0]
            self.assertGreater(reach.min(), 1.17)
            self.assertGreater(np.sum(reach < 1.21), 12)

    def test_an_engine_reaches_to_where_the_generated_barrel_ends(self):
        import trimesh
        import ship_refit

        for r, square in ((0.2, False), (0.03, False), (0.2, True)):
            with self.subTest(r=r, square=square):
                barrel = (trimesh.creation.box(extents=[2 * r, 2 * r, 1.0]) if square else trimesh.creation.cylinder(radius=r, height=1.0, sections=48)).subdivide_to_size(0.2)
                hull = trimesh.creation.box(extents=[1.5, 1.5, 3.0], transform=trimesh.transformations.translation_matrix([0, 1.2, 0]))
                triangles = trimesh.util.concatenate([barrel, hull]).triangles
                self.assertAlmostEqual(ship_refit.barrel_end(triangles, 0.0, 0.0, r, 0.5 - 0.6 * r, square), 0.5, delta=0.25 * r)
                self.assertEqual(ship_refit.barrel_end(triangles, 0.0, 0.0, r, 0.0, square), 0.0)

    def test_one_large_triangle_over_a_small_engine_is_cut_too(self):
        import numpy as np
        import trimesh
        import ship_refit

        scene = self.ship(height=0.4, detail=0.05)
        hull = scene.geometry["hull"]
        lid = trimesh.Trimesh([[-0.9, -0.5, -1.7], [0.1, -0.5, -1.7], [-0.3, 0.9, -1.7]], [[0, 2, 1]], process=False)
        lid.visual = trimesh.visual.TextureVisuals(uv=np.zeros((3, 2)), material=hull.visual.material)
        with mock.patch.object(ship_refit, "big_pieces", lambda faces: np.ones(len(faces), bool)):
            scene.geometry["hull"] = trimesh.util.concatenate([hull, lid])
            refitted, note = self.refit(scene, "lid.raw.glb")
        self.assertEqual(note, " + refit")
        centres = next(iter(refitted.geometry.values())).triangles_center
        matrix = refitted.graph["engine_1"][0]
        behind = centres[centres[:, 2] < -1.3]
        self.assertGreater(np.linalg.norm(behind[:, :2] - matrix[:2, 3], axis=1).min() / matrix[0, 0], 1.1)

    def test_a_torn_hull_comes_out_whole_and_keeps_its_paint_in_place(self):
        import numpy as np

        scene = self.ship(height=0.4, detail=0.05)
        hull = scene.geometry["hull"]
        paint = np.full((64, 64, 3), 90, np.uint8)
        hull.visual.material.baseColorTexture = Image.fromarray(paint)
        random = np.random.default_rng(0)
        stripe = abs(hull.triangles_center[:, 2] - 0.5) < 0.1
        paint[:8, :8] = (240, 120, 10)
        hull.visual.material.baseColorTexture = Image.fromarray(paint)
        uv = np.full((len(hull.faces), 3, 2), 0.5)
        uv[stripe] = (0.05, 0.95)
        hull.visual.uv = uv.reshape(-1, 2)
        hull.update_faces(random.random(len(hull.faces)) > 0.08)
        refitted, note = self.refit(scene, "torn.raw.glb")
        self.assertEqual(note, " + refit")
        skin = refitted.geometry["hull"]
        self.assertLess(inside_showing(refitted, len(skin.faces)), 0.002)
        texture = np.asarray(skin.visual.material.baseColorTexture.convert("RGB"), float)
        centres, places = skin.triangles_center, np.asarray(skin.visual.uv)[skin.faces].mean(axis=1)
        seen = texture[((1 - places[:, 1]) * (len(texture) - 1)).astype(int), (places[:, 0] * (len(texture) - 1)).astype(int)]
        orange = seen[:, 0] > seen[:, 2] + 50
        away = abs(centres[:, 2] - 0.5)
        self.assertGreater(orange[away < 0.07].mean(), 0.8)
        self.assertLess(orange[away > 0.13].mean(), 0.02)

    def test_a_dark_ship_stays_dark_and_its_stripes_replace_the_default_navy_bands(self):
        import numpy as np

        paint = Image.new("RGB", (64, 64), (60, 60, 60))
        paint.paste((230, 120, 20), (0, 0, 64, 4))
        scene = self.ship()
        scene.geometry["hull"].visual.material.baseColorTexture = paint
        refitted, _ = self.refit(scene, "dark.raw.glb")
        rgb = np.asarray(refitted.geometry["hull"].visual.material.baseColorTexture.convert("RGB"), float).reshape(-1, 3)
        self.assertLess(np.median(rgb.mean(axis=1)), 75)
        self.assertGreater(np.mean(rgb[:, 0] > rgb[:, 2] + 60), 0.02)
        self.assertLess(np.mean(rgb[:, 2] > rgb[:, 0] * 1.5), 0.01)

    def test_stripes_along_the_deck_edge_are_kept_apart_from_cross_bands_and_stay_uncovered(self):
        import numpy as np
        import ship_builder
        import ship_refit

        class Plated(Exception):
            pass

        scene = self.ship(bridge=True, detail=0.05)
        hull = scene.geometry["hull"]
        paint = Image.new("RGB", (64, 64), (120, 124, 130))
        paint.paste((230, 30, 20), (0, 0, 8, 8))
        hull.visual.material.baseColorTexture = paint
        x, y, z = hull.triangles_center.T
        deck = (y > 0.24) & (y < 0.26)
        along, across = (abs(x) > 0.49) & (abs(x) < 0.53) & (z > -0.5) & (z < 0.9), (abs(z - 0.4) < 0.05) | (abs(z - 1.25) < 0.16)
        uv = np.full((len(hull.faces), 3, 2), 0.5)
        uv[deck & (along | across)] = (0.05, 0.95)
        hull.visual.uv = uv.reshape(-1, 2)
        made, plates = [], []
        start = ship_builder.Livery.__init__
        with (
            mock.patch.object(ship_builder.Livery, "__init__", lambda livery, *given: (start(livery, *given), made.append(livery))[0]),
            mock.patch.object(ship_refit, "shell", lambda kit, points, *_: plates.append(points.reshape(-1, 3))),
            mock.patch.object(ship_refit, "add_windows", side_effect=Plated), self.assertRaises(Plated),
        ):
            ship_builder.build_ship(scene, 3)
        livery = made[0]
        self.assertEqual(len(livery.edges), 1)
        np.testing.assert_allclose(livery.edges[0], [-0.5, 0.9], atol=0.12)
        thin = [band for band in livery.bands[1] if band < 0.8]
        self.assertEqual(len(thin), 1)
        self.assertAlmostEqual(thin[0], 0.4, delta=0.06)
        lines, at = livery.lines, np.array([-0.3, 0.7, 1.05])
        rim = np.stack([lines.lip(at) - ship_builder.EDGE_INSET - livery.edge_width / 2, lines.lip_top(at) + 0.005, at], axis=1)
        self.assertEqual(livery.striped(rim * [-1, 1, 1]).tolist(), [True, True, False])
        self.assertFalse(livery.striped(rim - [0.1, 0, 0]).any())
        self.assertGreater(len(plates), 5)
        self.assertEqual(max(livery.striped(points).mean() for points in plates), 0)

    def test_the_paint_is_the_colour_that_runs_along_both_edges_not_a_wider_shade(self):
        import numpy as np
        import ship_builder
        import ship_refit

        ship = ship_refit.read_ship(self.ship(bridge=True, detail=0.05))
        lines = ship_builder.measured_lines(ship.vertices, ship.faces, ship.engines)
        x, y, z = ship.raw.points.T
        green, blue, red, crimson, dark_green = (40, 130, 100), (55, 85, 120), (200, 60, 40), (200, 20, 60), (18, 62, 48)
        deck, side = (y > 0.24) & (y < 0.26), (abs(x) > 0.54) & (y > 0.1)
        rim, along = side | (deck & (abs(x) > 0.5)), (z > -0.8) & (z < 1.0)
        shade, bands = deck & (z > 1.0) & (z < 1.4), deck & ((abs(z - 0.4) < 0.05) | (abs(z - 1.2) < 0.05))
        inboard = deck & (abs(x) > 0.3) & (abs(x) < 0.43) & along

        def livery(*coats):
            ship.raw.albedo = np.full((len(x), 3), (120, 124, 130), np.float32) / 255
            for where, colour in coats:
                ship.raw.albedo[where] = np.array(colour) / 255
            return ship_builder.Livery(ship.raw, lines, 0.4)

        for case, coats, paint, edges, crossed in (
            ("green rim, blue shade", [(shade, blue), (rim & along, green)], green, True, 0),
            ("green on one side", [(shade, blue), (rim & along & (x > 0), green)], blue, False, None),
            ("dark deck beside the rim", [(shade, blue), (inboard, dark_green), (rim & along, green)], green, True, None),
            ("dark deck up to the rim", [(shade, blue), (deck & (abs(x) < 0.45) & along, dark_green), (deck & (abs(x) > 0.5) & along, green)], green, True, None),
            ("one side starts later", [(deck & (abs(x) > 0.5) & along & ((x > 0) | (z > -0.1)), green)], green, True, 0),
            ("purer stretch of the same stripe", [(bands, red), (deck & (abs(x) > 0.5) & along, red), (deck & (abs(x) > 0.5) & (z > 0.0) & (z < 0.9), crimson)], red, True, 2),
            ("red bands, shaded sides", [(side & along, blue), (bands, red)], red, False, 2),
            ("red edges, shaded sides", [(side & along, blue), (deck & (abs(x) > 0.48) & along, red)], red, True, 0),
        ):
            with self.subTest(case):
                read = livery(*coats)
                np.testing.assert_allclose(read.paint * 255, paint, atol=2)
                if edges:
                    self.assertEqual(len(read.edges), 1)
                    np.testing.assert_allclose(read.edges[0], [-0.8, 1.0], atol=0.15)
                if crossed is not None:
                    self.assertEqual(len(read.bands[0]), crossed)

    def test_a_plate_seen_from_the_side_does_not_cover_a_striped_slope_of_the_deck(self):
        import numpy as np
        import trimesh
        import ship_refit

        slope = np.array([[-0.8, 0, -1.5], [0.8, 0, -1.5], [0, 0.6, -1.5], [-0.8, 0, 1.5], [0.8, 0, 1.5], [0, 0.6, 1.5]])
        hull = trimesh.convex.convex_hull(slope).subdivide_to_size(0.1)
        views, plan = ship_refit.ship_views(hull.vertices, hull.faces), ship_refit.PanelPlan(hull.vertices, 0.2, 3)
        colours = np.full((plan.SIDES * plan.STRIDE, 3), 0.5)
        zones = lambda points, normals: np.ones((len(points), 3))
        for striped in (False, True):
            plain = np.ones(len(colours), bool)
            plain[: plan.STRIDE] = not striped
            with mock.patch.object(ship_refit, "shell") as shell:
                ship_refit.add_plates(None, views, plan, colours, zones, plain, np.random.default_rng(0), lambda *_: False, 1.0, 0.008)
            on_slope = [call for call in shell.call_args_list if call.args[2][1] > 0.3]
            self.assertEqual(bool(on_slope), not striped)

    def test_one_thin_stripe_keeps_navy_bands_off_a_built_hull(self):
        import numpy as np
        import ship_builder
        import ship_refit

        class Painted(Exception):
            pass

        for stripe in (0.002, 0.0):
            stripes = lambda livery, points, coat=None: np.arange(len(points)) < stripe * len(points)
            colours = mock.Mock(side_effect=Painted)
            with mock.patch.object(ship_builder.Livery, "striped", stripes), mock.patch.object(ship_refit, "panel_colours", colours), self.assertRaises(Painted):
                ship_builder.build_ship(self.ship(bridge=True, detail=0.05), 3)
            self.assertEqual(bool(colours.call_args.args[3]), stripe == 0)

    def test_canopies_single_engines_and_upright_figures_keep_the_generated_mesh(self):
        import trimesh

        canopy = self.ship()
        canopy.add_geometry(trimesh.creation.icosphere(radius=0.2), geom_name="glass", node_name="glass")
        upright = self.ship()
        upright.geometry["hull"].apply_transform(trimesh.transformations.rotation_matrix(1.5707963, [1, 0, 0]))
        for name, scene in {"canopy": canopy, "single": self.ship(nozzles=(0.0,)), "upright": upright}.items():
            with self.subTest(name):
                same, note = self.refit(scene, f"{name}.raw.glb")
                self.assertIn("skipped", note)
                self.assertIs(same, scene)
                self.assertFalse((OUT_DIR / f"{name}.raw.glb").exists())

    def test_deleting_an_item_removes_its_raw_copy(self):
        for name in ("gone.json", "gone.glb", "gone.raw.glb"):
            (OUT_DIR / name).write_text("{}")
        self.assertIn("gone.raw.glb", serve.delete_output_item({"id": "gone"})["deleted"])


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
