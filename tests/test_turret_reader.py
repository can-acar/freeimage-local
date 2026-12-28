import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))

import serve
import turret_reader


def drawing(body, base, glow=None, ground=(253, 253, 250)) -> Image.Image:
    image = Image.new("RGB", (800, 800), ground)
    pen = ImageDraw.Draw(image)
    shade = lambda tone, k: tuple(int(k * c) for c in tone)
    pen.polygon([(130, 640), (290, 700), (540, 700), (690, 640), (690, 500), (130, 500)], fill=shade(base, 0.6))
    pen.polygon([(130, 500), (290, 620), (540, 620), (690, 500), (540, 400), (290, 400)], fill=base)
    pen.rectangle((300, 200, 540, 420), fill=body)
    pen.rectangle((300, 330, 540, 420), fill=shade(body, 0.6))
    pen.rectangle((120, 120, 330, 200), fill=body)
    if glow:
        for x in range(140, 300, 32):
            pen.rectangle((x, 130, x + 16, 190), fill=glow)
    return image


def rgb(text: str) -> np.ndarray:
    return np.array(list(bytes.fromhex(text[1:])))


def colours(image: Image.Image) -> dict[str, str]:
    rgb_layer, solid = turret_reader.cut_out(image)
    return turret_reader.read_colours(rgb_layer, solid) if turret_reader.readable(solid) else {}


class TurretReaderTest(unittest.TestCase):
    def test_colours_of_body_base_and_glow_are_told_apart(self):
        for body, base, glow, ground in (
            ((84, 93, 129), (84, 93, 129), (182, 85, 246), (253, 253, 250)),
            ((236, 236, 232), (40, 70, 45), (60, 220, 255), (255, 255, 255)),
            ((170, 40, 32), (70, 74, 82), (60, 230, 120), (150, 155, 160)),
            ((60, 62, 68), (120, 118, 110), (255, 120, 30), (0, 0, 0)),
            ((84, 93, 129), (200, 40, 32), (182, 85, 246), (253, 253, 250)),
            ((186, 186, 183), (188, 187, 184), (200, 100, 60), (253, 253, 250)),
            ((240, 240, 238), (240, 240, 238), (60, 220, 255), (253, 253, 250)),
        ):
            found = colours(drawing(body, base, glow, ground))
            for name, true in (("body", body), ("base", base), ("paint", glow)):
                self.assertLess(np.abs(rgb(found[name]) - true).max(), 12, (name, body))

    def test_a_soft_shadow_on_the_ground_is_not_taken_for_the_base(self):
        for dark in (0.1, 0.16, 0.3):
            object_only = drawing((84, 93, 129), (60, 90, 70), (182, 85, 246), (255, 0, 255))
            solid = (np.asarray(object_only) != (255, 0, 255)).any(-1)
            shadow = Image.new("L", (800, 800), 0)
            ImageDraw.Draw(shadow).ellipse((60, 480, 780, 770), fill=255)
            depth = np.asarray(shadow.filter(ImageFilter.GaussianBlur(24)), float)[..., None] / 255
            ground = np.array([253, 253, 250]) * (1 - dark * depth)
            image = Image.fromarray(np.where(solid[..., None], np.asarray(object_only), ground).astype(np.uint8))
            self.assertLess(np.abs(rgb(colours(image)["base"]) - (60, 90, 70)).max(), 12, dark)

    def test_a_painted_hull_without_lamps_is_not_taken_for_glow(self):
        self.assertNotIn("paint", colours(drawing((200, 40, 32), (200, 40, 32))))

    def test_a_transparent_background_is_used_and_a_full_frame_scene_is_not_read(self):
        cut = drawing((84, 93, 129), (40, 70, 45), (182, 85, 246), (255, 0, 0)).convert("RGBA")
        pixels = np.array(cut)
        pixels[(pixels[..., :3] == (255, 0, 0)).all(-1), 3] = 0
        self.assertLess(np.abs(rgb(colours(Image.fromarray(pixels))["body"]) - (84, 93, 129)).max(), 12)
        noise = np.random.default_rng(0).integers(0, 255, (300, 300, 3), np.uint8)
        self.assertEqual(colours(Image.fromarray(noise)), {})
        self.assertEqual(colours(drawing((84, 93, 129), (40, 70, 45)).resize((8, 8))), {})

    def test_counts_and_shapes_are_read_only_next_to_what_they_describe(self):
        for prompt, found in (
            ("twin plasma cannon turret mounted on an octagonal armored bunker base", {"barrels": 2, "sides": 8}),
            ("Dual-barrel railgun turret on circular concrete pad", {"barrels": 2, "sides": 12}),
            ("one turret with 4 heavy guns", {"barrels": 4}),
            ("İkiz namlulu taret, ALTIGEN taban", {"barrels": 2, "sides": 6}),
            ("plasma turret with four landing legs, isometric 3/4 view, cannon up", {}),
            ("one heavy defense cannon with 3 barrels", {"barrels": 3}),
            ("a single defense cannon turret with twin barrels", {"barrels": 2}),
            ("three legged cannon turret", {}),
            ("dual-tone painted gun turret", {}),
            ("mark 2 cannon turret", {}),
            ("3-D cannon turret, three-tier base with cannon, round turret on a base", {}),
        ):
            self.assertEqual(turret_reader.read_words(prompt), found, prompt)

    def test_odd_prompts_are_read_at_once(self):
        begun = time.perf_counter()
        for filler in ("-" * 2000, "- " * 1000, "two " * 500, "square-" * 280):
            turret_reader.read_words("two " + filler + " glowing")
            turret_reader.turret_at("plasma " + filler + " glowing")
        self.assertLess(time.perf_counter() - begun, 1)

    def test_the_first_thing_named_decides_whether_it_is_a_turret(self):
        for prompt in ("turret that shoots down starships", "gun tower", "flak cannon", "ikiz plazma topu", "savunma kulesi"):
            self.assertIsNotNone(turret_reader.turret_at(prompt), prompt)
        self.assertIsNone(turret_reader.turret_at("a red sports car"))

    def test_a_drawing_becomes_a_recipe_the_builder_accepts(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(serve, "OUT", Path(folder)):
            drawing((84, 93, 129), (40, 70, 45), (182, 85, 246)).save(Path(folder) / "drawn.png")
            body = {"source_url": "/outputs/drawn.png", "prompt": "triple cannon turret on a pentagonal base"}
            recipe = serve.read_code_recipe(body)
            self.assertEqual((recipe["options"]["barrels"], recipe["options"]["sides"]), (3, 5))
            self.assertIn("coils", recipe["guessed"])
            self.assertFalse({"barrels", "sides", "paint", "body", "base"} & set(recipe["guessed"]))
            meta = serve.build_code_model({"model": recipe["model"], "seed": "1", **recipe["options"]})
            self.assertEqual(meta["code"], {"model": "turret", **recipe["options"]})
            serve.read_code_recipe({**body, "prompt": "turret that shoots down starships"})
            for prompt in ("a red sports car", "battlecruiser with twin cannon turrets"):
                with self.assertRaises(ValueError):
                    serve.read_code_recipe({**body, "prompt": prompt})
            with self.assertRaises(ValueError):
                serve.read_code_recipe({**body, "source_url": "/outputs/../secret.png"})

    def test_a_measured_gap_or_height_the_builder_has_to_move_is_named(self):
        image = drawing((84, 93, 129), (40, 70, 45), (182, 85, 246))
        for sizes, moved in (({"thickness": 2.4, "spacing": 1.0, "height": 0.9}, {"spacing", "height"}), ({"thickness": 1.0, "spacing": 2.0, "height": 1.4}, set())):
            with mock.patch.object(turret_reader, "fit_turret"), mock.patch.object(turret_reader, "sure_sizes"), mock.patch.object(turret_reader, "recipe_sizes", return_value=(sizes, [])):
                self.assertEqual(set(turret_reader.read_turret(image, "quad cannon turret")[2]), moved)

    def test_every_recipe_setting_has_a_field_that_can_show_it(self):
        page = (Path(serve.__file__).parent / "index.html").read_text()
        for name in turret_reader.usual_recipe():
            self.assertIn(f'for="code-{name}"', page)
            self.assertIn(f'id="code-{name}"', page)
        sides = page.split('id="code-sides"')[1].split("</select>")[0]
        for name, rule in turret_reader.RECIPE.items():
            if f'type="range" id="code-{name}"' in page:
                field = page.split(f'id="code-{name}" name="{name}"')[1].split(">")[0]
                self.assertEqual([float(re.search(rf'{end}="([\d.]+)"', field)[1]) for end in ("min", "max")], [float(v) for v in rule[1:]], name)
        for value in turret_reader.SHAPES:
            self.assertIn(f'value="{value}"', sides)


if __name__ == "__main__":
    unittest.main()
