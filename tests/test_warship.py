import itertools
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import trimesh
from PIL import Image, ImageDraw

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "ui"), str(Path(__file__).resolve().parent)]

import serve
import warship_measure
import warship_reader
from ship_builder import framed
from ship_kit import Kit, build_nozzle, frame_at
from test_turret_measure import drawn
from turret_builder import build_defence_turret
from turret_reader import cut_out
from warship_builder import RECIPE, drawn_engines, drawn_lines

SHAPE = {"beam": 0.6, "nose": 0.18, "taper": 0.2, "depth": 0.8, "bridge": 0.35, "tower": 1.2}
DRIVE = {"thrust": 0.11, "nacelle": 0.6, "spread": 0.75}


def plain_ship(engines: int = 2, square: bool = False, **sizes) -> trimesh.Scene:
    shape, drive = ({name: sizes.get(name, value) for name, value in part.items()} for part in (SHAPE, DRIVE))
    frame = framed(drawn_lines(**shape), drawn_engines(engines, square, shape["beam"], **drive))
    kit = Kit()
    for x, y, r, back, front, _ in frame.engines:
        with kit.at(frame_at(x, y, back)):
            build_nozzle(kit, r, front - back, Kit(), square=square)
    points, faces, *_ = kit.mesh()
    return trimesh.Scene({"hull": trimesh.Trimesh(frame.hull.points, frame.hull.faces, process=False), "engines": trimesh.Trimesh(points, faces, process=False)})


def ship_drawing(heading: float = -32, **sizes) -> Image.Image:
    return drawn(plain_ship(**sizes), math.radians(heading), math.radians(36))


class WarshipTest(unittest.TestCase):
    def test_a_known_ship_is_measured_from_its_drawing(self):
        for heading, sizes in ((-32, {"engines": 2, "square": True}), (25, {"engines": 4, "beam": 0.7, "nose": 0.28, "thrust": 0.08}), (40, {"engines": 3, "beam": 0.45, "taper": 0.4, "nacelle": 0.8})):
            fit = warship_measure.fit_warship(*cut_out(ship_drawing(heading, **sizes)), sizes["engines"], sizes.get("square", False))
            self.assertLess(fit.loss, 0.08)
            self.assertAlmostEqual(math.degrees(fit.place[3]), heading, delta=4)
            found, _ = warship_measure.recipe_sizes(fit)
            self.assertLessEqual({"beam", "nose", "taper", "thrust", "nacelle", "spread"}, set(found))
            for name, slack in (("beam", 0.08), ("nose", 0.05), ("taper", 0.12), ("thrust", 0.015), ("nacelle", 0.08), ("spread", 0.1)):
                self.assertAlmostEqual(found[name], sizes.get(name, (SHAPE | DRIVE)[name]), delta=slack, msg=(heading, name))

    def test_the_measuring_outline_is_the_outline_of_the_built_ship(self):
        cam = 80.0, 80.0, 40.0, math.sin(-0.55), math.cos(-0.55), math.sin(0.6), math.cos(0.6)
        for engines, square, sizes in ((2, True, {}), (4, False, {"beam": 0.7, "thrust": 0.08, "depth": 1.5, "tower": 0.6}), (3, False, {"beam": 0.42, "nose": 0.3, "depth": 0.5, "tower": 1.9, "bridge": 0.55})):
            values = SHAPE | DRIVE | sizes
            measured = np.empty((160, 160), bool)
            place = np.array([*cam[:3], -0.55, 0.6, *(values[name] for name in warship_measure.NAMES)])
            warship_measure.ship_loss(place, engines, square, measured.copy(), np.ones((12, 160, 160)), measured)
            canvas = Image.new("1", (160, 160))
            for part in plain_ship(engines, square, **sizes).geometry.values():
                x, y = warship_measure.spot(cam, *part.vertices.T)
                for face in part.faces:
                    ImageDraw.Draw(canvas).polygon(list(zip(x[face], y[face])), fill=1)
            built = np.asarray(canvas)
            self.assertGreater((built & measured).sum() / (built | measured).sum(), 0.91, sizes)

    def test_unsure_sizes_are_left_out_and_impossible_ones_are_named(self):
        sizes = np.array([0.8, 0.12, 0.15, 1.0, 0.3, 1.0, 0.14, 0.6, 0.8])
        place = np.zeros(5)
        close = np.tile(np.concatenate([place, sizes]), (50, 1))
        close[:, 5 + warship_measure.NAMES.index("bridge")] = np.linspace(0.2, 0.6, 50)
        found, limited = warship_measure.recipe_sizes(warship_measure.Fit(place, sizes, 0.05, close))
        self.assertEqual((found["beam"], limited), (0.75, ["beam"]))
        self.assertEqual(set(warship_measure.NAMES) - set(found), {"bridge"})

    def test_stripes_are_told_from_shading_and_sorted_by_direction(self):
        rgb, solid = cut_out(ship_drawing())
        fit = warship_measure.fit_warship(rgb, solid, 2, False)
        rows, columns = np.nonzero(solid)
        out, along = warship_measure.on_deck(fit, solid, rows, columns)
        edge, band = (np.abs(out) > 0.75) & (np.abs(out) < 0.95), np.abs(along - 0.6) < 0.08
        for marks, colour, stripes in ((edge, (216, 147, 89), 1), (band, (42, 144, 148), 2), (edge | band, (54, 110, 195), 3), (edge, (63, 84, 107), 0), (band & False, (0, 0, 0), 0)):
            painted = rgb.copy()
            painted[rows[marks], columns[marks]] = colour
            found = warship_reader.read_colours(painted, solid, fit)
            self.assertEqual(found["stripes"], stripes, colour)
            self.assertEqual(found.get("paint"), "#" + bytes(colour).hex() if stripes else None)

    def test_engines_are_read_from_the_words_around_them(self):
        for prompt, count, square in (
            ("wedge hull, two very large round cylindrical rocket engines side by side at the stern", 2, 0),
            ("two very large square box-shaped rocket engines, each engine a long square housing", 2, 1),
            ("three cube-shaped thruster blocks, no round engines", 3, 1),
            ("no round engines, two square engines", 2, 1),
            ("square bridge, twin cannons, engine block at the rear", None, None),
            ("arkada dört adet kare motor", 4, 1),
            ("six round thrusters", 6, 0),
            ("destroyer with square bridge above round engines", None, 0),
            ("destroyer with boxy hull and two round engines", 2, 0),
            ("destroyer, four turrets near engines", None, None),
            ("two engines and square bridge", 2, None),
            ("kare köprülü iki yuvarlak motorlu savaş gemisi", 2, 0),
            ("cruiser with round radar dome and two square engines", 2, 1),
            ("a warship", None, None),
        ):
            words = warship_reader.engine_words(prompt)
            self.assertEqual((words.get("engines"), words.get("square")), (count, square), prompt)

    def test_engines_never_run_into_each_other(self):
        ends = [RECIPE[name][1:] for name in ("beam", "thrust", "spread")]
        for engines, (beam, thrust, spread) in itertools.product((2, 3, 4), itertools.product(*ends)):
            shape = {name: rule[1] for name, rule in RECIPE.items() if name in SHAPE} | {"beam": beam}
            seated = framed(drawn_lines(**shape), drawn_engines(engines, False, beam, thrust, 0.6, spread)).engines
            self.assertEqual(len(seated), engines)
            for a, b in itertools.combinations(seated, 2):
                self.assertGreater(math.dist(a[:2], b[:2]), 1.05 * (a[2] + b[2]), (engines, beam, thrust, spread))

    def test_a_drawing_is_rebuilt_as_the_ship_it_shows(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(serve, "OUT", Path(folder)):
            ship_drawing(square=True).save(Path(folder) / "ship.png")
            drawn(build_defence_turret(3), math.radians(130), math.radians(33)).save(Path(folder) / "turret.png")
            recipe = serve.read_code_recipe({"source_url": "/outputs/ship.png", "prompt": "space destroyer with six square engines"})
            self.assertEqual((recipe["model"], recipe["options"]["engines"], recipe["options"]["square"]), ("warship", 4, 1))
            self.assertIn("engines", recipe["limited"])
            self.assertLessEqual({"depth", "tower"}, set(recipe["guessed"]))
            self.assertFalse(recipe["unnamed"])
            for name, model in (("ship", "warship"), ("turret", "turret")):
                read = serve.read_code_recipe({"source_url": f"/outputs/{name}.png"})
                self.assertEqual((read["model"], read["unnamed"]), (model, True))
            with self.assertRaisesRegex(ValueError, "wedge-shaped"):
                serve.read_code_recipe({"source_url": "/outputs/turret.png", "prompt": "a sleek starfighter"})
            Image.new("RGB", (400, 400), (90, 90, 90)).save(Path(folder) / "blank.png")
            with self.assertRaisesRegex(ValueError, "background"):
                serve.read_code_recipe({"source_url": "/outputs/blank.png", "prompt": "battlecruiser"})
            meta = serve.build_code_model({"model": "warship", "seed": "1", **recipe["options"]})
            self.assertEqual(meta["code"], {"model": "warship", **recipe["options"]})
            built = trimesh.load(Path(folder) / meta["name"], force="scene")
            self.assertAlmostEqual(built.extents[2], 3.5, delta=0.15)
            self.assertIn(b"EXT_texture_webp", (Path(folder) / meta["name"]).read_bytes()[:200000])
            self.assertIsNotNone(built.geometry["hull"].visual.material.baseColorTexture)

    def test_every_setting_has_a_field_that_can_show_it(self):
        page = (Path(serve.__file__).parent / "index.html").read_text()
        for name, value in warship_reader.usual_recipe().items():
            self.assertIn(f'<label class="section-label" for="code-{name}">', page)
            if name == "paint" or RECIPE[name] == "colour":
                continue
            kind, least, most = RECIPE[name]
            self.assertTrue(least <= value <= most)
            field = page.split(f'id="code-{name}" name="{name}"')[1].split("</div>")[0]
            if kind is int:
                self.assertEqual(re.findall(r"<option(?: value=\"(\d)\")?[^>]*>(\d?)", field), [(str(v), "") if name != "engines" else ("", str(v)) for v in range(least, most + 1)])
            else:
                self.assertEqual([float(re.search(rf'{end}="([\d.]+)"', field)[1]) for end in ("min", "max", "value")], [least, most, value], name)


if __name__ == "__main__":
    unittest.main()
