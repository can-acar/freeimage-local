import itertools
import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "ui"), str(Path(__file__).resolve().parent)]

import building_measure
import building_reader
import serve
from building_builder import COLUMN, CRYSTAL, LAB, REACTOR, RECIPE, RIG, SILO, SIZES, USUAL, build_building
from test_turret_measure import drawn

CYAN = {"glass": (60, 250, 240), "plasma": (60, 250, 240)}


def sized(kind: int, **sizes) -> dict:
    return dict(zip(SIZES, USUAL[kind])) | {"kind": kind} | sizes


def drawing(recipe: dict, heading: float = -28, pitch: float = 32) -> Image.Image:
    return drawn(build_building(3, **recipe), math.radians(heading), math.radians(pitch), colours=CYAN)


class BuildingTest(unittest.TestCase):
    def check_measured(self, recipe: dict, names: tuple, prompt: str):
        found, guessed, _ = building_reader.read_building(drawing(recipe), prompt)
        self.assertEqual((found["kind"], found["sides"], found["around"]), (recipe["kind"], recipe.get("sides", 8), recipe["around"]))
        for name in names:
            _, least, most = RECIPE[name]
            self.assertAlmostEqual(found[name], recipe[name], delta=0.1 * (most - least), msg=(prompt, name))
        self.assertAlmostEqual(found["step"], recipe["step"], delta=0.06)
        return found, guessed

    def test_a_known_crystal_refinery_is_measured_from_its_drawing(self):
        found, guessed = self.check_measured(sized(CRYSTAL, wide=0.6, tall=1.7, slim=0.5, level=0.4), ("wide", "tall", "foot", "slim", "level"), "crystal refinery")
        red, green, blue = bytes.fromhex(found["paint"][1:])
        self.assertGreater(min(green, blue), 2 * red)
        self.assertLessEqual({"step", "around"}, set(guessed))

    def test_a_known_silo_is_measured_from_its_drawing(self):
        self.check_measured(sized(SILO, sides=6, wide=0.6, tall=2.4), ("wide", "tall", "foot", "slim", "level"), "ore silo")

    def test_a_known_reactor_with_three_pylons_is_measured_from_its_drawing(self):
        self.check_measured(sized(REACTOR, wide=0.65, tall=1.3, around=3, side=0.5), ("wide", "tall", "foot", "side"), "fusion reactor with three pylons")

    def test_a_round_platform_the_prompt_does_not_mention_is_reported_as_estimated(self):
        found, guessed, _ = building_reader.read_building(drawing(sized(SILO, sides=12, tall=2.4)), "ore silo")
        self.assertTrue(found["sides"] == 12 or "sides" in guessed, found)

    def test_the_measuring_outline_is_the_outline_of_the_built_building(self):
        heading, pitch, scale = 0.3, 0.56, 42.0
        for kind, sides, sizes in ((CRYSTAL, 8, {}), (REACTOR, 6, {}), (REACTOR, 12, {"wide": 0.6, "foot": 0.5, "around": 0}), (COLUMN, 12, {}), (SILO, 5, {}), (SILO, 8, {"wide": 0.5, "tall": 2.2, "foot": 0.4}), (LAB, 8, {}), (LAB, 4, {"wide": 0.8, "tall": 1.2, "level": 0.8}), (RIG, 8, {})):
            recipe = sized(kind, sides=sides, **sizes)
            place = [80, 130, scale, pitch, heading * sides / (2 * math.pi), 0.5 + heading * max(recipe["around"], 1) / (2 * math.pi), 0]
            rooms = [np.empty((160, 160), bool) for _ in range(3)]
            blank = np.zeros((160, 160), bool)
            building_measure.building_loss(np.array(place + [recipe[name] for name in building_measure.NAMES]), kind, sides, recipe["around"], blank, blank, np.ones((12, 160, 160)), *rooms)
            canvas = Image.new("1", (160, 160))
            for part in build_building(1, **recipe).geometry.values():
                x, y, z = part.vertices.T
                across, near = x * math.cos(heading) + z * math.sin(heading), z * math.cos(heading) - x * math.sin(heading)
                column, row = 80 + scale * across, 130 + scale * (near * math.sin(pitch) - y * math.cos(pitch))
                for face in part.faces:
                    ImageDraw.Draw(canvas).polygon(list(zip(column[face], row[face])), fill=1)
            built = ndimage.binary_fill_holes(np.asarray(canvas))
            self.assertGreater((built & rooms[1]).sum() / (built | rooms[1]).sum(), 0.88 if kind == COLUMN else 0.92, recipe)

    def test_every_kind_can_be_built_at_both_ends_of_every_setting(self):
        for kind in USUAL:
            for ends in (itertools.repeat(1), itertools.repeat(2), *np.random.default_rng(kind).integers(1, 3, (3, len(RECIPE))).tolist()):
                recipe = {name: rule[end] for (name, rule), end in zip(RECIPE.items(), ends) if rule != "colour"} | {"kind": kind}
                points = np.concatenate([part.vertices for part in build_building(5, **recipe).geometry.values()])
                self.assertTrue(np.isfinite(points).all())
                self.assertGreater(points[:, 1].min(), -0.01, recipe)
                self.assertAlmostEqual(points[:, 1].max(), recipe["step"] + recipe["tall"], delta=0.25, msg=recipe)

    def test_the_building_kind_comes_from_the_words_before_the_details(self):
        for prompt, kind in (
            ("Futuristic planetary crystal refinery building with levitating prism", CRYSTAL), ("crystal storage silo", SILO), ("deuterium tank", SILO),
            ("Sci-fi orbital mining drilling rig complex with four legs, armored ore silos", RIG), ("deuterium synthesizer with storage tanks", COLUMN),
            ("magnetic confinement fusion reactor dome with pylons", REACTOR), ("white research lab, crystal roof", LAB), ("Döteryum tankı", SILO),
            ("metal madeni", RIG), ("missile silo", None), ("solar plant", None), ("cargo ship with ore silos", None), ("orbital mining ship", None), ("", None),
            ("futuristic main battle tank", None), ("oil tanker", None), ("alliance depot", None), ("ore silo for trucks", SILO), ("metal deposu", SILO), ("cevher silosu", SILO),
        ):
            self.assertEqual(building_reader.building_named(prompt), kind, prompt)

    def test_a_drawing_goes_to_the_reader_of_what_its_prompt_names(self):
        with tempfile.TemporaryDirectory() as folder:
            Image.new("RGB", (64, 64), "white").save(Path(folder) / "a.png")
            with mock.patch.object(serve, "OUT", Path(folder)):
                for prompt, model in (("crystal refinery on a hexagonal platform", "building"), ("plasma turret next to a fusion reactor", "turret"), ("armored battlecruiser with reactor", "warship"), ("deuterium synthesizer next to a plasma turret", "building"),
                    ("crystal refinery for starships", "building"), ("crystal plasma turret", "turret"), ("reactor powered laser turret", "turret"), ("tank-mounted twin barrel turret", "turret"),
                    ("kristal plazma tareti", "turret"), ("reaktör destekli plazma kulesi", "turret"), ("plasma turret on a cruiser", "turret"), ("crystal battlecruiser", "warship"),
                    ("reactor-driven armored battlecruiser", "warship"), ("crystal cruiser with twin turrets", "warship"), ("reaktörlü kruvazör", "warship"), ("tanker spaceship", "warship")):
                    readers = {name: mock.Mock(return_value=({}, [], [])) for name in ("read_building", "read_turret", "read_warship")}
                    with mock.patch.multiple(serve, **readers):
                        answer = serve.read_code_recipe({"source_url": "/outputs/a.png", "prompt": prompt})
                    self.assertEqual(answer["model"], model, prompt)
                    self.assertEqual([name for name, reader in readers.items() if reader.called], [f"read_{model}"])
                with self.assertRaisesRegex(ValueError, "drilling rig"):
                    serve.read_code_recipe({"source_url": "/outputs/a.png", "prompt": "solar plant"})

    def test_the_page_offers_every_setting_with_the_usual_sizes_of_each_kind(self):
        page = (Path(serve.__file__).parent / "index.html").read_text()
        usual = [json.loads(found) for found in re.findall(r"data-usual='([^']*)'", page)]
        self.assertEqual(usual, [dict(zip(SIZES, USUAL[kind])) for kind in sorted(USUAL)])
        for name, rule in RECIPE.items():
            field = re.search(rf'<div data-code-model="([^"]*)" hidden>\s*<label[^>]*for="code-{name}".*?</div>', page, re.S)
            self.assertIn("building", field[1].split())
            if limits := re.search(r'min="([\d.]+)" max="([\d.]+)"', field[0]):
                self.assertEqual(tuple(map(float, limits.groups())), rule[1:])


if __name__ == "__main__":
    unittest.main()
