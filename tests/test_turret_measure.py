import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))

import turret_measure
from turret_builder import LAYOUTS, RECIPE, build_defence_turret, mounted
from turret_reader import cut_out


def drawn(scene, heading: float, pitch: float, size: int = 512, colours: dict | None = None) -> Image.Image:
    c, s = math.cos(heading), math.sin(heading)
    triangles = np.concatenate([g.vertices[g.faces] for g in scene.geometry.values()]) @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    hues = np.concatenate([np.tile((colours or {}).get(name, (130, 140, 175)), (len(g.faces), 1)) for name, g in scene.geometry.items()])
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    look = np.array([0, math.sin(pitch), math.cos(pitch)])
    seen = normals @ look > 0
    triangles, normals, hues = triangles[seen], normals[seen], hues[seen]
    x, y = triangles[..., 0], triangles[..., 1] * math.cos(pitch) - triangles[..., 2] * math.sin(pitch)
    scale = 0.86 * size / max(np.ptp(x), np.ptp(y))
    x, y = (x - (x.max() + x.min()) / 2) * scale + size / 2, size / 2 - (y - (y.max() + y.min()) / 2) * scale
    light = 0.5 + 0.5 * np.clip(normals @ np.array([-0.4, 0.8, 0.45]), 0, 1)
    image = Image.new("RGB", (size, size), (253, 253, 250))
    pen = ImageDraw.Draw(image)
    for i in np.argsort((triangles @ look).mean(1)):
        pen.polygon(list(zip(x[i], y[i])), fill=tuple(int(k * light[i]) for k in hues[i]))
    return image


def fit_with(loss=0.05, heading=50, spread=0.0, front=1.4, back=0.6) -> turret_measure.Fit:
    guns = np.array([math.radians(heading), 0.2, front, back, 0.14, 0.23, 0.8, 0.3, 0.3, 1.2, 1.0, 0.5, 0.6])
    close = guns * (1 + np.linspace(-spread, spread, 50)[:, None])
    return turret_measure.Fit(guns, loss, close)


class TurretMeasureTest(unittest.TestCase):
    def test_barrels_of_a_known_turret_are_measured_from_its_drawing(self):
        for heading, sizes, least in (
            (129, {"length": 1.3, "thickness": 0.8, "elevation": 5}, 5),
            (-50, {"length": 0.7, "thickness": 1.1, "elevation": 18}, 0),
            (130, {"length": 0.8, "thickness": 1.4, "elevation": 8, "spacing": 2.0, "height": 1.5}, 5),
        ):
            fit = turret_measure.fit_turret(*cut_out(drawn(build_defence_turret(3, **sizes), math.radians(heading), math.radians(33))), 8, 2)
            found = turret_measure.sure_sizes(fit)
            self.assertGreaterEqual(len(found), least)
            mount = mounted(2, *(sizes.get(name, 1.0) for name in ("thickness", "spacing", "height")), sizes["elevation"])
            real = {"reach": (0.45 + 0.392 * sizes["length"]) / 0.6, "thick": mount.r / 0.6 / 0.88, "elevation": sizes["elevation"], "apart": mount.places[1][0] / 0.6, "level": mount.axis / 0.6}
            slack = {"reach": 0.08, "thick": 0.15, "apart": 0.15, "level": 0.1}
            for name, value in found.items():
                self.assertAlmostEqual(value, real[name], delta=8 if name == "elevation" else slack[name] * real[name], msg=(heading, name))

    def test_an_unclear_drawing_gives_no_sizes(self):
        self.assertEqual(set(turret_measure.sure_sizes(fit_with())), {"reach", "thick", "elevation", "apart", "level"})
        for unclear in (None, fit_with(loss=0.115), fit_with(heading=20), fit_with(heading=160), fit_with(heading=80), fit_with(spread=1.0)):
            self.assertEqual(turret_measure.sure_sizes(unclear), {})

    def test_the_longer_end_is_the_muzzle_whichever_way_the_barrel_was_fitted(self):
        ahead, turned = turret_measure.sure_sizes(fit_with()), turret_measure.sure_sizes(fit_with(front=0.6, back=1.4))
        self.assertEqual(ahead["reach"], turned["reach"])
        self.assertAlmostEqual(ahead["elevation"], math.degrees(0.2))
        self.assertAlmostEqual(turned["elevation"], -math.degrees(0.2))

    def test_the_sizes_of_a_usual_turret_give_back_its_own_settings(self):
        for barrels, wanted in (
            (2, {"length": 1.0, "thickness": 1.0, "spacing": 1.0, "height": 1.0, "elevation": 0.0}),
            (3, {"length": 0.3, "thickness": 1.0, "spacing": 2.0, "height": 1.2, "elevation": 4.0}),
            (4, {"length": 1.5, "thickness": 2.4, "spacing": 3.0, "height": 1.7, "elevation": 25.0}),
        ):
            sizes = {
                "reach": (0.45 + 0.392 * wanted["length"]) / 0.6,
                "thick": LAYOUTS[barrels][0] * wanted["thickness"] / 0.6 / 0.88,
                "apart": LAYOUTS[barrels][1][1][0] * wanted["spacing"] / 0.6,
                "level": 0.5 * wanted["height"] / 0.6,
                "elevation": wanted["elevation"] or -5,
            }
            settings, limited = turret_measure.recipe_sizes(sizes, barrels)
            self.assertEqual((set(settings), limited), (set(wanted), []))
            for name, value in wanted.items():
                self.assertAlmostEqual(settings[name], value, delta=0.011, msg=name)

    def test_the_base_changes_width_only_when_the_barrels_do_not_fit_otherwise(self):
        slim, _ = turret_measure.recipe_sizes({"reach": 1.0, "thick": 0.06}, 2)
        self.assertGreater(slim["width"], 1)
        stout, _ = turret_measure.recipe_sizes({"reach": 2.4, "thick": 0.36}, 2)
        self.assertLess(stout["width"], 1)

    def test_a_striped_cut_out_too_thin_to_measure_is_left_unread(self):
        rgb, solid = np.full((512, 512, 3), 120.0), np.zeros((512, 512), bool)
        solid[:, ::4] = True
        self.assertIsNone(turret_measure.fit_turret(rgb, solid, 4, 4))

    def test_sizes_beyond_the_builder_are_held_at_its_limits_and_named(self):
        for size, barrels in itertools.product((0.01, 9.0), (2, 3, 4)):
            settings, limited = turret_measure.recipe_sizes({"reach": size, "thick": size, "apart": size, "level": size, "elevation": 60}, barrels)
            for name, value in settings.items():
                self.assertTrue(RECIPE[name][1] <= value <= RECIPE[name][2], (name, value))
            self.assertEqual(set(limited), {"length", "thickness", "spacing", "height", "elevation"})
        self.assertEqual(turret_measure.recipe_sizes({}, 2), ({}, []))


if __name__ == "__main__":
    unittest.main()
