import itertools
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))

import turret_builder
from ship_kit import Finish, Kit

PAINT = Finish((155, 60, 255), 0.25, 0.62)
ENDS = {name: rule[1:] for name, rule in turret_builder.RECIPE.items() if rule != "colour"}


def facing(kit: Kit, direction) -> tuple[np.ndarray, np.ndarray]:
    points, faces, _, _ = kit.mesh()
    mesh = trimesh.Trimesh(points, faces, process=False)
    return mesh.triangles_center, mesh.triangles_cross @ np.asarray(direction, float)


class TurretBuilderTest(unittest.TestCase):
    def test_every_recipe_end_survives_export_light_and_standing_on_the_ground(self):
        for barrels, end in itertools.product(turret_builder.LAYOUTS, (0, 1)):
            recipe = {name: limits[end] for name, limits in ENDS.items()} | {"barrels": barrels}
            with tempfile.TemporaryDirectory() as folder:
                target = Path(folder) / "turret.glb"
                turret_builder.build_defence_turret(2, **recipe).export(target)
                scene = trimesh.load(target, force="scene")
            self.assertLess(sum(len(g.faces) for g in scene.geometry.values()), 60_000)
            self.assertTrue({"beacons", "plasma"} <= set(scene.geometry))
            self.assertAlmostEqual(scene.bounds[0][1], 0, places=3)

    def test_the_heaviest_turrets_stay_under_the_triangle_limit(self):
        for seed, spacing in itertools.product((5, 12), (1, 3)):
            scene = turret_builder.build_defence_turret(seed, barrels=4, sides=12, coils=10, length=1.5, width=1.3, thickness=2.4, spacing=spacing, height=1.7, elevation=0)
            self.assertLess(sum(len(g.faces) for g in scene.geometry.values()), 60_000)

    def test_base_plates_face_outward_for_every_shape(self):
        for sides in range(ENDS["sides"][0], ENDS["sides"][1] + 1):
            kit = Kit()
            turret_builder.build_base(kit, Kit(), Kit(), np.random.default_rng(0), PAINT, sides)
            points, faces, finishes, which = kit.mesh()
            plates = np.isin(which, [i for i, f in enumerate(finishes) if f in turret_builder.PLATES])
            mesh = trimesh.Trimesh(points, faces[plates], process=False)
            outward = np.einsum("ij,ij->i", mesh.triangles_cross, mesh.triangles_center * [1, 0, 1] + [0, 0.3, 0])
            self.assertGreater(outward[outward > 0].sum(), 2 * -outward[outward < 0].sum())

    def test_a_gun_shows_only_outer_faces_at_its_back_and_front(self):
        for thickness in ENDS["thickness"]:
            for slim, _ in turret_builder.LAYOUTS.values():
                kit = Kit()
                turret_builder.build_gun(kit, Kit(), slim * thickness, PAINT)
                centres, back = facing(kit, (0, 0, -1))
                rear = centres[:, 2] < -0.3595
                self.assertGreater(back[rear].min(), -1e-9)
                self.assertGreater(back[rear].sum(), 0)
                centres, front = facing(kit, (0, 0, 1))
                self.assertGreater(front[centres[:, 2] > centres[:, 2].max() - 1e-4].min(), -1e-9)

    def test_guns_clear_each_other_the_head_and_the_turntable_over_the_whole_recipe(self):
        for barrels, *sizes in itertools.product(turret_builder.LAYOUTS, np.arange(0.6, 2.401, 0.05), np.linspace(*ENDS["spacing"], 12), ENDS["height"], (0, 12, 25)):
            mount, elevation = turret_builder.mounted(barrels, *sizes), sizes[-1]
            r, places, axis, core, cheek = mount
            self.assertEqual(len(places), barrels)
            for a, b in itertools.combinations(places, 2):
                self.assertGreater(math.dist(a, b), 2 * turret_builder.MUZZLE * r)
            for x, y in places:
                if not core:
                    self.assertLessEqual(abs(x) + turret_builder.COLLAR * r, cheek + 1e-9)
                elif x:
                    self.assertGreaterEqual(abs(x) - turret_builder.COLLAR * r, core)
                back, tilt = turret_builder.breech_reach(y, r, elevation, axis), math.radians(elevation)
                self.assertGreater(back, turret_builder.BREECH_LEAST - 1e-9)
                self.assertGreaterEqual(axis + (y - 1.06 * r) * math.cos(tilt) - back * math.sin(tilt), turret_builder.FLOOR - 1e-9)
                self.assertGreaterEqual(axis + y - turret_builder.MUZZLE * r, turret_builder.FLOOR - 1e-9)

    def test_barrel_gap_and_mount_height_are_built_as_asked(self):
        for spacing, height in ((1.6, 1.4), (2.8, 1.7)):
            mount = turret_builder.mounted(2, 1.0, spacing, height)
            self.assertAlmostEqual(mount.places[1][0], 0.135 * spacing)
            self.assertAlmostEqual(mount.axis, 0.5 * height)
        self.assertEqual(turret_builder.mounted(2).core, 0)
        self.assertGreater(turret_builder.mounted(2, thickness=2.0).core, 0)

    def test_the_slim_head_stands_on_the_turntable_and_stays_out_of_the_guns(self):
        for barrels, thickness, spacing, height, elevation in ((2, 1.0, 1.6, 1.0, 25), (2, 2.4, 3.0, 1.7, 0), (3, 1.4, 1.0, 1.3, 9), (4, 1.8, 1.0, 0.9, 0), (4, 1.0, 2.0, 1.4, 20)):
            mount, kit = turret_builder.mounted(barrels, thickness, spacing, height, elevation), Kit()
            self.assertGreater(mount.core, 0)
            turret_builder.build_slim_head(kit, Kit(), np.random.default_rng(0), PAINT, mount, elevation)
            points, tilt = kit.mesh()[0], math.radians(elevation)
            self.assertLess(points[:, 1].min(), turret_builder.DECK[1] + 0.062)
            along = points[:, 2] * math.cos(tilt) + (points[:, 1] - mount.axis) * math.sin(tilt)
            over = (points[:, 1] - mount.axis) * math.cos(tilt) - points[:, 2] * math.sin(tilt)
            for x, y in ((x, y) for x, y in mount.places if x):
                back = turret_builder.breech_reach(y, mount.r, elevation, mount.axis)
                radius = np.where((along > 0.05) & (along < 0.285), 1.24, np.where((along > 0.04 - back) & (along <= 0.05), 1.06, 0)) * mount.r
                self.assertLess((radius - np.hypot(points[:, 0] - x, over - y)).max(), 0.001, (barrels, thickness, spacing))

    def test_a_thick_single_gun_stands_on_cheeks_that_reach_the_deck(self):
        mount, kit = turret_builder.mounted(1, 2.4, height=1.7), Kit()
        turret_builder.build_head(kit, Kit(), np.random.default_rng(0), PAINT, False, mount.axis, mount.cheek)
        points = kit.mesh()[0]
        self.assertLess(points[abs(points[:, 0]) > mount.cheek - 1e-6][:, 1].min(), turret_builder.DECK[1])

    def test_the_antenna_stands_on_the_gun_when_the_gun_is_higher_than_the_roof(self):
        for thickness, elevation in ((2.4, 0), (2.4, 25), (1.0, 9)):
            mount = turret_builder.mounted(1, thickness, elevation=elevation)
            foot = turret_builder.rest_height(mount, elevation, -0.12, -0.1, 0.14, 1.06, 0.0) - mount.axis
            tilt = math.radians(elevation)
            surface = [y * math.cos(tilt) + z * math.sin(tilt) for z in np.linspace(-0.4, 0.1, 2000) for y in [math.sqrt(max(0, (1.06 * mount.r) ** 2 - 0.12**2))] if abs(z * math.cos(tilt) - y * math.sin(tilt) + 0.1) < 2e-4]
            self.assertAlmostEqual(foot, max([0.14, *surface]), delta=0.002)

    def test_built_ratios_tell_when_gap_or_height_is_not_what_was_asked(self):
        same = turret_builder.built_ratios(2, 1.0, 1.6, 1.4, 9)
        self.assertAlmostEqual(same["spacing"], 1)
        self.assertAlmostEqual(same["height"], 1)
        moved = turret_builder.built_ratios(4, 2.4, 1.0, 0.9, 9)
        self.assertGreater(min(moved.values()), 1.3)
        self.assertEqual(set(turret_builder.built_ratios(1, 1.0, 1.0, 1.0, 9)), {"height"})

    def test_the_breech_reaches_into_the_collar(self):
        kit = Kit()
        turret_builder.build_gun(kit, Kit(), 0.07, PAINT)
        spans = [(points[:, 2].min(), points[:, 2].max()) for points in kit.points]
        self.assertGreater(spans[0][1], min(low for low, _ in spans if low > -0.1))

    def test_the_camera_stands_clear_of_the_guns_over_the_whole_recipe(self):
        for barrels, thickness, spacing, elevation in itertools.product(turret_builder.LAYOUTS, (0.6, 1.2, 2.4), (1, 3), np.linspace(*ENDS["elevation"], 6)):
            kit = Kit()
            mount = turret_builder.mounted(barrels, thickness, spacing, 1.0, elevation)
            with kit.at(turret_builder.pitched(0, mount.axis, 0, -elevation)):
                for x, y in mount.places:
                    with kit.at(turret_builder.frame_at(x, y, 0)):
                        kit.lathe([[turret_builder.COLLAR * mount.r, z] for z in np.linspace(0.02, 0.3, 60)], PAINT, 64)
            points = kit.mesh()[0]
            for x, z in ((0.12, 0.06), (0.0, 0.09)):
                under = points[(abs(points[:, 0] - x) < 0.033) & (abs(points[:, 2] - z) < 0.056)]
                box = turret_builder.rest_height(mount, elevation, x, z + 0.056, 0.1) + 0.02
                self.assertGreater(box, under[:, 1].max(initial=0.0), (barrels, thickness, spacing, elevation))

    def test_an_accent_equal_to_a_plate_grey_keeps_its_colour(self):
        kit = Kit()
        for finish in (Finish(turret_builder.GREY, *turret_builder.MATT), turret_builder.PLATES[0]):
            kit.block(1, 1, 1, finish)
        turret_builder.tinted(kit, 0, None, (200, 20, 20))
        self.assertEqual([finish.rgb for finish, _ in kit.finishes], [turret_builder.GREY, (200, 20, 20)])

    def test_body_and_base_take_their_own_colours(self):
        red, green = (200, 20, 20), (20, 200, 20)
        scene = turret_builder.build_defence_turret(1, body=red, base=green)
        points = np.concatenate([g.vertices for n, g in scene.geometry.items() if n.startswith("turret")])
        tones = np.concatenate([g.visual.vertex_attributes["color"][:, :3] for n, g in scene.geometry.items() if n.startswith("turret")]).astype(int)
        reddish, greenish = tones[:, 0] > 2 * tones[:, 1:].max(1) + 5, tones[:, 1] > 2 * tones[:, [0, 2]].max(1) + 5
        self.assertGreater(points[reddish][:, 1].min(), 0.25)
        self.assertLess(points[greenish][:, 1].max(), 0.35)
        self.assertGreater(min(reddish.sum(), greenish.sum()), 1000)

    def test_the_accent_colour_lights_the_plasma_even_when_it_is_black(self):
        np.testing.assert_allclose(turret_builder.light_of((0, 255, 0)), (0, 1, 0))
        self.assertEqual(turret_builder.light_of((0, 0, 0)), (1.0, 1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
