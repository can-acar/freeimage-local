import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))

import probe_builder


class ProbeBuilderTest(unittest.TestCase):
    def test_a_probe_survives_export_light_mirrored_and_with_its_engine_at_the_stern(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "probe.glb"
            probe_builder.build_probe(3).export(target)
            scene = trimesh.load(target, force="scene")
        self.assertLess(sum(len(g.faces) for g in scene.geometry.values()), 20_000)
        self.assertTrue({"iris", "beacons", "nozzle_glow"} <= set(scene.geometry))
        low, high = scene.bounds
        self.assertTrue(np.isfinite(scene.bounds).all())
        self.assertAlmostEqual(low[0], -high[0], delta=0.01)
        self.assertLess(scene.graph["engine_0"][0][2, 3], probe_builder.ENGINE_BACK)
        self.assertGreater(scene.geometry["iris"].bounds[0][2], probe_builder.NOSE)

    def test_paint_and_reach_change_the_probe(self):
        colours = lambda scene: np.concatenate([g.visual.vertex_attributes["color"][:, :3] for n, g in scene.geometry.items() if n.startswith("probe")]).astype(int)
        green, short = probe_builder.build_probe(paint=(20, 200, 40)), probe_builder.build_probe(reach=0.5)
        greenish = lambda scene: (colours(scene)[:, 1] > 2 * colours(scene)[:, [0, 2]].max(axis=1)).sum()
        self.assertGreater(greenish(green), 50)
        self.assertEqual(greenish(short), 0)
        self.assertLess(np.ptp(short.bounds[:, 0]), np.ptp(green.bounds[:, 0]))

    def test_armour_plates_face_outward_on_both_sides_of_the_hull(self):
        corners = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], float)
        for frame in (np.eye(4), probe_builder.MIRROR):
            kit = probe_builder.Kit()
            with kit.at(frame):
                probe_builder.armour_facet(kit, np.random.default_rng(1), corners, probe_builder.WORN, False)
            points, faces, finishes, which = kit.mesh()
            plates = np.isin(which, [i for i, f in enumerate(finishes) if f in (*probe_builder.PLATES, probe_builder.WORN)])
            normals = trimesh.Trimesh(points, faces, process=False).triangles_cross[plates]
            self.assertGreater(len(normals), 100)
            self.assertGreaterEqual(normals[:, 1].min(), -1e-9)


if __name__ == "__main__":
    unittest.main()
