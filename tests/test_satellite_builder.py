import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))

import satellite_builder


class SatelliteBuilderTest(unittest.TestCase):
    def test_a_satellite_survives_export_light_and_mirrored_without_an_engine(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "satellite.glb"
            satellite_builder.build_satellite(2).export(target)
            scene = trimesh.load(target, force="scene")
        self.assertLess(sum(len(g.faces) for g in scene.geometry.values()), 8_000)
        self.assertTrue({"beacons", "emitter"} <= set(scene.geometry))
        self.assertAlmostEqual(scene.bounds[0][0], -scene.bounds[1][0], delta=0.01)
        self.assertFalse([n for n in scene.graph.nodes if str(n).startswith("engine_")])

    def test_solar_cells_face_up_on_both_wings(self):
        for frame in (np.eye(4), satellite_builder.MIRROR):
            kit = satellite_builder.Kit()
            with kit.at(frame):
                satellite_builder.build_panel(kit, np.random.default_rng(0))
            points, faces, finishes, which = kit.mesh()
            cells = np.isin(which, [finishes.index(f) for f in (satellite_builder.CELL, satellite_builder.CELL_ALT)])
            self.assertEqual(cells.sum(), 64)
            self.assertGreater(trimesh.Trimesh(points, faces, process=False).triangles_cross[cells][:, 1].min(), 0)

    def test_more_panels_make_longer_wings(self):
        spans = [np.ptp(satellite_builder.build_satellite(panels=n).bounds[:, 0]) for n in (1, 3)]
        self.assertAlmostEqual(spans[1] - spans[0], 4 * (satellite_builder.PANEL_WIDE + satellite_builder.GAP), places=3)


if __name__ == "__main__":
    unittest.main()
