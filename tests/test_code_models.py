import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))

import serve


class CodeModelsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out, self.models = Path(folder.name) / "out", Path(folder.name) / "models"
        self.out.mkdir()
        for name, value in (("OUT", self.out), ("OGAME_MODELS_DIR", str(self.models))):
            patch = mock.patch.object(serve, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_built_models_reach_the_gallery_and_the_game_unchanged_and_can_be_deleted(self):
        for body in ({"model": "probe", "reach": "1"}, {"model": "satellite", "panels": "2"}, {"model": "turret", "barrels": "2", "sides": "6", "thickness": "1.2", "body": "#c8cbd0", "base": "#3c4048"}, {"model": "building", "kind": "1", "wide": "0.6", "around": "3"}):
            meta = serve.build_code_model({**body, "paint": "#28a05a", "seed": "7"})
            self.assertEqual(serve.list_history()[0]["id"], meta["id"])
            self.assertEqual(meta["faces"], sum(len(g.faces) for g in trimesh.load(self.out / meta["name"], force="scene").geometry.values()))
            serve.export_to_ogame({"glb_name": meta["name"], "ship_type": "espionageProbe"})
            self.assertEqual((self.models / "espionageProbe.glb").read_bytes(), (self.out / meta["name"]).read_bytes())
            self.assertEqual(set(meta["code"]), {*body, "paint"})
            again = serve.build_code_model(meta["code"])
            self.assertNotEqual(again["id"], meta["id"])
            for item in (meta, again):
                serve.delete_output_item({"id": item["id"]})
            self.assertEqual(list(self.out.iterdir()), [])

    def test_the_viewer_keeps_the_own_materials_of_every_code_built_part(self):
        page = (Path(serve.__file__).parent / "index.html").read_text()
        kept = "|".join(re.search(rf"/\^\(({first}\|[^)]*)\)/", page)[1] for first in ("glass", "fittings"))
        for _, build, *_ in serve.CODE_MODELS.values():
            for name, part in build(1).geometry.items():
                if getattr(getattr(part.visual, "material", None), "baseColorTexture", None) is None:
                    self.assertRegex(name, f"^({kept})")

    def test_bad_settings_are_refused_before_anything_is_written(self):
        good = {"model": "satellite", "panels": 3, "paint": "#28a05a"}
        for wrong in ({"model": "tank"}, {"paint": "red"}, {"panels": 500}, {"panels": None}, {"model": "probe", "reach": "nan"}, {"model": "probe", "reach": "inf"}, {"model": "turret", "barrels": 5}, {"model": "turret", "thickness": "3"}, {"model": "turret", "base": "grey"}, {"model": "turret", "body": None}, {"model": "building", "kind": 6}, {"model": "building", "tall": "9"}):
            with self.assertRaises(ValueError, msg=json.dumps(wrong)):
                serve.build_code_model({**good, **wrong})
        self.assertEqual(list(self.out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
