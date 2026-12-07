"""Run the saved notebook cells against a disposable synthetic dataset."""

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageOps

from audit_io import SPLITS, audit_run, load_config, load_coco, snapshot

NOTEBOOKS = ("01_coco_integrity", "02_duplicate_and_split_audit")


class AuditIntegration(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.project = root / "project"
        self.exploration = self.project / "exploration"
        self.exploration.mkdir(parents=True)
        self.dataset = root / "synthetic data"
        self.output = root / "results"
        self.settings = self.project / "dataset.local.json"
        self.settings.write_text(json.dumps({
            "dataset_root": "../synthetic data", "output_root": "../results",
            "dataset_version": "synthetic",
        }), encoding="utf-8")
        create_fixture(self.dataset)
        self.config = load_config(self.settings)
        for name in NOTEBOOKS:
            shutil.copyfile(Path(__file__).with_name(name + ".ipynb"), self.exploration / (name + ".ipynb"))

    def test_both_notebooks_preserve_inputs_and_record_findings(self):
        before = snapshot(self.config)
        # Exercise the actual notebook bootstrap with an isolated copy of the project.
        shutil.copyfile(Path(__file__).with_name("audit_io.py"), self.exploration / "audit_io.py")
        runner = """
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
scope = {}
for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
    if cell["cell_type"] == "code":
        assert cell["outputs"] == []
        exec(compile("".join(cell["source"]), path.name, "exec"), scope)
"""
        for name, working_directory in zip(NOTEBOOKS, (self.project, self.exploration)):
            notebook = self.exploration / (name + ".ipynb")
            process = subprocess.run([sys.executable, "-c", runner, str(notebook)],
                                     cwd=working_directory, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        self.assertEqual(snapshot(self.config), before)
        reports = {}
        for path in self.output.glob("*/run.json"):
            report = json.loads(path.read_text(encoding="utf-8"))
            reports[report["notebook"]] = report
            self.assertEqual(report["status"], "completed")
            self.assertTrue(report["source_unchanged"])
            self.assertEqual(report["inputs_before"], before)
            self.assertEqual(report["inputs_after"], before)
            self.assertEqual(report["dataset_version"], "synthetic")
            self.assertEqual(len(report["code"]["files"]), 2)
            self.assertTrue(report["parameters"])
        self.assertEqual(set(reports), set(NOTEBOOKS))
        train = reports[NOTEBOOKS[0]]["results"]["splits"]["train"]
        self.assertEqual(train["checks"]["missing_image_files"], 1)
        self.assertEqual(train["checks"]["decode_failures"], 1)
        self.assertEqual(train["checks"]["invalid_annotations_records"], 1)
        self.assertEqual(train["box_findings"][0]["issue"], "out of bounds")
        duplicates = reports[NOTEBOOKS[1]]["results"]
        self.assertEqual(len(duplicates["exact_cross_split"]), 1)
        self.assertEqual(len(duplicates["perceptual_pairs"]), 2)
        self.assertEqual(duplicates["decode_failures"], {"train": 1})

    def test_invalid_input_and_output_separation(self):
        annotation = self.dataset / "valid" / "_annotations.coco.json"
        annotation.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "valid COCO"):
            load_coco(annotation.parent, "valid")
        annotation.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "could not be read as JSON"):
            load_coco(annotation.parent, "valid")
        self.settings.write_text(json.dumps({
            "dataset_root": str(self.dataset), "output_root": str(self.dataset / "results"),
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "must be separate"):
            load_config(self.settings)

    def test_changed_source_fails_the_run(self):
        # Only the disposable synthetic fixture is mutated.
        with self.assertRaisesRegex(RuntimeError, "Source files changed"):
            with audit_run(self.config, NOTEBOOKS[0], {}):
                (self.dataset / "new.txt").write_text("change", encoding="utf-8")
        report = json.loads(next(self.output.glob("*/run.json")).read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["source_unchanged"])


def create_fixture(dataset):
    photo = Image.new("RGB", (120, 100), "gray")
    draw = ImageDraw.Draw(photo)
    draw.rectangle((10, 20, 47, 87), fill="white")
    draw.ellipse((65, 36, 101, 69), fill="black")
    for split in SPLITS:
        folder = dataset / split
        folder.mkdir(parents=True)
        fixture = ImageOps.mirror(photo) if split == "train" else photo
        fixture.save(folder / "fixture.png")
        images = [{"id": 1, "file_name": "fixture.png", "width": 120, "height": 100}]
        annotations = [{"id": 1, "image_id": 1, "category_id": 1,
                        "bbox": [-2 if split == "train" else 2, 1, 30, 20]}]
        if split == "train":
            for image_id, name in ((2, "broken.png"), (3, "missing.png")):
                images.append({"id": image_id, "file_name": name, "width": 120, "height": 100})
            (folder / "broken.png").write_bytes(b"invalid image")
            annotations.append({"id": 2, "image_id": None, "category_id": 1})
        (folder / "_annotations.coco.json").write_text(json.dumps({
            "images": images, "annotations": annotations, "categories": [{"id": 1, "name": "fixture"}],
        }), encoding="utf-8")


if __name__ == "__main__":
    unittest.main(verbosity=2)
