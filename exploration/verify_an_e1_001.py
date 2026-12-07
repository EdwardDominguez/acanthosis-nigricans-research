import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
G4 = ROOT / "DATA-AN-004-G4"
OUT = ROOT / "experiments" / "AN-E1-001"
CLASSES = ["Acanthosis Nigricans", "Confluent and Reticulated Papillomatosis", "Healthy", "TFFD"]
SPLITS = {"train": (2505, 3224), "valid": (313, 410)}
COCO = "_annotations.coco.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify():
    checksums = read(G4 / "archivos_sha256.json")
    lineage = read(G4 / "linaje.json")
    group = read(G4 / "grupo_precautorio.json")
    decisions = Counter(row["decision"] for row in lineage["imagenes"].values())
    eligible = {}
    for row in lineage["imagenes"].values():
        if row["decision"] != "inclusion_provisional":
            assert row["archivo_derivado"] is None
        elif row["particion_propuesta"] in SPLITS:
            key = row["archivo_derivado"]
            assert key not in eligible
            eligible[key] = row
    assert decisions["cuarentena"] == 137 and decisions["exclusion"] == 164, decisions
    report = {"splits": {}, "lineage_decisions": decisions}
    by_split = {}
    seen = set()
    group_counts = Counter()
    for split, (image_count, annotation_count) in SPLITS.items():
        folder = G4 / "dataset" / split
        assert folder.resolve() == folder
        payload = (folder / COCO).read_bytes()
        sha = digest(payload)
        assert checksums[f"{split}/{COCO}"] == sha
        data = json.loads(payload)
        assert {x["id"]: x["name"] for x in data["categories"]} == dict(enumerate(["skin"] + CLASSES))
        images = {x["id"]: x for x in data["images"]}
        assert len(images) == len(data["images"]) == image_count
        assert len({x["id"] for x in data["annotations"]}) == len(data["annotations"]) == annotation_count
        filenames = {im["file_name"] for im in images.values()}
        assert len(filenames) == image_count
        assert {p.name for p in folder.iterdir()} == filenames | {COCO}
        labels = defaultdict(set)
        annotation_counts = Counter()
        multiplicity = Counter()
        for annotation in data["annotations"]:
            im = images[annotation["image_id"]]
            cls = annotation["category_id"]
            x, y, w, h = annotation["bbox"]
            assert cls in range(1, 5)
            assert all(map(math.isfinite, (x, y, w, h))) and min(x, y) >= 0 and min(w, h) > 0
            assert x + w <= im["width"] + 1e-5 and y + h <= im["height"] + 1e-5
            labels[im["id"]].add(cls)
            annotation_counts[CLASSES[cls - 1]] += 1
            multiplicity[im["id"]] += 1

        rows = []
        group_paths = set()
        hashes = set()
        for im in images.values():
            name = im["file_name"]
            assert Path(name).name == name
            path = folder / name
            assert path.resolve() == path
            key = f"{split}/{name}"
            source = eligible.pop(key)
            assert source["particion_propuesta"] == split and source["imagen_id_derivado"] == im["id"]
            payload = path.read_bytes()
            sha_image = digest(payload)
            assert sha_image == checksums[key] == source["sha256"]
            hashes.add(sha_image)
            with Image.open(io.BytesIO(payload)) as image:
                image.load()
                assert image.format == "JPEG" and image.size == (im["width"], im["height"])
            (cls,) = labels[im["id"]]
            assert source["clase"] == [CLASSES[cls - 1]]
            assert source["anotaciones"] == multiplicity[im["id"]]
            in_group = source["grupo_asignacion"] == "P-0004"
            if in_group:
                group_paths.add(key)
                group_counts[CLASSES[cls - 1]] += 1
            rows.append((path, cls - 1, im["id"], in_group))
        assert not seen.intersection(hashes)
        seen.update(hashes)
        assert group_paths == (set(group["integrantes_materializados"].values()) if split == "train" else set())
        by_split[split] = rows
        report["splits"][split] = {
            "images": image_count, "annotations": annotation_count, "coco_sha256": sha,
            "images_by_class": Counter(CLASSES[row[1]] for row in rows),
            "annotations_by_class": annotation_counts,
            "images_with_multiple_boxes": sum(n > 1 for n in multiplicity.values()),
        }
    assert not eligible
    assert group["imagenes"] == sum(group_counts.values()) == 1301
    assert group_counts == group["composicion_por_clase"]
    report["P-0004"] = {"train_images": 1301, "train_fraction": 1301 / 2505, "by_class": group_counts}
    return by_split, report


if __name__ == "__main__":
    _, report = verify()
    output = json.dumps(report, ensure_ascii=False, indent=2)
    (OUT / "verification.json").write_text(output + "\n", encoding="utf-8")
    print(output)

