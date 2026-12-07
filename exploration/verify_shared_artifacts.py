"""Verify the AN-INFRA-001 inventory, optionally running CPU inference."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "experiments" / "AN-INFRA-001.json"


def verify_files(index):
    failures = []
    for entry in index["artifacts"]:
        relative = entry["path"]
        path = ROOT / relative
        try:
            with path.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if checksum != entry["sha256"] or path.stat().st_size != entry["bytes"]:
                failures.append(f"{relative}: bytes or SHA-256 differ; run git lfs pull if this is a pointer")
        except OSError as error:
            failures.append(f"{relative}: {error.strerror}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Verified SHA-256 and size for {len(index['artifacts'])} artifacts.")


def smoke(index):
    import numpy as np
    import onnxruntime as ort

    test = index["synthetic_smoke"]
    input_data = np.fromfile(ROOT / test["tensor"], dtype="<f4").reshape(1, 3, 224, 224)
    reference = json.loads((ROOT / test["reference"]).read_text(encoding="utf-8"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    for entry in test["models"]:
        path = ROOT / entry["path"]
        expected = reference[entry["reference_key"]]["logits"]
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        actual = session.run(["logits"], {"image": input_data})[0][0]
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
        print(f"{entry['label']}: max absolute logit delta {np.max(np.abs(actual - expected)):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Also check the archived synthetic tensor on CPU")
    arguments = parser.parse_args()
    inventory = json.loads(INDEX.read_text(encoding="utf-8"))
    verify_files(inventory)
    if arguments.smoke:
        smoke(inventory)
