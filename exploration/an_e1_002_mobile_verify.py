"""Verify Android-targeted ORT exports against their ONNX controls on PC."""
import csv
import json
import platform

import numpy as np
import onnxruntime as ort

from an_e1_002_pc import ATOL, BASE, OUTPUT, RTOL, preprocess, read, session, sha
from train_an_e1_001 import summary
from verify_an_e1_001 import CLASSES, ROOT, verify

MOBILE = OUTPUT / "mobile-prelim"
VARIANTS = {
    "fp32": ("pc-fp32-01", "mobilenetv3-small-fp32"),
    "mixed": ("pc-int8-classifier-01", "mobilenetv3-small-int8-qdq"),
}


def main():
    for name, metadata in read(BASE / "baseline-lock.json")["files"].items():
        assert sha((ROOT / name).read_bytes()) == metadata["sha256"]
    rows, integrity = verify()
    assert integrity == read(BASE / "run-02" / "verification.json")
    norm = read(BASE / "run-02" / "config.json")["normalization"]
    mean, std = (np.array(norm[k], dtype=np.float32).reshape(3, 1, 1) for k in ("mean", "std"))
    with (BASE / "run-02" / "valid_predictions.csv").open(encoding="utf-8", newline="") as stream:
        reference = {int(row["coco_image_id"]): row for row in csv.DictReader(stream)}
    results = {}
    for variant, (run_name, stem) in VARIANTS.items():
        desktop = OUTPUT / run_name
        source = desktop / f"{stem}.onnx"
        assert sha(source.read_bytes()) == read(desktop / "report.json")["sha256"][source.name]
        mobile = MOBILE / variant / f"{stem}.with_runtime_opt.ort"
        operators = MOBILE / variant / f"{stem}.required_operators.with_runtime_opt.config"
        expected, converted = session(source), session(mobile)
        max_delta = 0.0
        outside_tolerance = 0
        pairs, predictions = [], []
        for path, label, image_id, group in rows["valid"]:
            tensor = preprocess(path.read_bytes(), mean, std)
            logits_source, logits_mobile = (rt.run(["logits"], {"image": tensor})[0][0]
                                            for rt in (expected, converted))
            assert np.isfinite(logits_mobile).all()
            outside_tolerance += int(not np.allclose(logits_mobile, logits_source, atol=ATOL, rtol=RTOL))
            max_delta = max(max_delta, float(np.abs(logits_mobile - logits_source).max()))
            baseline = reference[image_id]
            assert baseline["actual"] == CLASSES[label]
            probs = np.exp(logits_mobile - logits_mobile.max())
            probs /= probs.sum()
            predicted = int(probs.argmax())
            pairs.append([image_id, CLASSES[label], baseline["predicted"],
                          CLASSES[int(logits_source.argmax())], CLASSES[predicted], *map(float, probs)])
            predictions.append((image_id, label, predicted, float(probs[predicted]), group))
        matrix = summary(predictions)
        changed = [p for p in pairs if p[2] != p[4]]
        files = [mobile, operators]
        for name, records in (("paired.csv", pairs), ("changed.csv", changed)):
            path = MOBILE / variant / name
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["coco_image_id", "actual", "frozen_cuda", "onnx_pc", "ort_pc", *CLASSES])
                writer.writerows(records)
            files.append(path)
        an_correct = matrix["confusion_true_rows_predicted_columns"][0][0]
        results[variant] = {
            "source_onnx_sha256": sha(source.read_bytes()),
            "files": {p.name: {"sha256": sha(p.read_bytes()), "bytes": p.stat().st_size} for p in files},
            "max_abs_logit_delta": max_delta, "images_outside_logit_tolerance": outside_tolerance, "validation": matrix,
            "changed_vs_frozen": len(changed),
            "changed_vs_onnx": sum(p[3] != p[4] for p in pairs),
            "an_correct": an_correct,
            "criteria": {"logit_consistency": outside_tolerance == 0, "macro_f1": matrix["macro_f1"] >= 0.8943,
                         "an_correct": an_correct >= 64, "coverage": len(pairs) == 313},
        }
    report = {
        "scope": "Android-targeted files, verification performed on PC only",
        "platform": platform.platform(), "ort": ort.__version__, "provider": "CPUExecutionProvider",
        "target_platform": "arm", "optimization_style": "Runtime",
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "script_sha256": sha((ROOT / "exploration" / "an_e1_002_mobile_verify.py").read_bytes()),
        "valid_coco_sha256": integrity["splits"]["valid"]["coco_sha256"], "variants": results,
    }
    (MOBILE / "conversion-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for key, result in results.items():
        print(key, result["criteria"], "AN", result["an_correct"], "changed", result["changed_vs_frozen"],
              "max_logit_delta", result["max_abs_logit_delta"], result["files"])


if __name__ == "__main__":
    main()

