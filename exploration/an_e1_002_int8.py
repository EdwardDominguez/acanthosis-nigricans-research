"""Prepare one static INT8 CPU candidate from the verified ONNX FP32 control."""
import argparse
import csv
import json
import platform
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from an_e1_002_pc import BASE, OUTPUT, benchmark, preprocess, read, session, sha
from train_an_e1_001 import summary
from verify_an_e1_001 import CLASSES, ROOT, verify

SEED = 42
PER_STRATUM = 32
OPS = ["Conv", "Gemm", "MatMul"]


class CalibrationInputs(CalibrationDataReader):
    def __init__(self, paths, prepare):
        self.paths = iter(paths)
        self.prepare = prepare

    def get_next(self):
        path = next(self.paths, None)
        if path is None:
            return None
        return {"image": self.prepare(path.read_bytes())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--classifier-only", action="store_true")
    args = parser.parse_args()
    ops = ["Gemm", "MatMul"] if args.classifier_only else OPS
    if Path(args.run).name != args.run or args.run in ("", ".", ".."):
        parser.error("provide a new directory name")
    run = OUTPUT / args.run
    run.mkdir()

    lock = read(BASE / "baseline-lock.json")
    for filename, metadata in lock["files"].items():
        assert sha((ROOT / filename).read_bytes()) == metadata["sha256"]
    control = OUTPUT / "pc-fp32-01"
    fp32 = control / "mobilenetv3-small-fp32.onnx"
    fp32_report = read(control / "report.json")
    assert sha(fp32.read_bytes()) == fp32_report["sha256"][fp32.name]
    assert fp32_report["baseline_weights_sha256"] == lock["files"][
        "experiments/AN-E1-001/run-02/best.pth"]["sha256"]
    rows, integrity = verify()
    assert integrity == read(BASE / "run-02" / "verification.json")
    norm = read(BASE / "run-02" / "config.json")["normalization"]
    mean = np.array(norm["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.array(norm["std"], dtype=np.float32).reshape(3, 1, 1)

    def prepare(jpeg):
        return preprocess(jpeg, mean, std)

    strata = defaultdict(list)
    for row in rows["train"]:
        strata[row[1], row[3]].append(row)
    rng = random.Random(SEED)
    selected = [row for key in sorted(strata)
                for row in rng.sample(sorted(strata[key], key=lambda row: row[2]), PER_STRATUM)]
    with (run / "calibration.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["train_coco_image_id", "class", "P-0004"])
        writer.writerows((i, CLASSES[label], group) for _, label, i, group in selected)

    prepared = run / "fp32-shaped.onnx"
    quant_pre_process(str(fp32), str(prepared), skip_optimization=True)
    candidate = run / "mobilenetv3-small-int8-qdq.onnx"
    quantize_static(
        onnx.load_model_from_string(prepared.read_bytes()), candidate, CalibrationInputs([row[0] for row in selected], prepare),
        quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=ops, calibration_providers=["CPUExecutionProvider"],
    )
    onnx.checker.check_model(str(candidate), full_check=True)
    runtime = session(candidate)
    with (BASE / "run-02" / "valid_predictions.csv").open(encoding="utf-8", newline="") as stream:
        reference = {int(row["coco_image_id"]): row for row in csv.DictReader(stream)}
    pairs, predictions, samples = [], [], []
    transitions = Counter()
    an_transitions = Counter()
    for path, label, image_id, group in rows["valid"]:
        jpeg = path.read_bytes()
        samples.append(jpeg)
        logits = runtime.run(["logits"], {"image": prepare(jpeg)})[0][0]
        assert logits.shape == (4,) and np.isfinite(logits).all()
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        predicted = int(probabilities.argmax())
        original = reference.pop(image_id)
        assert original["actual"] == CLASSES[label]
        old, new = original["predicted"], CLASSES[predicted]
        pairs.append([image_id, CLASSES[label], old, new, *map(float, probabilities)])
        predictions.append((image_id, label, predicted, float(probabilities[predicted]), group))
        if old != new:
            transitions[f"{old} -> {new}"] += 1
        if label == 0:
            an_transitions[f"{'correct' if old == CLASSES[0] else 'wrong'}_to_"
                           f"{'correct' if new == CLASSES[0] else 'wrong'}"] += 1
    assert not reference and len(pairs) == 313 and sum(an_transitions.values()) == 78
    for name, entries in (("paired.csv", pairs), ("changed.csv", [row for row in pairs if row[2] != row[3]])):
        with (run / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["coco_image_id", "actual", "frozen_cuda", "int8_cpu", *CLASSES])
            writer.writerows(entries)

    validation = summary(predictions)
    an_correct = validation["confusion_true_rows_predicted_columns"][0][0]
    bench_fp32 = benchmark(fp32, samples, prepare)
    bench_int8 = benchmark(candidate, samples, prepare)
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (run / "environment.txt").write_text(freeze, encoding="utf-8")
    files = [candidate, prepared, run / "environment.txt", run / "calibration.csv",
             run / "paired.csv", run / "changed.csv", Path(__file__), Path(__file__).with_name("an_e1_002_pc.py")]
    result = {
        "scope": "preliminary PC CPU", "platform": platform.platform(), "cpu": platform.processor(),
        "provider": runtime.get_providers(), "onnxruntime": ort.__version__,
        "sha256": {path.name: sha(path.read_bytes()) for path in files},
        "fp32_sha256": sha(fp32.read_bytes()),
        "frozen_weights_sha256": fp32_report["baseline_weights_sha256"],
        "coco_sha256": {split: item["coco_sha256"] for split, item in integrity["splits"].items()},
        "calibration": {"partition": "train", "seed": SEED, "per_class_per_group": PER_STRATUM,
                        "images": len(selected), "P-0004": sum(row[3] for row in selected),
                        "method": "MinMax", "format": "QDQ signed INT8",
                        "per_channel_weights": True, "quantized_op_types": ops},
        "bytes": {"fp32": fp32.stat().st_size, "int8": candidate.stat().st_size},
        "validation": validation, "an_correct": an_correct, "an_errors": 78 - an_correct,
        "an_paired": an_transitions, "changed_predictions": sum(transitions.values()),
        "transitions": transitions, "input": [1, 3, 224, 224], "normalization": norm,
        "criteria": {"macro_f1": validation["macro_f1"] >= 0.8943,
                     "an_correct": an_correct >= 64, "paired_coverage": len(pairs) == 313},
        "benchmarks": {"fp32": bench_fp32, "int8": bench_int8},
        "benchmark_settings": {**fp32_report["benchmark_settings"], "memory": "not measured",
                               "thermal_conditions": "not instrumented", "intra_threads": 2, "inter_threads": 1},
    }
    (run / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "benchmarks"}, indent=2))


if __name__ == "__main__":
    main()



