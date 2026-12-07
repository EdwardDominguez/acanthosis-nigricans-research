"""Export the frozen reference and measure an ONNX FP32 control on Windows CPU."""
import argparse
import csv
import hashlib
import io
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchvision
from PIL import Image, __version__ as pillow
from torch import nn
from torchvision import transforms

from train_an_e1_001 import summary
from verify_an_e1_001 import CLASSES, ROOT, verify

BASE = ROOT / "experiments" / "AN-E1-001"
OUTPUT = ROOT / "experiments" / "AN-E1-002"
THREADS = 2
WARMUP = 30
MEASUREMENTS = 200
REPETITIONS = 3
ATOL, RTOL = 1e-4, 1e-4


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def timed(function, *args):
    start = time.perf_counter_ns()
    output = function(*args)
    return output, (time.perf_counter_ns() - start) / 1e6


def preprocess(jpeg, mean, std):
    with Image.open(io.BytesIO(jpeg)) as image:
        pixels = np.asarray(image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
    channels = np.ascontiguousarray(pixels.transpose(2, 0, 1), dtype=np.float32)
    channels /= np.float32(255)
    channels -= mean
    channels /= std
    return channels[None]


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def percentiles(values):
    ordered = sorted(values)
    return {f"p{p}": ordered[math.ceil(p / 100 * len(ordered)) - 1] for p in (50, 95)}


def benchmark(path, samples, prepare):
    runs = []
    all_full, all_pure = [], []
    for _ in range(REPETITIONS):
        runtime, startup = timed(session, path)

        def infer(tensor):
            return runtime.run(["logits"], {"image": tensor})[0]

        def predict(jpeg):
            return int(infer(prepare(jpeg)).argmax())

        _, first = timed(predict, samples[0])
        for jpeg in samples[:WARMUP]:
            predict(jpeg)
        full, pure = [], []
        for jpeg in samples[:MEASUREMENTS]:
            _, elapsed = timed(predict, jpeg)
            full.append(elapsed)
            _, elapsed = timed(infer, prepare(jpeg))
            pure.append(elapsed)
        all_full.extend(full)
        all_pure.extend(pure)
        runs.append({"session_init_ms": startup, "first_prediction_ms": first,
                     "end_to_end_ms": percentiles(full), "inference_ms": percentiles(pure),
                     "end_to_end_raw_ms": full, "inference_raw_ms": pure})
    return {"repetitions": runs, "end_to_end_ms": percentiles(all_full),
            "inference_ms": percentiles(all_pure)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="New directory name under experiments/AN-E1-002")
    args = parser.parse_args()
    if Path(args.run).name != args.run or args.run in ("", ".", ".."):
        parser.error("provide a simple directory name")
    run = OUTPUT / args.run
    run.mkdir()
    frozen = read(BASE / "baseline-lock.json")
    for name, metadata in frozen["files"].items():
        path = ROOT / name
        assert sha(path.read_bytes()) == metadata["sha256"] and path.stat().st_size == metadata["bytes"]
    cfg = read(BASE / "run-02" / "config.json")
    assert cfg["input"] == [224, 224] and cfg["classes"] == CLASSES
    norm = cfg["normalization"]
    mean = np.array(norm["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.array(norm["std"], dtype=np.float32).reshape(3, 1, 1)

    def prepare(jpeg):
        return preprocess(jpeg, mean, std)

    official_transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(norm["mean"], norm["std"]),
    ])
    rows, integrity = verify()
    assert integrity == read(BASE / "run-02" / "verification.json")
    with (BASE / "run-02" / "valid_predictions.csv").open(encoding="utf-8", newline="") as stream:
        baseline = {int(row["coco_image_id"]): row for row in csv.DictReader(stream)}
    torch.set_num_threads(THREADS)
    model = torchvision.models.mobilenet_v3_small(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 4)
    model.load_state_dict(torch.load(BASE / "run-02" / "best.pth", map_location="cpu", weights_only=True))
    model.eval()
    export = run / "mobilenetv3-small-fp32.onnx"
    torch.onnx.export(model, torch.zeros(1, 3, 224, 224), export,
                      input_names=["image"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(str(export), full_check=True)
    runtime = session(export)

    paired = []
    predictions = []
    changed = []
    samples = []
    max_tensor_error = 0.0
    max_logit_error = 0.0
    for path, label, image_id, group in rows["valid"]:
        jpeg = path.read_bytes()
        samples.append(jpeg)
        tensor = prepare(jpeg)
        with Image.open(io.BytesIO(jpeg)) as image:
            original = official_transform(image.convert("RGB")).numpy()[None]
        max_tensor_error = max(max_tensor_error, float(np.abs(original - tensor).max()))
        np.testing.assert_array_equal(tensor, original)
        expected = model(torch.from_numpy(original)).numpy()
        observed = runtime.run(["logits"], {"image": tensor})[0]
        assert np.isfinite(observed).all()
        max_logit_error = max(max_logit_error, float(np.abs(expected - observed).max()))
        np.testing.assert_allclose(observed, expected, atol=ATOL, rtol=RTOL)
        probs = np.exp(observed[0] - observed.max())
        probs /= probs.sum()
        predicted = int(probs.argmax())
        reference = baseline.pop(image_id)
        assert reference["actual"] == CLASSES[label]
        original_label = reference["predicted"]
        predictions.append((image_id, label, predicted, float(probs[predicted]), group))
        record = [image_id, CLASSES[label], original_label, CLASSES[int(expected.argmax())],
                  CLASSES[predicted], *map(float, probs)]
        paired.append(record)
        if original_label != CLASSES[predicted]:
            changed.append(record)
    assert not baseline and len(paired) == 313

    header = ["coco_image_id", "actual", "frozen_cuda", "pytorch_cpu", "onnx_cpu", *CLASSES]
    for name, records in (("paired.csv", paired), ("changed.csv", changed)):
        with (run / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(records)
    results = summary(predictions)
    an_support, an_correct = results["by_class"][CLASSES[0]]["support"], results[
        "confusion_true_rows_predicted_columns"][0][0]
    assert an_support == 78
    environment = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (run / "environment.txt").write_text(environment, encoding="utf-8")
    report = {
        "scope": "preliminary PC CPU control", "platform": platform.platform(),
        "cpu": platform.processor(), "python": platform.python_version(), "pillow": pillow,
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "onnx": onnx.__version__, "onnxruntime": ort.__version__,
        "providers": runtime.get_providers(), "intra_threads": THREADS, "inter_threads": 1,
        "input": [1, 3, 224, 224], "normalization": norm, "opset": 17,
        "sha256": {path.name: sha(path.read_bytes()) for path in
                   (export, Path(__file__), run / "paired.csv", run / "changed.csv", run / "environment.txt")},
        "baseline_weights_sha256": frozen["files"]["experiments/AN-E1-001/run-02/best.pth"]["sha256"],
        "valid_coco_sha256": integrity["splits"]["valid"]["coco_sha256"],
        "export_bytes": export.stat().st_size, "max_preprocessing_abs_error": max_tensor_error,
        "max_pytorch_cpu_onnx_logit_abs_error": max_logit_error,
        "logit_tolerance": {"atol": ATOL, "rtol": RTOL}, "changes_vs_frozen_cuda": len(changed),
        "pytorch_cpu_top1_mismatches": sum(row[3] != row[4] for row in paired),
        "technical_criteria": {"macro_f1": results["macro_f1"] >= 0.8943,
                               "an_correct": an_correct >= 64, "coverage": len(paired) == 313},
        "an_correct": an_correct, "an_errors": an_support - an_correct, "valid": results,
        "benchmark": benchmark(export, samples, prepare),
        "benchmark_settings": {"warmup": WARMUP, "measurements": MEASUREMENTS,
                               "repetitions": REPETITIONS, "sample_ids": [row[0] for row in paired[:MEASUREMENTS]],
                               "memory": "not measured", "thermal_conditions": "not instrumented",
                               "startup": "new sessions within the same Python process"},
    }
    (run / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "benchmark"}, indent=2))


if __name__ == "__main__":
    main()

