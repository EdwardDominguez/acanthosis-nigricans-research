"""Paired G4 validation and benchmark on the designated Android CPU."""
import argparse
import csv
import hashlib
import io
import json
import subprocess
import uuid
import zipfile
from collections import Counter

import numpy as np
from PIL import Image

from an_e1_002_pc import BASE, OUTPUT, percentiles, read, session, sha
from train_an_e1_001 import summary
from verify_an_e1_001 import CLASSES, ROOT, verify

MOBILE = OUTPUT / "mobile-prelim"
SIZE = (224, 224)


def save(path, item):
    path.write_text(json.dumps(item, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", required=True)
    parser.add_argument("--adb-port", default=5038, type=int)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not args.run.replace("-", "").isalnum():
        parser.error("use an alphanumeric run name with optional hyphens")
    run = OUTPUT / args.run
    run.mkdir()

    def adb(*params):
        result = subprocess.run([str(MOBILE / "platform-tools/adb.exe"), "-P", str(args.adb_port),
                                 "-s", args.serial, *params], capture_output=True, encoding="utf-8",
                                errors="replace", timeout=600)
        if result.returncode:
            (run / "adb-error.log").write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
            raise RuntimeError(result.stderr.strip() or result.stdout[-3000:])
        return result.stdout.strip()

    props = {key: adb("shell", "getprop", key) for key in
             ("ro.product.device", "ro.product.model", "ro.build.version.release", "ro.build.version.sdk",
              "ro.soc.model", "ro.product.cpu.abilist", "ro.build.fingerprint")}
    assert props["ro.product.device"] == "vili" and "arm64-v8a" in props["ro.product.cpu.abilist"]
    frozen = read(BASE / "baseline-lock.json")
    for file, metadata in frozen["files"].items():
        assert sha((ROOT / file).read_bytes()) == metadata["sha256"]
    rows, integrity = verify()
    assert integrity == read(BASE / "run-02/verification.json")
    valid = rows["valid"]
    by_id = {i: (path, label, group) for path, label, i, group in valid}
    with (BASE / "run-02/valid_predictions.csv").open(encoding="utf-8", newline="") as stream:
        reference = {int(row["coco_image_id"]): row for row in csv.DictReader(stream)}
    assert set(reference) == set(by_id) and len(reference) == 313

    runtime = MOBILE / "runtime"
    libs = sorted((runtime / "aar/jni/arm64-v8a").glob("*.so"))
    runner = runtime / "validation-runner.jar"
    models = {
        "fp32": next((MOBILE / "fp32").glob("*.ort")),
        "mixed": OUTPUT / "pc-int8-classifier-01/mobilenetv3-small-int8-qdq.onnx",
    }
    fixtures = read(MOBILE / "smoke-fixtures/reference.json")
    assert all(sha(path.read_bytes()) == fixtures[path.name]["sha256"] for path in models.values())
    with zipfile.ZipFile(run / "valid-jpeg.zip", "w") as bundle:
        for path, _, i, _ in valid:
            bundle.write(path, f"{i}.jpg")

    remote = f"/data/local/tmp/an-e1-002-valid-{uuid.uuid4().hex[:10]}"
    archive = run / "valid-jpeg.zip"
    sources = [runner, *libs, archive, *models.values()]
    report = {
        "device": props, "meminfo": adb("shell", "head", "-5", "/proc/meminfo"),
        "runtime": "ONNX Runtime Android 1.24.3 CPU, intra-op 2, inter-op 1",
        "pipeline": "android-pillow13-bilinear-v2, BitmapFactory RGB, no EXIF transform, fixed-point separable bilinear",
        "validation_coco_sha256": integrity["splits"]["valid"]["coco_sha256"],
        "benchmark": {"repetitions": 3, "warmup": 30, "measurements": 200,
                      "input_ids": [row[2] for row in valid[:200]],
                      "memory_definition": "max VmHWM minus pre-session VmRSS in each fresh process"},
        "source_sha256": {name: sha((ROOT/"exploration"/name).read_bytes()) for name in
                          ("AnMobileValidation.java", "an_e1_002_android_close.py")},
        "sha256": {p.name: sha(p.read_bytes()) for p in sources}, "models": {},
    }
    staged = []

    def push(path):
        dest = f"{remote}/{path.name}"
        staged.append(dest)
        adb("push", str(path), dest)
        assert adb("shell", "sha256sum", dest).split()[0] == report["sha256"][path.name]

    def execute(*args):
        return adb("shell", " ".join([f"LD_LIBRARY_PATH={remote}", f"CLASSPATH={remote}/validation-runner.jar",
                                      "app_process", "/system/bin", "AnMobileValidation", *args]))

    adb("shell", "mkdir", remote)
    try:
        for path in sources:
            push(path)
        stage_remote = f"{remote}/stages.zip"
        staged.append(stage_remote)
        print("Auditing all Android JPEGs", flush=True)
        audit = execute("audit", "-", f"{remote}/{archive.name}", stage_remote)
        (run / "dimensions.log").write_text(audit + "\n", encoding="utf-8")
        adb("pull", stage_remote, str(run / "stages.zip"))
        dims = {int(name[:-4]): (int(w), int(h))
                for _, name, w, h in (line.split(",") for line in audit.splitlines() if line.startswith("dimensions,"))}
        assert set(dims) == set(by_id)

        stats = Counter()
        totals = Counter()
        maxima = Counter()
        orientation = Counter()
        profiles = Counter()
        sampled = {}
        pc_fixed = {}
        norm = read(BASE / "run-02/config.json")["normalization"]
        mean, std = (np.asarray(norm[k], dtype=np.float32).reshape(3, 1, 1) for k in ("mean", "std"))

        def tensor(rgb):
            data = np.array(rgb.transpose(2, 0, 1), dtype=np.float32, order="C")
            return ((data / np.float32(255) - mean) / std)[None]

        def measure(key, a, b):
            delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
            maxima[key] = max(maxima[key], int(delta.max()))
            totals[key] += int(delta.sum())
            stats[key] += int(np.count_nonzero(delta))
            return int(delta.max())

        with zipfile.ZipFile(run / "stages.zip") as stages, (run / "preprocessing.csv").open(
                "w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "width", "height", "exif_orientation", "icc_profile", "decoded_rgb_exact",
                             "bitmap_resize_max_delta", "corrected_resize_max_delta"])
            names = set(stages.namelist())
            for path, _, i, _ in valid:
                name = f"{i}.jpg"
                with Image.open(io.BytesIO(path.read_bytes())) as source:
                    exif = source.getexif().get(274, 1)
                    has_icc = bool(source.info.get("icc_profile"))
                    pillow = source.convert("RGB")
                orientation[exif] += 1
                profiles[str(has_icc)] += 1
                assert pillow.size == dims[i]
                decoded_exact = hashlib.sha256(pillow.tobytes()).digest() == stages.read(name + ".decoded.sha256")
                stats["decoded_exact_images"] += decoded_exact
                old = np.frombuffer(stages.read(name + ".bitmap"), dtype=np.uint8).reshape(224, 224, 3)
                new = np.frombuffer(stages.read(name + ".resized"), dtype=np.uint8).reshape(224, 224, 3)
                ref = np.array(pillow.resize(SIZE, Image.Resampling.BILINEAR))
                old_max = measure("previous_bitmap_vs_pillow", old, ref)
                new_max = measure("corrected_vs_pillow", new, ref)
                stats["corrected_exact_images"] += new_max == 0
                stats["previous_exact_images"] += old_max == 0
                pc_fixed[i] = tensor(new)
                device_tensor_sha = stages.read(name + ".tensor.sha256")
                stats["normalization_exact_images"] += hashlib.sha256(pc_fixed[i].astype("<f4").tobytes()).digest() == device_tensor_sha
                stats["full_tensor_exact_images"] += hashlib.sha256(tensor(ref).astype("<f4").tobytes()).digest() == device_tensor_sha
                if name + ".decoded" in names:
                    decoded = np.frombuffer(stages.read(name + ".decoded"), dtype=np.uint8).reshape(
                        dims[i][1], dims[i][0], 3)
                    android_tensor = np.frombuffer(stages.read(name + ".tensor"), dtype="<f4").reshape(1, 3, 224, 224)
                    sampled[i] = {
                        "decoded_rgb_max_delta": measure("decoded_sample", decoded, np.asarray(pillow)),
                        "resize_with_same_android_decode_max_delta": measure(
                            "resize_only_sample", new, np.asarray(Image.fromarray(decoded).resize(SIZE, Image.Resampling.BILINEAR))),
                        "normalization_max_delta_same_pixels": float(np.abs(android_tensor - tensor(new)).max()),
                    }
                writer.writerow([i, *dims[i], exif, has_icc, decoded_exact, old_max, new_max])

        (run / "stages.zip").unlink()
        report["preprocessing"] = {
            "counts": stats, "max_abs_rgb": maxima, "sum_abs_rgb": totals,
            "mean_abs_rgb": {k: totals[k] / (313 * 224 * 224 * 3)
                             for k in ("previous_bitmap_vs_pillow", "corrected_vs_pillow")},
            "exif_orientation": orientation, "icc_profile": profiles, "stage_samples": sampled,
        }
        save(run / "report.json", report)

        for key, model in models.items():
            print(f"Running Android {key}", flush=True)
            model_path = f"{remote}/{model.name}"
            raw = execute(remote, model_path, f"{remote}/{archive.name}", "validation")
            (run / f"{key}-validation.log").write_text(raw + "\n", encoding="utf-8")
            predictions, pairs, seen = [], [], set()
            pc = session(model)
            max_logit = 0.0
            over = 0
            pc_changes = 0
            transition = Counter()
            an = Counter()
            for line in raw.splitlines():
                if not line.startswith("prediction,"):
                    continue
                _, name, index, *logits = line.split(",")
                i = int(name[:-4])
                assert i not in seen
                seen.add(i)
                _, actual, group = by_id[i]
                old = reference[i]["predicted"]
                assert reference[i]["actual"] == CLASSES[actual]
                predicted = int(index)
                new = CLASSES[predicted]
                android = np.asarray(logits, dtype=np.float32)
                assert np.isfinite(android).all() and predicted == int(android.argmax())
                expected = pc.run(["logits"], {"image": pc_fixed[i]})[0][0]
                delta = float(np.abs(expected - android).max())
                max_logit = max(max_logit, delta)
                over += not np.allclose(expected, android, atol=1e-4, rtol=1e-4)
                pc_changes += predicted != int(expected.argmax())
                before, after = old == CLASSES[actual], new == CLASSES[actual]
                state = f"{'correct' if before else 'wrong'}_to_{'correct' if after else 'wrong'}"
                transition[state] += 1
                if actual == 0:
                    an[state] += 1
                probs = np.exp(android - android.max())
                probs /= probs.sum()
                predictions.append((i, actual, predicted, float(probs[predicted]), group))
                pairs.append([i, CLASSES[actual], old, new, state, delta, *map(float, probs)])
            assert seen == set(by_id)
            changed = [row for row in pairs if row[2] != row[3]]
            for suffix, data in (("paired", pairs), ("changed", changed)):
                with (run / f"{key}-{suffix}.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["id", "actual", "frozen", "android", "transition", "same_tensor_logit_delta", *CLASSES])
                    writer.writerows(data)
            metrics = summary(predictions)
            an_correct = metrics["confusion_true_rows_predicted_columns"][0][0]
            result = {"validation": metrics, "changed_predictions": len(changed), "paired_outcomes": transition,
                      "an_correct": an_correct, "an_outcomes": an, "max_same_android_tensor_logit_delta": max_logit,
                      "same_tensor_top1_mismatches": pc_changes, "same_tensor_outside_tolerance": over,
                      "artifact_bytes": model.stat().st_size, "repetitions": []}
            report["models"][key] = result
            save(run / "report.json", report)
            assert pc_changes == 0, "Android and PC disagree on the same corrected tensor"
            full, pure = [], []
            for repetition in range(1, 4):
                stem = run / f"{key}-{repetition}"
                stem.with_suffix(".thermal-before").write_text(adb("shell", "dumpsys", "thermalservice"), encoding="utf-8")
                raw = execute(remote, model_path, f"{remote}/{archive.name}", "benchmark")
                stem.with_suffix(".log").write_text(raw + "\n", encoding="utf-8")
                stem.with_suffix(".thermal-after").write_text(adb("shell", "dumpsys", "thermalservice"), encoding="utf-8")
                lines = [line.split(",") for line in raw.splitlines() if line.startswith(("initialization,", "cold,", "sample,", "memory,"))]
                samples = [line for line in lines if line[0] == "sample"]
                assert len(samples) == 200
                full_run = [float(line[2]) for line in samples]
                pure_run = [float(line[3]) for line in samples]
                init = next(float(line[1]) for line in lines if line[0] == "initialization")
                cold = next(float(line[1]) for line in lines if line[0] == "cold")
                idle, peak = next(map(int, line[1:]) for line in lines if line[0] == "memory")
                full.extend(full_run)
                pure.extend(pure_run)
                result["repetitions"].append({"init_ms": init, "cold_ms": cold, "idle_rss_kib": idle,
                                              "peak_rss_kib": peak, "peak_minus_idle_kib": peak-idle,
                                              "end_to_end_ms": percentiles(full_run), "pure_ms": percentiles(pure_run)})
            result.update({"end_to_end_ms": percentiles(full), "pure_ms": percentiles(pure),
                           "max_init_ms": max(r["init_ms"] for r in result["repetitions"]),
                           "max_incremental_rss_kib": max(r["peak_minus_idle_kib"] for r in result["repetitions"])})
            result["passes"] = {
                "macro_f1": metrics["macro_f1"] >= 0.8943, "an_correct": an_correct >= 64,
                "p50": result["end_to_end_ms"]["p50"] <= 500, "p95": result["end_to_end_ms"]["p95"] <= 1000,
                "size": model.stat().st_size <= 10 * 2**20, "rss": result["max_incremental_rss_kib"] <= 250 * 1024,
                "initialization": result["max_init_ms"] <= 3000,
            }
            save(run / "report.json", report)
        print(run, flush=True)
    finally:
        for path in reversed(staged):
            adb("shell", "rm", "-f", path)
        adb("shell", "rmdir", remote)
        archive.unlink()


if __name__ == "__main__":
    main()


