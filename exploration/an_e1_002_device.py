"""Run the synthetic CPU smoke benchmark on an ADB-authorized Xiaomi 11T Pro."""
import argparse
import json
import subprocess
import uuid

import numpy as np

from an_e1_002_pc import ATOL, OUTPUT, RTOL, percentiles, read, sha

MOBILE = OUTPUT / "mobile-prelim"
REMOTE_ROOT = "/data/local/tmp"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", required=True)
    parser.add_argument("--adb-port", default=5037, type=int)
    args = parser.parse_args()
    adb = MOBILE / "platform-tools" / "adb.exe"

    def call(*parts):
        proc = subprocess.run([str(adb), "-P", str(args.adb_port), "-s", args.serial, *parts],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        if proc.returncode:
            raise RuntimeError(proc.stderr.strip() or proc.stdout.strip())
        return proc.stdout.strip()

    props = {key: call("shell", "getprop", key) for key in (
        "ro.product.model", "ro.build.version.release", "ro.build.version.sdk",
        "ro.product.cpu.abilist", "ro.soc.model", "ro.product.device")}
    if props["ro.product.model"] not in {"2107113SG", "Xiaomi 11T Pro"} or props["ro.product.device"] != "vili" or "arm64-v8a" not in props["ro.product.cpu.abilist"].split(","):
        raise RuntimeError(f"Unexpected target: {props}")
    print(json.dumps(props), flush=True)
    prefix = f"{REMOTE_ROOT}/an-e1-002-{uuid.uuid4().hex[:10]}"
    out = MOBILE / prefix.rsplit("/", 1)[1]
    out.mkdir()
    runtime = MOBILE / "runtime"
    native = runtime / "aar" / "jni" / "arm64-v8a"
    fixtures = MOBILE / "smoke-fixtures"
    reference = read(fixtures / "reference.json")
    models = [
        next((MOBILE / "fp32").glob("*.ort")),
        OUTPUT / "pc-int8-classifier-01" / "mobilenetv3-small-int8-qdq.onnx",
    ]
    samples = sorted(fixtures.glob("synthetic-*.jpg"))
    files = [runtime / "runner.jar", *sorted(native.glob("*.so")), fixtures / "reference.f32", *samples]
    report = {"device": props, "os_meminfo": call("shell", "head", "-5", "/proc/meminfo"),
              "runtime": "ONNX Runtime Android 1.24.3, CPU, 2 intra-op threads, 1 inter-op thread",
              "scope": "preliminary smoke benchmark, synthetic JPEGs",
              "tolerance": {"atol": ATOL, "rtol": RTOL}, "models": {},
              "sha256": {file.name: sha(file.read_bytes()) for file in [*files, *models]}}
    staged = []

    def save():
        (out / "mobile-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def push(path):
        dest = f"{prefix}/{path.name}"
        staged.append(dest)
        call("push", str(path), dest)
        assert call("shell", "sha256sum", dest).split()[0] == report["sha256"][path.name]

    call("shell", "mkdir", prefix)
    try:
        for file in files:
            push(file)
        for model in models:
            expected = reference[model.name]
            assert report["sha256"][model.name] == expected["sha256"]
            push(model)
            measurements, full, pure = [], [], []
            report["models"][model.name] = measurements
            for repetition in range(1, 4):
                thermal = call("shell", "dumpsys", "thermalservice")
                (out / f"{model.suffix[1:]}-{repetition}-thermal-before.txt").write_text(thermal, encoding="utf-8")
                command = [f"LD_LIBRARY_PATH={prefix}", f"CLASSPATH={prefix}/runner.jar",
                           "app_process", "/system/bin", "AnMobileBench", prefix,
                           f"{prefix}/{model.name}", f"{prefix}/reference.f32",
                           *(f"{prefix}/{sample.name}" for sample in samples)]
                raw = call("shell", " ".join(command))
                (out / f"{model.suffix[1:]}-{repetition}.log").write_text(raw + "\n", encoding="utf-8")
                parsed = {line.split(",", 1)[0]: line.split(",", 1)[1]
                          for line in raw.splitlines() if "," in line and not line.startswith("sample,")}
                tensor_logits = json.loads(parsed["reference_tensor_logits"])
                jpeg_logits = json.loads(parsed["jpeg_logits"])
                startup, first, top1, idle, early_peak = parsed["startup"].split(",")
                _, peak = parsed["memory_kib"].split(",")
                values = [line.split(",") for line in raw.splitlines() if line.startswith("sample,")]
                assert len(values) == 200
                full_run, pure_run = ([float(row[index]) for row in values] for index in (2, 3))
                full.extend(full_run)
                pure.extend(pure_run)
                close = bool(np.allclose(tensor_logits, expected["logits"], atol=ATOL, rtol=RTOL))
                measurements.append({
                    "repetition": repetition, "logit_parity": close,
                    "pc_reference_logits": expected["logits"], "device_reference_tensor_logits": tensor_logits,
                    "device_jpeg_logits": jpeg_logits, "first_jpeg_top1": int(top1),
                    "max_reference_logit_delta": float(np.max(np.abs(np.subtract(tensor_logits, expected["logits"])))),
                    "max_jpeg_logit_delta_vs_pc": float(np.max(np.abs(np.subtract(jpeg_logits, expected["logits"])))),
                    "initialization_ms": float(startup), "cold_jpeg_ms": float(first),
                    "idle_rss_kib": int(idle), "early_peak_rss_kib": int(early_peak),
                    "peak_rss_kib": int(peak), "peak_minus_idle_kib": int(peak) - int(idle),
                    "end_to_end_ms": percentiles(full_run), "inference_ms": percentiles(pure_run),
                })
                save()
                thermal = call("shell", "dumpsys", "thermalservice")
                (out / f"{model.suffix[1:]}-{repetition}-thermal-after.txt").write_text(thermal, encoding="utf-8")
                if not close:
                    raise RuntimeError("Numerical smoke check failed; further measurements stopped")
            report["models"][model.name] = {"repetitions": measurements,
                                            "end_to_end_ms": percentiles(full),
                                            "inference_ms": percentiles(pure)}
            save()
    finally:
        for dest in reversed(staged):
            call("shell", "rm", "-f", dest)
        call("shell", "rmdir", prefix)
    print(out, flush=True)


if __name__ == "__main__":
    main()


