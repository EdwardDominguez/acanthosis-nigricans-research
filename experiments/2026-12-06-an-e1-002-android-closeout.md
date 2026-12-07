# AN-E1-002 · Android–PC equivalence closeout

## Decision

Use **mixed INT8/FP32 ONNX with Android v2 preprocessing** for the first experimental release. Both artifacts met validation criteria and budgets on the Xiaomi device tested. The mixed model retained all 313 predictions, and its logits matched those of the same ONNX model on PC. It is 29.6% smaller than FP32 ORT, with similar latency and a maximum RSS increase 4.37 MiB higher. Retain FP32 ORT as the reference and fallback.

## JPEG-to-tensor audit

The Android decoder produced RGB bytes identical to Pillow for 313/313 images. Dimensions and channels matched. All 313 had effective EXIF orientation 1 and no embedded ICC profile. The reference pipeline without EXIF transposition was retained. Other orientations and profiles remain outside this check.

| Stage | Finding on the 313 images |
|---|---|
| Prior bilinear Bitmap vs. Pillow | 0 exact resized images. Mean error was 1.369717 and maximum error was 114 RGB levels out of 255. |
| Android v1 with separable bilinear filter | 280 exact resized images. The other 33 differed by at most 1 level. |
| Android v2 with Pillow 13 pass order | 313 exact resized images and zero RGB error. |
| Conversion and normalization | 313 SHA-256-identical RGB NCHW FP32 tensors with division by 255 and AN-E1-001 normalization. |

The v2 correction widens bilinear support during downsampling, reproduces per-axis coefficients and fixed-point rounding, and processes the vertical axis first when positive height reduction is more than twice the width reduction. This explained all 33 residual differences in v1. Pillow, the checkpoint, and the frozen reference were retained. [Pillow 13.0.0 resize implementation](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/Resample.c#L819-L825)

## Paired validation on Xiaomi

| Variant | Macro F1 | Accuracy | AN recall | AN errors | New / corrected errors | Class changes |
|---|---:|---:|---:|---:|---:|---:|
| FP32 ORT | 91.43% | 91.37% | 84.62% (66/78) | 12 | 0 / 0 | 0 |
| Mixed INT8/FP32 ONNX | 91.43% | 91.37% | 84.62% (66/78) | 12 | 0 / 0 | 0 |

Confusion matrix in AN, CRP, Healthy, TFFD order. Rows are reference labels, and columns are predicted labels.

| Variant / Reference class | AN | CRP | Healthy | TFFD |
|---|---:|---:|---:|---:|
| FP32 ORT · AN | 66 | 1 | 6 | 5 |
| FP32 ORT · CRP | 2 | 63 | 0 | 10 |
| FP32 ORT · Healthy | 0 | 0 | 67 | 0 |
| FP32 ORT · TFFD | 1 | 0 | 2 | 90 |
| Mixed INT8/FP32 ONNX · AN | 66 | 1 | 6 | 5 |
| Mixed INT8/FP32 ONNX · CRP | 2 | 63 | 0 | 10 |
| Mixed INT8/FP32 ONNX · Healthy | 0 | 0 | 67 | 0 |
| Mixed INT8/FP32 ONNX · TFFD | 1 | 0 | 2 | 90 |

- FP32 ORT. Maximum absolute logit delta between PC and Android with identical tensors was 7.3432922e-05. Images outside combined absolute and relative tolerance of 0.0001: 0. Same-tensor argmax changes: 0.
- Mixed INT8/FP32 ONNX. Maximum absolute logit delta between PC and Android with identical tensors was 0. Images outside combined absolute and relative tolerance of 0.0001: 0. Same-tensor argmax changes: 0.

## Latency, memory, and initialization

| Variant | JPEG → prediction p50 / p95 (ms) | Inference only p50 / p95 (ms) | Size (MiB) | Maximum RSS increase (MiB) | Maximum initialization (ms) | Criteria |
|---|---:|---:|---:|---:|---:|---|
| FP32 ORT | 15.34 / 54.47 | 7.04 / 9.94 | 5.88 | 92.41 | 27.86 | Pass |
| Mixed INT8/FP32 ONNX | 15.58 / 54.99 | 6.95 / 9.93 | 4.14 | 96.78 | 27.56 | Pass |

Xiaomi 11T Pro 2107113SG, Android 14/API 34, Snapdragon SM8350, ARM64 ABI, ONNX Runtime Android 1.24.3 on CPU, batch size 1, two intra-op threads and one inter-op thread. Three new processes per variant, with 30 warmups and 200 observations per process. The same 200 validation JPEGs were used in the same order. End-to-end timing starts with the JPEG in memory and ends at argmax. Inference-only timing starts with the prepared tensor and includes the runtime call and reading its output. Initialization covers session creation from the loaded runtime. Memory is peak VmHWM minus VmRSS before session creation, measured in KiB and reported in MiB. It estimates the process memory increase.

All 12 thermal readings taken before and after each repeat reported status 0. Raw readings and timings were retained.

## Reproduction and scope

Run from the project root with the Xiaomi authorized over ADB. The backend and runtime files come from the mobile preparation. Java is compiled using javac --release 11 and D8 --min-api 34 with both harness classes and the ONNX Runtime Android 1.24.3 classes.jar.

```powershell
.\acanthosis.venv\Scripts\python.exe -X utf8 -B -u exploration/an_e1_002_android_close.py --serial <SERIAL_ADB> --adb-port 5038 --run android-validation-repro
```

The [run record](AN-E1-002/android-validation-02/report.json) includes device attributes, hashes, IDs, per-class metrics, and criteria. The same directory contains paired CSVs, change CSVs, preprocessing audit, logs, thermal conditions, and its SHA-256 manifest.

JPEG copies and intermediate pixel captures were removed after local processing. G4 and the frozen checkpoint were retained. Test remained reserved, and no training took place. The scope is technical and uses provisional labels.

