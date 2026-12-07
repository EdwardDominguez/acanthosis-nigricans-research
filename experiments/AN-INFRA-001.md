# AN-INFRA-001 Shared artifacts

The private GitHub repository stores Python and Java source in Git, and the checkpoint and model binaries in Git LFS. The [inventory](AN-INFRA-001.json) records the original paths, versions, producer roles, provenance, byte sizes, and full SHA-256 hashes. The [Android preprocessing contract](AN-INFRA-001-android-preprocessing.json) describes both Java implementations. The bitmap benchmark and the separable resampler are distinct implementations.

## Retrieve and verify

Use a GitHub identity with read access to the private repository, Git, Git LFS, and Python 3.12. From a new directory:

```text
git clone --no-checkout https://github.com/EdwardDominguez/acanthosis-nigricans-research.git
cd acanthosis-nigricans-research
git checkout --detach refs/tags/an-infra-001
git lfs pull
python exploration/verify_shared_artifacts.py
```

The verifier checks every indexed file without loading checkpoint objects. A missing file or an LFS pointer in place of a model fails verification. Use the tag to recover this exact inventory. For the optional CPU smoke check, install `numpy==2.5.4` and `onnxruntime==1.24.4` in your Python environment and run:

```text
python exploration/verify_shared_artifacts.py --smoke
```

The smoke check feeds the archived synthetic float32 tensor to FP32 ONNX, mixed QDQ ONNX, and the Android-targeted FP32 ORT graph on CPU. The archived logits are compared with absolute and relative tolerances of 0.0001. This check does not execute Android JPEG preprocessing or reproduce historical validation metrics. The full INT8 graph is included for historical comparison and verified by hash.

## Existing experiment entry points

| Purpose | Existing source | Historical environment |
|---|---|---|
| AN-E1-001 baseline | `exploration/verify_an_e1_001.py`, `exploration/train_an_e1_001.py` | Python 3.12.16, PyTorch 2.11.0+cu128, TorchVision 0.26.0+cu128, Pillow 13.0.0 |
| AN-E1-002 CPU export and comparison | `exploration/an_e1_002_pc.py`, `exploration/an_e1_002_int8.py`, `exploration/an_e1_002_mobile_verify.py` | Baseline libraries plus NumPy 2.5.4, ONNX 1.20.1, ONNX Runtime 1.24.4 |
| Android preprocessing and device harness | `exploration/AnMobileValidation.java`, `exploration/AnMobileBench.java`, `exploration/an_e1_002_device.py`, `exploration/an_e1_002_android_close.py` | Android SDK APIs and ONNX Runtime Android 1.24.3 for the historical ARM64 run |

The historical entry points require separate authorized access to G4 and, depending on the entry point, archived prediction tables, initialization weights, Android build tools or device fixtures. These prerequisites remain with their respective owners. Use the inventory verifier for independent access and integrity checks. Keep G4, clinical photographs, and image-level results in their controlled storage.
