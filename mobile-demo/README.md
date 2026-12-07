# AN-E1-002 Android demo

Experimental prototype for Android 10 or later. It runs ONNX Runtime Android 1.24.3 on the CPU. The selector defaults to mixed INT8/FP32 ONNX and can switch to FP32 ORT while using the same screen and Android v2 preprocessing.

The built-in sample is a geometric pattern encoded as a JPEG. The file picker accepts authorized test JPEGs from 224 × 224 pixels up to 8 megapixels, with a 12 MiB limit. The app displays four experimental scores (logits) without clinical calibration. It processes images in memory and retains no copies. The APK has no Internet permission.

## Local build

Use Android SDK 34, Build Tools 35.0.0, a JDK, a local ONNX Runtime Android 1.24.3 AAR, and a verified GitHub checkout of the `an-infra-001` tag with its LFS binaries. Run from this directory in PowerShell:

```powershell
./build.ps1 -VerifiedCheckout <verified-checkout> -RuntimeAar <aar-file> -Sdk <sdk-path> -Jdk <jdk-path>
```

The script checks both models against the inventory at commit `c944230` and reuses preprocessing and inference methods from that commit. The private, test-signed APK is written to `build/acantosis-demo.apk`. A new build generates a new test signature.

## Android test

Open **Skin Texture**, tap **Analyze synthetic sample** with the mixed model, and repeat with **FP32 ORT reference**. Each run should display the selected model, four scores, and the experimental warning. The synthetic test checks the workflow without evaluating clinical performance.

## Completed tests

The historical APK was installed and tested on the Xiaomi 11T Pro running Android 14. The [test report](TEST-REPORT.md) records the interface, inference, error, and privacy checks and the SHA-256 of the tested build.

The `test-android.ps1` runner takes the intermediate build directory containing `app.jar`, the SDK, the JDK, and the Xiaomi ADB serial. It uses only synthetic data to induce failures without modifying the APK.
