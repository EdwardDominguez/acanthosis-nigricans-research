# AN-APP-004 · Integrated capture

Experimental APK separate from AN-APP-001. **Take photo** opens a rear-camera preview. **Capture and analyze** delivers the JPEG in memory and starts analysis. **Choose from gallery** opens a local file. Analysis defaults to mixed INT8/FP32 ONNX, with FP32 ORT available in the selector.

## Resolution and preparation

| Parameter | Default | Supported values |
| --- | ---: | --- |
| Minimum short side | 224 px | 224–1024 px |
| Maximum prepared image area | 8 MP | 1–8 MP |
| Preparation input limit | 16 MP and 24 MiB | Fixed operational limit |

The app detects JPEG format, dimensions, and EXIF orientation. It scales down images above the prepared-image limit without cropping, preserving aspect ratio subject to pixel rounding. It reports a conflict if the minimum and maximum cannot both be met. It rejects oversized inputs, undersized images, and detected truncated JPEGs.

Eligible JPEGs with normal orientation pass unchanged to Android v2. If an adjustment is needed, the app orients or scales down an in-memory copy and encodes it as a JPEG. Android v2 processes the prepared JPEG using the frozen implementation. The exploratory thresholds can be adjusted on the home screen.

Capture requests camera permission and writes no photos to disk. The package has no Internet permission. The four scores are logits without clinical calibration. The app identifies ties for the highest score at the model's original precision.

## Build and tests

Use a JDK, Android SDK 34, Build Tools 35.0.0, the ONNX Runtime Android 1.24.3 AAR, and a verified checkout of the `an-infra-001` tag with its LFS binaries.

```powershell
./build.ps1 -VerifiedCheckout <verified-checkout> -RuntimeAar <aar-file> -Sdk <sdk> -Jdk <jdk>
```

The test-signed APK is written to `build/an-app-004.apk`. The package identifier `org.acantosis.capture` allows installation alongside AN-APP-001. The `test-android.ps1` runner takes the intermediate build directory containing `app.jar`, the SDK, the JDK, and the ADB serial. It verifies the installed APK hash before running synthetic tests.

The [test report](TEST-REPORT.md) records the Xiaomi results and comparison with AN-APP-001.
