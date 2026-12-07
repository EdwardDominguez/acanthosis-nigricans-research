# AN-APP-004 · Test report and comparison

**Test device** · Xiaomi 11T Pro, Android 14 (API 34), ARM64.  
**Tested APK** · [an-app-004.apk](build/an-app-004.apk), package `org.acantosis.capture`.  
**SHA-256** · `d1ea330384d2cef5e78f0674bfb77f794828060c0b1ac6e8470019a1427fb8ea`.

## Xiaomi tests

| Case | Observed result |
| --- | --- |
| Install and launch | AN-APP-004 installed and opened alongside AN-APP-001. |
| Integrated capture | The rear camera returned a 2592 × 1944 JPEG with EXIF 6. The app oriented it to 1944 × 2592 and displayed all four scores in the same workflow. |
| Gallery with 8 MP maximum | A 4000 × 2252 synthetic JPEG with EXIF 6 was resized and oriented to 2122 × 3769. The model produced four scores. |
| Gallery with 1 MP maximum | The same JPEG produced a 750 × 1332 copy for analysis. The default 8 MP limit was restored afterward. |
| Gallery with 96 × 96 px | The app rejected the image below the minimum. |
| Gallery with 5000 × 3400 px | The app rejected the image above the 16 MP input limit. |
| Truncated JPEG | The app displayed the invalid-image message. |
| Built-in sample with FP32 ORT | The app displayed four scores and the experimental warning. |
| Ties and rounding | The installed APK runner flagged the exact AN–Healthy tie. For unequal scores that round to the same three decimal places, it retained the class with the higher unrounded logit. |
| Eligible unadjusted JPEG | The runner confirmed that the built-in JPEG reaches Android v2 preprocessing byte for byte. |
| Privacy | The APK declares only camera permission. The capture path returns the JPEG in memory and writes no photos. Synthetic JPEGs manually copied to Downloads for testing were removed. |

Privacy checks covered the compiled manifest and capture and gallery code. Network traffic and private storage were outside the inspection. The camera test used an object prepared by the researcher.

## Observed timings

| Workflow | Capture (ms) | Preparation (ms) | Model loading (ms) | Inference (ms) |
| --- | ---: | ---: | ---: | ---: |
| Camera, mixed INT8/FP32 | 405.79 | 361.22 | 117.38 | 9.27 |
| Gallery, 8 MP maximum | — | 386.31 | 25.06 | 6.25 |
| Gallery, 1 MP maximum | — | 63.57 | 22.28 | 6.53 |
| Built-in sample, mixed INT8/FP32 | — | 4.97 | 33.66 | 7.44 |
| Built-in sample, FP32 ORT | — | 4.75 | 29.90 | 7.85 |

Capture runs from the shutter action to receipt of the JPEG in memory. Preparation covers detection, adjustment where applicable, and Android v2. Loading covers reading the model and opening a session. Inference covers passing the prepared tensor to ONNX Runtime and reading the outputs. One observation was recorded per workflow.

## Comparison with AN-APP-001

| Common case | AN-APP-001 | AN-APP-004 |
| --- | --- | --- |
| Built-in sample, mixed model | −3.285, 0.842, 2.021, −1.432 | Same four displayed scores to three decimal places in AN, CRP, Healthy, TFFD order. |
| 4000 × 2252 synthetic JPEG with EXIF 6 | Rejected for exceeding 8 MP. | Proportional resizing, orientation, and analysis from the same file. |
| Integrated camera | JPEG selection uses the gallery. | Preview, capture, and analysis in one workflow. |
| Limits and ties | Fixed minimum and maximum. Displays logits. | Configurable minimum and maximum. Indicates exact ties. |

The installed AN-APP-001 SHA-256 remains `9c3f990e4e48668f1ee2f6c9d8137d573e0e6ff0d1c7db4910c081af62748518`, matching the original reference. G4, the checkpoint, the test split, and historical results remained intact. No training took place. The thresholds are exploratory and the tests measured functionality only.
