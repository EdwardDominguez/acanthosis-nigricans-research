# AN-APP-001 · Test report

**Device** · Xiaomi 11T Pro, Android 14 (API 34), ARM64.  
**APK** · [acantosis-demo.apk](build/acantosis-demo.apk), signed for testing.  
**SHA-256** · `9c3f990e4e48668f1ee2f6c9d8137d573e0e6ff0d1c7db4910c081af62748518`.

## Installed app

| Case | Observed result |
| --- | --- |
| Install and launch | Installation on the unlocked Xiaomi succeeded and opened Skin Texture. |
| Built-in sample, mixed ONNX | The primary model processed the JPEG with Android v2 and displayed four scores and the warning. |
| Built-in sample, FP32 ORT | The selector switched to the fallback, and the same screen displayed four scores and the warning. |
| Select a 288 × 288 synthetic JPEG | The picker opened the local file and the mixed model displayed four scores. |
| Select a 96 × 96 synthetic JPEG | The screen indicated that the image was invalid and cleared the previous result. |
| APK permissions | The installed package and compiled manifest have no Internet permission. The picker requests local files. |
| Photo handling | Source inspection confirmed in-memory reads and processing, with no image writes or persistent grants. APK backup is disabled. The two JPEGs manually copied to Downloads for testing were removed. |

Privacy checks covered the manifest, installed package, and source. Network traffic and the app's private directory were outside the inspection. The test used no clinical photographs.

## Error tests on the Xiaomi

`AndroidSmoke.java` called the analysis method from the installed APK on the same device. The temporary runner was removed after testing.

| Input or condition | Observed result |
| --- | --- |
| Bytes that do not form a JPEG | Invalid-image message. The model stayed unopened. |
| JPEG below the minimum size | Invalid-image message. The model stayed unopened. |
| Missing model source | Model-unavailable message with instructions to select the other model or reinstall. |
| Invalid test binary passed to ONNX Runtime | On-device execution failure message with instructions to try the fallback. |

The test runner induced failures without altering the packaged models. The four outputs are experimental logits. These tests use geometric patterns to verify technical functionality. G4, AN-E1-001, and the test split remained intact.
