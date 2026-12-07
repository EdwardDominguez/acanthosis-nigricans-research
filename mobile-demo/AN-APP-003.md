# AN-APP-003 · Exploratory test with real photographs

The three original JPEGs were tested on a Xiaomi 11T Pro running Android 14 using the analysis method from the installed AN-APP-001 APK. The APK hash was verified. The run used mixed INT8/FP32 ONNX with Android v2 preprocessing. The images stayed on the phone. Only names, dimensions, error messages, and timings were retrieved.

| Capture | JPEG | Dimensions | Four scores and predicted class | Median rejection latency | Result |
| --- | --- | --- | --- | ---: | --- |
| 1 · Reference | `IMG_20261206_233513.JPG` | 4000 × 2252 | No result | 5.45 ms | Exceeds 8 MP |
| 2 · Lighting change | `IMG_20261206_233625.JPG` | 4000 × 2252 | No result | 5.94 ms | Exceeds 8 MP |
| 3 · Framing change | `IMG_20261206_233654.JPG` | 4000 × 2252 | No result | 4.71 ms | Exceeds 8 MP |

The lighting and framing conditions follow the protocol order and the listed filenames. All three images contain 9,008,000 pixels and triggered the same invalid-image message in three attempts per file. The medians cover opening, reading, and validating each file through delivery of the message. No run reached the model, leaving inference latency and prediction comparisons by lighting or framing unmeasured.

The model and preprocessing remained intact. The photographs were kept out of G4 and training. No clinical labels were assigned.

## Second pass with authorized resized copies

Each JPEG was copied in memory on the Xiaomi at 3600 × 2027 (7,297,200 pixels) using bilinear scaling and JPEG encoding at 95% quality. The full frame was preserved without cropping. The same APK, model, and Android v2 preprocessing were used. Scaling and re-encoding preceded the APK analysis call. The copies stayed in memory on the phone.

| Capture | AN | CRP | Healthy | TFFD | Highest-scoring class | Median (ms) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 1 · Reference | 1.600 | −3.201 | 2.106 | −2.443 | Healthy | 220.95 |
| 2 · Lighting | 2.021 | −6.486 | 2.358 | −0.337 | Healthy | 228.61 |
| 3 · Framing | 2.611 | −6.149 | 2.611 | −1.179 | AN–Healthy tie | 216.66 |

AN means acanthosis nigricans, CRP means confluent and reticulated papillomatosis, and TFFD means terra firma-forme dermatosis. These are internal model classes, and the scores are logits.

All three attempts per capture completed successfully. The medians cover reading the resized JPEG in memory, validation, preprocessing, model initialization, inference, and result generation. They exclude preparation of the copy and drawing the result on screen. The app's synthetic JPEG was used for warmup.

### Observed variation

| Comparison with reference | Δ AN | Δ CRP | Δ Healthy | Δ TFFD |
| --- | ---: | ---: | ---: | ---: |
| Capture 2 · Lighting | +0.421 | −3.285 | +0.253 | +2.106 |
| Capture 3 · Framing | +1.011 | −2.948 | +0.505 | +1.263 |

Healthy had the highest logit in the first two captures. Its lead over AN went from 0.505 to 0.337 logits. In the third, AN and Healthy had exactly the same floating-point value, displayed as 2.611059. If index order is used to force a single class, AN wins the tie. The app displays all four scores, so the recorded result is a tie. The observations apply only to these three copies and do not constitute a clinical evaluation.
