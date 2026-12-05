---
title: "A multi-scale DOTA score is a test protocol"
author: "Jeff Faudi"
date: 2026-12-04T18:00:00+07:00
lastmod: 2026-12-04T18:05:00+07:00

description: "Ultralytics and MMRotate publish multi-scale DOTA scores. Ours split into SS/SS, MS/SS, and MS/MS — and why a higher metric is not always a better detection."

series: ["oriented-det"]
tags: ["oriented-det", "dota", "yolo-obb", "rtmdet", "evaluation", "multiscale"]

subtitle: "SS/SS, MS/SS, MS/MS, and why a higher metric is not always a better detection."
---

Ultralytics and MMRotate publish DOTA mAP from multi-scale training and a multi-scale test. Each test image is resized at **0.5**, **1.0**, and **1.5**, detected, and merged. That is the number on the leaderboard.

On our YOLO-OBB weights the same idea is three scores. Single-scale train and single-scale test: **77.80%**. Multi-scale train, single-scale test: **76.32%**, or **78.05%** once helicopter boxes under 24 px are removed. Multi-scale train and multi-scale test, with the published score and NMS: **79.90%**. Below is what those protocols are, why a higher metric is not always a better detection, and when to score the weights on your own imagery instead.

## What multi-scale means

DOTA images are large. The network sees 1024 px tiles. The published tables still differ in how many times the full image is looked at.

**Single-scale test.** Cut the image into 1024 windows (overlap 200). Run the network once per window. Map the boxes back. One rotated NMS.

**Multi-scale test.** Resize the whole image by 0.5, by 1.0, and by 1.5. On each copy, cut windows (overlap 500 in that resized image). Map every box back to the original pixels. One NMS across all three rates.

Training can use the same three rates, so the patches already come from images that were shrunk or enlarged. The shorthand is **train/test**.

| Name | Train | Test |
|---|---|---|
| **SS/SS** | one scale | one scale |
| **MS/SS** | rates 0.5 / 1.0 / 1.5 | one scale |
| **MS/MS** | rates 0.5 / 1.0 / 1.5 | the same three rates, then one merge |

Ultralytics publishes a single-model multiscale DOTA v1 mAP50. Their YOLO11s-obb line is **79.5**, and that table is the multi-scale test. MMRotate's RTMDet-s with multi-scale training and random rotation is **79.98%**, and that zoo number is the same class of exam: **MS/MS**. A single-scale **77.8%** and a multi-scale **79.5%** answer different tests.

## Our numbers

YOLO-OBB. The SS/SS row is its own training run, `yolo_obb_dota_le90_12x`. Every other row is the multi-scale checkpoint `yolo_obb_dota_le90_12x_ms`.

| Protocol | Score | NMS | Helicopter boxes | Task 1 |
|---|---:|---:|---|---:|
| **SS/SS** | 0.05 | 0.1 | kept | **77.80%** |
| **MS/SS** | 0.05 | 0.1 | kept | **76.32%** |
| **MS/SS** | 0.05 | 0.1 | under 24 px removed | **78.05%** |
| **MS/MS** | 0.05 | 0.1 | kept | **78.14%** |
| **MS/MS** (published) | 0.01 | 0.3 | under 24 px removed | **79.90%** |

Rotated RTMDet-S, same three protocols, Hub score and NMS left as trained:

| Protocol | Task 1 |
|---|---:|
| **SS/SS** `rotated_rtmdet_dota_le90_3x` | **77.60%** |
| **MS/SS** | **78.92%** |
| **MS/MS** `rotated_rtmdet_dota_le90_3x_ms` | **80.13%** |

The published YOLO line sits next to Ultralytics **79.5** and MMRotate **79.98** because all three are multi-scale tests. The single-scale Hub at **77.80%** is the other exam. Reports: [YOLO-OBB MS](https://github.com/DL4EO/oriented-det/blob/main/docs/eval-reports/yolo_obb_dota_le90_12x_ms/model_analysis.md) · [RTMDet MS](https://github.com/DL4EO/oriented-det/blob/main/docs/eval-reports/rotated_rtmdet_dota_le90_3x_ms/model_analysis.md).

## A fixed-resolution finetune can leave this on the leaderboard

The mAP goes up when the test looks at each DOTA image three times, then again when the score floor drops to 0.01, NMS loosens to 0.3, and one class loses its smallest boxes. That is a metric optimisation for the DOTA server.

A finetune on commercial imagery has one ground sample distance and one canvas. You train at that size and you deploy at that size. The scene stays at the scale it arrived in. For that job the YOLO comparison is the single-scale test of the multi-scale weights: **76.32%** with every helicopter box kept, **78.05%** after the 24 px cut. Both sit around the single-scale Hub at **77.80%**. The **79.90%** headline is the three-rate submit.

The MS/SS score sits under the single-scale Hub because of those small helicopter bodies. Remove them and **78.05%** is above **77.80%**. The gap was a class of boxes, which the next section is about.

## One image moves the mean

DOTA Task 1 mAP50 is the unweighted mean of fifteen class APs. Move one class by Δ and the headline moves by Δ / 15.

On the MS/SS file, helicopter AP goes from **0.5178** to **0.7773** when boxes whose long side is under 24 px are removed. That is **+0.2595**. Divided by 15 it is **+0.0173**, which is **76.32%** to **78.05%**. The other fourteen classes match at four decimals. Their AP sum stays **10.9302**.

Those small boxes sit on one test image, **P1402**, a desert airfield (4112×4793). At score ≥ 0.5 the multi-scale file has 364 confident helicopter boxes on the whole test set. **238** of them are on P1402, and **all 228** of the confident helicopters under 24 px are on that image. Median long side about 17 px. The control, **P1400**, has 28 helicopter boxes, median long side 123 px, none under 24 px. The size cut changes P1402 and leaves P1400 as it was.

Test labels are hidden. Deleting the small boxes raises helicopter AP. A tagged helicopter would have made that deletion a miss, and the AP would have fallen. We read those bodies as untagged in the test file. They are real aircraft.

Detecting them can be good or bad. That depends on the use case. A search that must find every helicopter wants the small bodies, and then **76.32%** is the more honest score: the model found them. A product that only needs helicopters large enough to act on, or a leaderboard that left the bodies untagged, wants those boxes gone, and then **78.05%** matches the labels. The higher metric is that second choice. It is a better score on this test file, and a worse detection when the job is to keep the small helicopters.

The arithmetic and the two images are in [lesson 112](https://github.com/DL4EO/oriented-det/blob/main/tutorial/112_yolo_obb_ms_one_image.ipynb).

## Test the dataset that matches the job

A Task 1 percentage is an optimisation on one label file: one score floor, one NMS, one decision about small objects, and one hidden test. It is the right number when that file's positives are what you need found, and when its omissions are what you need ignored. It is a weak guide when your imagery has one resolution, or when a helicopter body the benchmark left untagged is exactly the thing you need.

Know whether the test is aligned with the need. Then test for yourself, on your own images, at your ground sample distance, with the labels you would ship. The leaderboard says how the weights behave on DOTA under a published protocol. Your use case gets its own test.

## Links

- [Lesson 112 — Should a helicopter body count?](https://github.com/DL4EO/oriented-det/blob/main/tutorial/112_yolo_obb_ms_one_image.ipynb)
- [YOLO-OBB recipes](https://github.com/DL4EO/oriented-det/blob/main/configs/yolo_obb/README.md) · [RTMDet recipes](https://github.com/DL4EO/oriented-det/blob/main/configs/rotated_rtmdet/README.md)
- [YOLO-OBB MS eval](https://github.com/DL4EO/oriented-det/blob/main/docs/eval-reports/yolo_obb_dota_le90_12x_ms/model_analysis.md) · [RTMDet MS eval](https://github.com/DL4EO/oriented-det/blob/main/docs/eval-reports/rotated_rtmdet_dota_le90_3x_ms/model_analysis.md)
- [Train YOLO-OBB on DOTA](/posts/2026-11-23_oriented-det_v0_4_2_yolo_obb/) · [Train Rotated RTMDet on DOTA](/posts/2026-10-10_oriented-det_v0_4_0_rotated_rtmdet/) · [Oriented mAP](/posts/2026-10-22_oriented_map/)
- **Previous:** [From a first detection to ONNX: eleven lessons](/posts/2026-11-30_oriented_det_tutorial/)

* * *
#### Written on December 4, 2026 by Jeff Faudi.
