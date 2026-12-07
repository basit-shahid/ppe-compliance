# Experiment evidence

Each folder holds the configuration, metrics and verification files behind a reported
result. Training runs are listed in [experiments.csv](experiments.csv). Weights, videos
and full output folders stay local (ignored by Git); only compact evidence is versioned.
Some files contain historical machine paths: they are records, not configuration.

## Headline results (used in the README and report)

| Folder | What it shows |
| --- | --- |
| [baseline-001/](baseline-001/) | Original YOLO11n training on Colab T4 (30 epochs): mAP@0.5 90.1%, provenance, Colab environment. Interpreted in [phase-3 results](../history/phase-3-results.md) |
| [baseline-002-cpu/](baseline-002-cpu/README.md) | Same training reproduced on a laptop CPU: mAP@0.5 90.2%. This is the released `best.pt` |
| [pose-aware/](pose-aware/README.md) | Worker-level violation check, original vs pose-aware rules (near helmet 85.0% caught, 98.8% of alarms correct); [baseline-001 model comparison](pose-aware/baseline-001-model/README.md) |
| [site-conditions/](site-conditions/README.md) | Nine simulated Pakistani site conditions (CCTV, WhatsApp, dust, sun, night) |
| [field-wikimedia-pakistan/](field-wikimedia-pakistan/README.md) | 62 human-labelled workers in real Pakistani photos: labels, score and photo attribution |
| [final-readiness/](final-readiness/README.md) | End-to-end rehearsals (`verify_presentation.py`) up to the 7 December 2026 submission check |

## Supporting engineering checks

| Folder | What it shows |
| --- | --- |
| [phase-4/](phase-4/) | Image-rule integration checks with the selected model ([notes](../history/phase-4.md)) |
| [phase-5/](phase-5/) | Short recorded-video and camera runs; cold-start speeds, not sustained performance ([notes](../history/phase-5.md)) |
| [live-performance/](live-performance/) | Low-latency camera mode: preview rate, assessment rate and result age ([guide](../technical/live-performance.md)) |
| [tracking-ui/](tracking-ui/) | Tracked video readback and HD dashboard checks ([guide](../technical/tracking-ui.md)) |
| [quality-ui/](quality-ui/verification.json) | Interface interactions, real-model exports and browser H.264 playback |
| [colab-video/](colab-video/) | Colab CPU-vs-GPU video benchmark: [T4 result review](colab-video/gpu-results-review.md), [improvements](colab-video/prioritized-improvements.md), [lag follow-up](colab-video/recorded-video-lag.md), [player motion](colab-video/finished-player-motion.md) |

None of these engineering checks is an independent accuracy result. Validation images
share scenes with training, so the headline detector and violation numbers are
development results. The field check is the first independent result, and it is small.
