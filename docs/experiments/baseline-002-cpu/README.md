# baseline-002-cpu: CPU reproduction of baseline-001

Same data and settings as [baseline-001](../baseline-001/) (YOLO11n from `yolo11n.pt`,
Construction-PPE three-class 799 train / 200 val, 30 epochs, image size 640, batch 8,
seed 42, deterministic), trained on a laptop CPU (Intel Core i7-7600U, no GPU) by
Aizaz Noor while the baseline-001 weights were not available locally.

The run was interrupted after epoch 17 and resumed from `last.pt` with
Ultralytics `resume=True`; `results.csv` contains all 30 epochs.

| Run | mAP50 | mAP50-95 | Precision | Recall | Helmet mAP50 | Vest mAP50 | Person mAP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline-001 (Colab T4) | 90.1% | 71.2% | 95.0% | 83.5% | 83.6% | 92.9% | 93.8% |
| baseline-002-cpu (epoch 30) | 90.2% | 71.9% | 93.8% | 84.6% | 83.7% | 92.8% | 94.1% |

The reproduction matches baseline-001 within about one point, so the training is
reproducible on ordinary hardware. Weights SHA-256:
`c3b777f721e770ed85cf1a7477183c9f79e781c57c6ab3b6ce7beeb06c6c45d5` (not committed;
`*.pt` is ignored). The pose-aware and site-condition results in
[../pose-aware/](../pose-aware/) and [../site-conditions/](../site-conditions/) use
these weights. Validation shares scenes with training (see the dataset audit), so
this is not an independent test result.

Files: `args.yaml` (training arguments; machine paths removed), `results.csv`
(per-epoch metrics), `validation-metrics.json` (final validation of `best.pt`).
