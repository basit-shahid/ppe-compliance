# Tests

```bash
.venv/bin/python -m unittest discover -s tests          # everything, about 20 seconds
.venv/bin/python -m unittest tests.test_pose            # a single file
```

Tests use the standard-library `unittest`. Almost all of them use mocked detections,
temporary files and fake cameras, so they need neither model weights, a camera nor a
network. They check logic and file behaviour, not model accuracy; accuracy is measured
by the scripts in `scripts/` (see `docs/experiments/`).

| File | Covers |
| --- | --- |
| `test_assessment.py`, `test_cli_assessment.py` | Association geometry, compliance statuses, the `ppe assess` command |
| `test_pose.py` | Pose-keypoint head/torso visibility and automatic violations |
| `test_detection_validation.py` | Invalid boxes, filtered results, conservative decisions |
| `test_tracking.py` | Worker IDs, confirmed status changes, violation events |
| `test_video_pipeline.py`, `test_live_pipeline.py`, `test_recorded_preview.py`, `test_playback.py` | Video, webcam, stream and smooth-review pipelines, stop and failure paths |
| `test_streamlit_app.py`, `test_preview_ui.py`, `test_browser_preview.py` | Web app behaviour, uploads, previews (needs `.[ui]`) |
| `test_quality.py`, `test_readiness.py` | Exports, overlays, input validation, error handling |
| `test_field.py` | Field test: scoring, labelling page, stream URLs, quality tags |
| `test_benchmark.py`, `test_colab_setup.py` | Speed benchmarks and Colab bundles |
| `test_bootstrap.py` | Installer weight handling and download verification |

For a check with the real model as well, run `scripts/verify_presentation.py`.
