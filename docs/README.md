# Documentation

## Guides: how to install, use and test

| Guide | For |
| --- | --- |
| [User guide](guides/user-guide.md) | Anyone: one-command install on Windows, macOS, Linux or Raspberry Pi; using the web app and command line; reading results; troubleshooting |
| [Team testing guide](guides/team-testing-guide.md) | Team members: a step-by-step checklist to install, test and try the project live on their own laptop |
| [Presentation guide](guides/presentation-guide.md) | The live demo: setup, demo script, backup plan |
| [Local site testing](guides/local-site-testing.md) | Phone cameras, CCTV/DVR streams, simulated Pakistani site conditions and field tests on your own photos |
| [Developer guide](guides/developer-guide.md) | Code layout, every CLI option, tests, dataset preparation, training, reproducing numbers, rebuilding the PDFs |
| [Colab training](guides/colab-training.md) · [Colab video testing](guides/colab-video-testing.md) | Training and GPU video benchmarks on free Google Colab |

## Technical: how it works

| Document | Content |
| --- | --- |
| [Pipeline and architecture](technical/pipeline.md) | Runtime flow, geometry, rules, video modes, output files |
| [Code walkthrough and viva](technical/code-walkthrough.md) | Key modules, a traced example and likely examiner questions |
| [Pose-aware compliance](technical/pose-aware-compliance.md) | How pose keypoints turn "missing PPE" into real violations |
| [Tracking and dashboard](technical/tracking-ui.md) | Session worker IDs, confirmed status changes, monitor layout |
| [Live performance](technical/live-performance.md) · [Recorded live review](technical/recorded-live-review.md) | Low-latency camera mode and smooth video review, with measured speeds |
| [Dataset audit](technical/dataset-audit.md) · [Dataset attribution](technical/dataset-attribution.md) | Source, class mapping, splits, exclusions, licence |

## Report and presentation

- [Final report (PDF)](report/PPE_Project_Comprehensive_Report.pdf), built from [project-report.md](report/project-report.md).
- [Presentation (PDF)](report/PPE_Presentation.pdf), built from [submission-slides.md](report/submission-slides.md), with speaker notes.

## Evidence

[experiments/](experiments/README.md) holds the recorded configuration, metrics and
outputs behind every number in the README and report. The run log is in
[experiments.csv](experiments/experiments.csv).

## History

[history/](history/README.md) keeps the phase-by-phase development notes (Phases 1–7,
plan, earlier status and audit). The final report supersedes them; they are kept to
show how the project developed.

Figures used in the README and report are in [assets/](assets/README.md).
