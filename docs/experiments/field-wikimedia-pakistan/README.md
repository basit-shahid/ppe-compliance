# Field check on real Pakistani photos (Wikimedia Commons)

No public PPE dataset from Pakistani construction sites was found (searched Roboflow
Universe, Kaggle, Hugging Face, Mendeley Data and papers from Pakistani universities,
December 2026). As a first real-image check, 69 freely licensed photos were collected
from Wikimedia Commons: category *Construction in Pakistan* and its subcategories, plus
searches such as "construction workers Pakistan" and "Lahore construction site".

- Access date: 2026-12-06. Licences: CC BY-SA 4.0/3.0/2.0, CC BY 3.0/2.0, public domain,
  GFDL. Authors and licences per file are in [attribution.csv](attribution.csv).
- Images are **not** committed (they stay in `data/field/wikimedia-pakistan/`, ignored by
  Git). To rebuild, download the files listed in `attribution.csv` at 1280 px width.
- Not used for training, threshold tuning or model selection.

## Run

```bash
python scripts/field_test.py run --input data/field/wikimedia-pakistan/images \
    --output outputs/field/wikimedia-pakistan
```

Model: final `best.pt` of [baseline-002-cpu](../baseline-002-cpu/), pose-aware rules,
640 px, confidence 0.25, CPU. 67 of the 69 files were read as images.

| Frames | Workers boxed | PPE detected | Review required | Potential violation |
| ---: | ---: | ---: | ---: | ---: |
| 67 | 62 | 1 | 48 | 13 |

## Human-labelled score (7 December 2026)

One team member labelled every boxed worker (helmet and vest: yes / no / unclear) and
counted unboxed workers per photo, using the blind page from
`python scripts/field_test.py label` (model verdicts hidden). Then:

```bash
python scripts/field_test.py score --run outputs/field/wikimedia-pakistan
```

Labels: [labelled-workers.csv](labelled-workers.csv), [labelled-frames.csv](labelled-frames.csv).
Full output: [score.md](score.md), [score.json](score.json). "Near" uses the same rule
as the validation check: worker at least 80 px tall at the 640 px model input.

| Workers | Count | Correct status | Real violations caught | Violation alarms correct | Violations shown green |
| --- | ---: | ---: | ---: | ---: | ---: |
| Near | 20 | 15 (75%) | 12 of 16 (75%) | 12 of 13 (92%) | 0 |
| Far | 42 | 11 (26%) | 0 of 31 (all sent to review) | no alarms | 0 |
| All | 62 | 26 (41.9%) | 12 of 47 (25.5%) | 12 of 13 (92.3%) | 0 |

- **No worker without PPE was marked green.** This is the most dangerous error.
- The only false alarm: a worker wearing a helmet and a vest but cut off at the image
  edge (F0056 W4). The vest was not matched, so the system called it a violation.
- 4 near violations went to review instead of being flagged. All 31 far violations went
  to review, which is the designed behaviour for distant workers.
- Worker detection: 62 people were boxed and the labeller counted 58 more without a box
  (detection recall 51.7%). Almost all were small, distant or partly hidden people in wide
  scenic photos.
- Confusion matrix (truth by system): violation was reported as violation 12 times and as
  review 35 times; review stayed review 13 of 13 times; PPE detected was reported as PPE
  detected once and as violation once.

Limits of this score: one labeller, not two; 62 workers is a small sample; the photos are
documentary and scenic shots rather than site cameras, and only 2 labelled workers wear
both a helmet and a vest. Treat it as a first independent check on local scenes, not a final accuracy figure.

## Earlier informal visual check

The annotated images were inspected visually during development; this is **not** the
independent two-person labelling that `field_test.py score` expects.

- All 13 "potential violation" outputs showed people whose head/torso was visible and who
  wore no helmet and/or no high-visibility vest, e.g. masons on a stone house in
  Gilgit-Baltistan, brick workers in a street, a man carrying a log, workers next to a
  vest-wearing colleague. No caps, turbans or orange shirts were called helmets/vests.
- The single "PPE detected" worker wears a yellow helmet and a lime high-visibility vest.
  A workshop worker with a yellow helmet and no vest was correctly reported as
  "no vest" only.
- 48 workers went to review, almost all small/distant people in wide site photos
  (flyover, cranes, scaffolding, city views) — the far-worker limitation measured in
  [../pose-aware/](../pose-aware/).
- Several visible people were not boxed at all (missed workers), mostly distant or
  partly hidden.
- Some photos are not construction work (a farmer, a child with grass); the rules still
  describe PPE correctly but such scenes should be excluded from a construction test set.

## Limitations

- Small and biased sample: Commons photos are mostly wide scenic or documentary shots,
  rarely CCTV, night or close-up compliance views, and almost no workers wear PPE.
- Labelled by one person. A second, independent labeller would show how consistent the
  labels are; disagreements would then be resolved before rescoring.
- Real site visits (phone, WhatsApp, DVR) remain necessary; see
  [../../local-site-testing.md](../../guides/local-site-testing.md).
