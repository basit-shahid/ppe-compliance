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

## Informal visual check (not human ground truth)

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
- Without human labels no accuracy, precision or recall is claimed here. To score it,
  two team members label the workers (easiest: `python scripts/field_test.py label --run
  outputs/field/wikimedia-pakistan`, then open `label.html`), or fill `true_helmet`/`true_vest`
  in `workers.csv` and `missed_workers` in `frames.csv` by hand, then run
  `python scripts/field_test.py score --run outputs/field/wikimedia-pakistan`.
- Real site visits (phone, WhatsApp, DVR) remain necessary; see
  [../../local-site-testing.md](../../local-site-testing.md).
