# Simulated local site-condition benchmark

Command:

```bash
python scripts/site_conditions_benchmark.py --weights models/best.pt \
    --output outputs/site-conditions --violations
```

Data: all 200 Construction-PPE validation images, degraded nine ways to imitate
local site cameras (low-cost DVR, WhatsApp forward, dust, harsh sun, low light,
motion blur, night CCTV, and a combined "typical local site"). Example grid:
[../../assets/site-conditions-examples.jpg](../../assets/site-conditions-examples.jpg).
Detector metrics come from Ultralytics validation; violation recall uses the same
ground truth as [../pose-aware/](../pose-aware/), limited to near workers
(>= 80 px tall at the 640 px model input).

**Model used for the recorded files:** final `best.pt` of
[baseline-002-cpu](../baseline-002-cpu/) (30-epoch CPU reproduction of baseline-001,
validation mAP50 0.902).

## Main findings

- Single degradations (cheap CCTV, WhatsApp, dust, sun, low light, blur) cost only
  0.7–4.4 mAP50 points; pose-aware rules still catch 68–83% of near missing helmets
  with at most 4.3% false helmet violations.
- **Night CCTV** (grey, dark, grainy) is the clear failure: mAP50 90.2% → 52.5%, vest
  recall 88% → 23%, and **26% of compliant near workers get a false helmet violation**.
- The combined **typical local site** condition drops mAP50 to 66.2%, with 62% of near
  missing helmets still caught and 9.7% false helmet violations.

These are simulations of a foreign dataset, not real local footage. Confirm them with
`scripts/field_test.py` (see [../../local-site-testing.md](../../guides/local-site-testing.md)).
