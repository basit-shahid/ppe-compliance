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

**Model used for the recorded files:** `best.pt` of `baseline-002-cpu` (best epoch 16 of a
CPU reproduction of baseline-001 stopped at epoch 17/30; validation mAP50 0.888), used
while the documented `models/best.pt` was unavailable. Re-run with the final weights and
replace these files.

## Main findings

- Single degradations (cheap CCTV, WhatsApp, dust, sun, low light, blur) cost only
  0.4–4.2 mAP50 points; pose-aware rules still catch 64–85% of near missing helmets.
- **Night CCTV** (grey, dark, grainy) is the clear failure: mAP50 88.7% → 55.4%, vest
  recall 87% → 25%, and **20% of compliant near workers get a false helmet violation**.
- The combined **typical local site** condition drops mAP50 to 59.2% and raises false
  helmet violations to 14%.
- Harsh sun and low light raise false helmet violations to 7–8%.

These are simulations of a foreign dataset, not real local footage. Confirm them with
`scripts/field_test.py` (see [../../local-site-testing.md](../../local-site-testing.md)).
