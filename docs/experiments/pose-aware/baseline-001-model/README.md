# Violation check with the original Colab model (baseline-001)

Same command and data as the parent folder, run on 7 December 2026 with
`baseline-001` weights (SHA-256 `42538d40127e...`, the file shared by the team)
instead of the final CPU reproduction (`c3b777f721e7...`):

```bash
python scripts/evaluate_violations.py --source data/raw/construction-ppe \
    --weights models/baseline-001-best.pt --output outputs/violation-eval-baseline001
```

| Near workers, pose-aware | baseline-001 (team file) | baseline-002-cpu (report numbers) |
| --- | ---: | ---: |
| Helmet violation recall | 83.0% | 85.0% |
| Helmet violation precision | 100.0% | 98.8% |
| Vest violation recall | 85.2% | 87.7% |
| Vest violation precision | 95.8% | 95.9% |
| Present helmet wrongly flagged | 0.0% | 0.5% |
| Present vest wrongly flagged | 1.5% | 1.5% |

The two models behave almost identically, so team members using either file see
the same behaviour. Same limits as the parent folder: validation split, labels
derived from source boxes, not an independent test set.
