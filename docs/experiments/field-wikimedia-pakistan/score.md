# Field test score

62 human-labelled workers (0 unlabelled skipped).

| Condition | Workers | Accuracy | Violation precision | Violation recall | Violations shown green | Review rate | Missed workers | Detection recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 62 | 41.9% | 92.3% | 25.5% | 0 | 77.4% | 58 | 51.7% |
| blurry | 0 | — | — | — | 0 | — | 0 | — |
| clear | 62 | 41.9% | 92.3% | 25.5% | 0 | 77.4% | 57 | 52.1% |
| low light | 0 | — | — | — | 0 | — | 1 | 0.0% |
| low resolution | 0 | — | — | — | 0 | — | 0 | — |
| overexposed | 0 | — | — | — | 0 | — | 0 | — |

## Confusion matrix (rows = human truth, columns = system)

| Truth \ System | PPE detected | review required | potential violation |
| --- | ---: | ---: | ---: |
| PPE detected | 1 | 0 | 1 |
| review required | 0 | 13 | 0 |
| potential violation | 0 | 35 | 12 |

*Violations shown green* is the most dangerous error: a worker missing PPE marked as safe.
Truth rule: any item 'no' -> violation; both 'yes' -> PPE detected; otherwise review required.
