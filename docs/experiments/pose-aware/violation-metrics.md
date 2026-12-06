| Workers | Rules | Item | GT missing | Violation recall | Violation precision | Missing → review | Missing → green | Present → false violation |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | original_rules | helmet | 174 | 0.0% | — | 85.6% | 2.9% | 0.0% |
| all | original_rules | vest | 126 | 0.0% | — | 77.8% | 4.8% | 0.0% |
| all | pose_aware | helmet | 174 | 48.9% | 97.7% | 36.8% | 2.9% | 0.7% |
| all | pose_aware | vest | 126 | 49.2% | 96.9% | 28.6% | 4.8% | 0.6% |
| near | original_rules | helmet | 100 | 0.0% | — | 96.0% | 2.0% | 0.0% |
| near | original_rules | vest | 81 | 0.0% | — | 93.8% | 4.9% | 0.0% |
| near | pose_aware | helmet | 100 | 85.0% | 97.7% | 11.0% | 2.0% | 1.1% |
| near | pose_aware | vest | 81 | 76.5% | 96.9% | 17.3% | 4.9% | 1.0% |
| far | original_rules | helmet | 74 | 0.0% | — | 71.6% | 4.1% | 0.0% |
| far | original_rules | vest | 45 | 0.0% | — | 48.9% | 4.4% | 0.0% |
| far | pose_aware | helmet | 74 | 0.0% | — | 71.6% | 4.1% | 0.0% |
| far | pose_aware | vest | 45 | 0.0% | — | 48.9% | 4.4% | 0.0% |

near = worker at least 80 px tall at model input; far workers are sent to review by design.
