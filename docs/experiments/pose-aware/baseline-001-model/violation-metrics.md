| Workers | Rules | Item | GT missing | Violation recall | Violation precision | Missing → review | Missing → green | Present → false violation |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | original_rules | helmet | 174 | 0.0% | — | 82.2% | 4.6% | 0.0% |
| all | original_rules | vest | 126 | 0.0% | — | 79.4% | 4.0% | 0.0% |
| all | pose_aware | helmet | 174 | 48.3% | 100.0% | 33.9% | 4.6% | 0.0% |
| all | pose_aware | vest | 126 | 54.8% | 94.5% | 24.6% | 4.0% | 1.2% |
| near | original_rules | helmet | 100 | 0.0% | — | 91.0% | 4.0% | 0.0% |
| near | original_rules | vest | 81 | 0.0% | — | 93.8% | 1.2% | 0.0% |
| near | pose_aware | helmet | 100 | 83.0% | 100.0% | 8.0% | 4.0% | 0.0% |
| near | pose_aware | vest | 81 | 85.2% | 95.8% | 8.6% | 1.2% | 1.5% |
| far | original_rules | helmet | 74 | 0.0% | — | 70.3% | 5.4% | 0.0% |
| far | original_rules | vest | 45 | 0.0% | — | 53.3% | 8.9% | 0.0% |
| far | pose_aware | helmet | 74 | 1.4% | 100.0% | 68.9% | 5.4% | 0.0% |
| far | pose_aware | vest | 45 | 0.0% | 0.0% | 53.3% | 8.9% | 0.8% |

near = worker at least 80 px tall at model input; far workers are sent to review by design.
