| Workers | Rules | Item | GT missing | Violation recall | Violation precision | Missing → review | Missing → green | Present → false violation |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | original_rules | helmet | 174 | 0.0% | — | 84.5% | 4.6% | 0.0% |
| all | original_rules | vest | 126 | 0.0% | — | 81.0% | 3.2% | 0.0% |
| all | pose_aware | helmet | 174 | 48.9% | 98.8% | 35.6% | 4.6% | 0.4% |
| all | pose_aware | vest | 126 | 56.3% | 95.9% | 24.6% | 3.2% | 0.9% |
| near | original_rules | helmet | 100 | 0.0% | — | 93.0% | 4.0% | 0.0% |
| near | original_rules | vest | 81 | 0.0% | — | 96.3% | 1.2% | 0.0% |
| near | pose_aware | helmet | 100 | 85.0% | 98.8% | 8.0% | 4.0% | 0.5% |
| near | pose_aware | vest | 81 | 87.7% | 95.9% | 8.6% | 1.2% | 1.5% |
| far | original_rules | helmet | 74 | 0.0% | — | 73.0% | 5.4% | 0.0% |
| far | original_rules | vest | 45 | 0.0% | — | 53.3% | 6.7% | 0.0% |
| far | pose_aware | helmet | 74 | 0.0% | — | 73.0% | 5.4% | 0.0% |
| far | pose_aware | vest | 45 | 0.0% | — | 53.3% | 6.7% | 0.0% |

near = worker at least 80 px tall at model input; far workers are sent to review by design.
