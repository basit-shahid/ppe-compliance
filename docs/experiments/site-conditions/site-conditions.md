# Site-condition robustness

| Condition | What it imitates | mAP50 | Change vs clean | Person recall | Helmet recall | Vest recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| clean | Original validation images | 90.2% |  | 88.8% | 78.2% | 87.8% |
| low_cost_cctv | 360p DVR channel, JPEG q35, sensor noise, upscaled back | 85.7% | -4.4 pts | 85.0% | 69.0% | 84.4% |
| whatsapp_forward | 900 px phone photo, compressed twice (q45, q40) | 89.5% | -0.7 pts | 87.7% | 75.9% | 87.3% |
| dust_haze | 45% dusty tan veil + softening | 87.1% | -3.1 pts | 82.0% | 76.7% | 84.4% |
| harsh_sun | Overexposed highlights, hard contrast | 87.2% | -3.0 pts | 87.1% | 69.7% | 87.4% |
| low_light | Dark (gamma 2.4) with gain noise | 87.4% | -2.8 pts | 81.5% | 73.3% | 85.3% |
| motion_blur | 15 px horizontal motion blur | 87.1% | -3.1 pts | 82.3% | 76.2% | 85.3% |
| night_cctv | Grey, dark, grainy, 360p CCTV | 52.5% | -37.6 pts | 62.3% | 41.4% | 22.7% |
| typical_local_site | CCTV + dust (+ sun glare on half the images) | 66.2% | -24.0 pts | 63.4% | 51.6% | 59.4% |

## Violation recall for near workers (>= 80 px tall; far workers go to review by design)

| Condition | Original rules helmet | Pose-aware helmet | Original rules vest | Pose-aware vest | Pose-aware false helmet violations |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 0.0% | 85.0% | 0.0% | 87.7% | 0.5% |
| low_cost_cctv | 0.0% | 83.0% | 0.0% | 85.2% | 1.1% |
| whatsapp_forward | 0.0% | 82.0% | 0.0% | 85.2% | 0.0% |
| dust_haze | 0.0% | 68.0% | 0.0% | 77.8% | 1.1% |
| harsh_sun | 0.0% | 71.0% | 0.0% | 79.0% | 4.3% |
| low_light | 0.0% | 75.0% | 0.0% | 72.8% | 1.6% |
| motion_blur | 0.0% | 82.0% | 0.0% | 82.7% | 0.5% |
| night_cctv | 0.0% | 37.0% | 0.0% | 43.2% | 25.9% |
| typical_local_site | 0.0% | 62.0% | 0.0% | 60.5% | 9.7% |

Simulated degradations of the Construction-PPE validation split. Use field_test.py on real local footage to confirm these trends.
