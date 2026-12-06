# Site-condition robustness

| Condition | What it imitates | mAP50 | Change vs clean | Person recall | Helmet recall | Vest recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| clean | Original validation images | 88.7% |  | 86.5% | 74.6% | 87.4% |
| low_cost_cctv | 360p DVR channel, JPEG q35, sensor noise, upscaled back | 84.5% | -4.2 pts | 81.2% | 67.3% | 84.1% |
| whatsapp_forward | 900 px phone photo, compressed twice (q45, q40) | 88.3% | -0.4 pts | 85.9% | 74.5% | 85.9% |
| dust_haze | 45% dusty tan veil + softening | 86.2% | -2.5 pts | 78.4% | 70.5% | 84.7% |
| harsh_sun | Overexposed highlights, hard contrast | 85.2% | -3.5 pts | 83.7% | 66.0% | 84.7% |
| low_light | Dark (gamma 2.4) with gain noise | 86.0% | -2.7 pts | 80.7% | 70.1% | 86.1% |
| motion_blur | 15 px horizontal motion blur | 85.4% | -3.3 pts | 80.8% | 71.8% | 83.3% |
| night_cctv | Grey, dark, grainy, 360p CCTV | 55.4% | -33.3 pts | 67.4% | 38.4% | 24.6% |
| typical_local_site | CCTV + dust (+ sun glare on half the images) | 59.2% | -29.5 pts | 57.2% | 40.8% | 55.3% |

## Violation recall for near workers (>= 80 px tall; far workers go to review by design)

| Condition | Original rules helmet | Pose-aware helmet | Original rules vest | Pose-aware vest | Pose-aware false helmet violations |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 0.0% | 85.0% | 0.0% | 76.5% | 1.1% |
| low_cost_cctv | 0.0% | 79.0% | 0.0% | 74.1% | 3.8% |
| whatsapp_forward | 0.0% | 83.0% | 0.0% | 77.8% | 1.6% |
| dust_haze | 0.0% | 74.0% | 0.0% | 64.2% | 4.3% |
| harsh_sun | 0.0% | 74.0% | 0.0% | 72.8% | 8.1% |
| low_light | 0.0% | 64.0% | 0.0% | 58.0% | 7.0% |
| motion_blur | 0.0% | 84.0% | 0.0% | 76.5% | 1.6% |
| night_cctv | 0.0% | 30.0% | 0.0% | 38.3% | 20.0% |
| typical_local_site | 0.0% | 29.0% | 0.0% | 19.8% | 14.1% |

Simulated degradations of the Construction-PPE validation split. Use field_test.py on real local footage to confirm these trends.
