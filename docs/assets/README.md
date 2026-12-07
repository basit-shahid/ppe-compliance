# Reviewed documentation figures

- `ppe-vision-workspace.png`: redesigned local inspection workspace, captured in
  a dedicated Chromium session on 16 November 2026.
- `ppe-vision-result.png`: actual local-model image result in the same UI.
  The source is the attributed validation sample in `app/assets/README.md`;
  it demonstrates integration, not independent accuracy.
- `phase-3-local-detection.jpg`: selected PPE-model predictions on a validation
  image, generated locally. Not an independent test or worker-compliance result.
- `phase-3-training-curves.png`: returned baseline-001 training curves.

The detection example derives from Ultralytics Construction-PPE, November 2026,
with prediction boxes/text added. Credit: Ultralytics team; dataset images and
annotations under CC BY 4.0. See [attribution and modification details](../technical/dataset-attribution.md).
Source: https://docs.ultralytics.com/datasets/detect/construction-ppe
Licence: https://creativecommons.org/licenses/by/4.0/

These small reviewed figures are intentionally versioned so the README and report
build work after cloning. Routine prediction outputs remain ignored.
