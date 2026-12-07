# Notebooks

Google Colab notebooks for work that needs a GPU. Reusable logic stays in
`src/ppe_compliance/`; the notebooks only drive it.

| Notebook | Purpose | Guide |
| --- | --- | --- |
| `PPE_Phase3_Training.ipynb` | Downloads and prepares the dataset in Colab and trains baseline-001 | [Colab training](../docs/guides/colab-training.md) |
| `PPE_Video_GPU_Ready.ipynb` | Runs the full video pipeline on a Colab GPU and compares it with the CPU | [Colab video testing](../docs/guides/colab-video-testing.md) |
| `PPE_Video_GPU_Benchmark.ipynb` | Identical copy under the older name, generated together so earlier links keep working | Same guide |

Each notebook checks the hash of the upload bundle it was built with. Rebuild the pair with
`scripts/build_colab.py` or `scripts/build_video_colab.py`. Clear outputs before committing.
