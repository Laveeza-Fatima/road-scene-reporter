# Data in this folder

`ground_truth.json`, `splits.json` and `events/*.jsonl` are derived from the
**Argoverse 2 Sensor Dataset** (validation split):

> B. Wilson et al., "Argoverse 2: Next Generation Datasets for Self-Driving Perception and Forecasting",
> NeurIPS Datasets and Benchmarks, 2021. https://www.argoverse.org

Argoverse 2 is licensed under **CC BY-NC-SA 4.0**, so these derived files are shared under the same
licence (non-commercial, attribution, share-alike). Raw images and LiDAR sweeps are not stored in this
repository; `python -m road_reporter prepare` downloads them from the public AWS bucket.
