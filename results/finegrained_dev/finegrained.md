**Per moment** (every sampled moment, 2 per second)

| Setup | Moments | Accuracy | False alarms | Misses | Alert recall | Alert precision |
|---|---|---|---|---|---|---|
| Vision only | 640 | 84% | 14 | 89 | 82% | 95% |
| Vision + LiDAR | 640 | 88% | 8 | 68 | 91% | 100% |

**Position error** (424 detected people matched to a human label; LiDAR measured 396 of them, 93%)

| Position from | Median error ahead | 90th percentile | Median error sideways | Within 1 m |
|---|---|---|---|---|
| Camera estimate | 1.49 m | 7.52 m | 0.29 m | 38% |
| LiDAR measurement | 0.12 m | 0.35 m | 0.08 m | 94% |

(Compared on the same people: those LiDAR could measure.)
