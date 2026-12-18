**Per moment** (every sampled moment, 2 per second)

| Setup | Moments | Accuracy | False alarms | Misses | Alert recall | Alert precision |
|---|---|---|---|---|---|---|
| Vision only | 1280 | 84% | 24 | 182 | 75% | 93% |
| Vision + LiDAR | 1280 | 88% | 22 | 127 | 85% | 94% |

**Position error** (1309 detected people matched to a human label; LiDAR measured 1162 of them, 89%)

| Position from | Median error ahead | 90th percentile | Median error sideways | Within 1 m |
|---|---|---|---|---|
| Camera estimate | 1.69 m | 9.73 m | 0.34 m | 36% |
| LiDAR measurement | 0.14 m | 0.79 m | 0.11 m | 91% |

(Compared on the same people: those LiDAR could measure.)
