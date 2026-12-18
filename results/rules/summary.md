| Setup | Correct | Accuracy | False alarms | Misses | Alert recall | Alert precision |
|---|---|---|---|---|---|---|
| Vision only | 32/40 | 80% | 5 | 3 | 95% | 95% |
| Vision + LiDAR | 32/40 | 80% | 6 | 2 | 95% | 90% |

Alert recall/precision: medium or high treated as "raise an alert".

**Vision only**: confusion matrix (rows = truth, columns = predicted)

| truth \ predicted | none | low | medium | high |
|---|---|---|---|---|
| none | 6 | 3 | 1 | 0 |
| low | 1 | 9 | 0 | 0 |
| medium | 0 | 1 | 8 | 1 |
| high | 0 | 0 | 1 | 9 |

**Vision + LiDAR**: confusion matrix (rows = truth, columns = predicted)

| truth \ predicted | none | low | medium | high |
|---|---|---|---|---|
| none | 6 | 3 | 1 | 0 |
| low | 1 | 8 | 1 | 0 |
| medium | 0 | 1 | 8 | 1 |
| high | 0 | 0 | 0 | 10 |
