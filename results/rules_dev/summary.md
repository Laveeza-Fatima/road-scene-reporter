| Setup | Correct | Accuracy | False alarms | Misses | Alert recall | Alert precision |
|---|---|---|---|---|---|---|
| Vision only | 19/20 | 95% | 0 | 1 | 100% | 100% |
| Vision + LiDAR | 19/20 | 95% | 0 | 1 | 100% | 100% |

Alert recall/precision: medium or high treated as "raise an alert".

**Vision only**: confusion matrix (rows = truth, columns = predicted)

| truth \ predicted | none | low | medium | high |
|---|---|---|---|---|
| none | 5 | 0 | 0 | 0 |
| low | 1 | 4 | 0 | 0 |
| medium | 0 | 0 | 5 | 0 |
| high | 0 | 0 | 0 | 5 |

**Vision + LiDAR**: confusion matrix (rows = truth, columns = predicted)

| truth \ predicted | none | low | medium | high |
|---|---|---|---|---|
| none | 5 | 0 | 0 | 0 |
| low | 1 | 4 | 0 | 0 |
| medium | 0 | 0 | 5 | 0 |
| high | 0 | 0 | 0 | 5 |
