# 20-seed synthetic comparison

These figures are from `backend/scripts/seed_benchmark.py`. GraphSAGE used 60 epochs. Thresholds were selected on validation accounts only. Ring ids chose the ring-holdout split and were not model features. The results describe the planted simulation. They are not banking accuracy.

Seeds 1 through 20. The easy preset is the original generator. The standard preset is the default demo.

## Held-out account split

| Preset | Model | Precision mean | Precision worst | Recall mean | Recall worst | PR-AUC mean | PR-AUC worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| easy | GraphSAGE | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| easy | Random Forest | 0.9340 | 0.8000 | 0.8488 | 0.2857 | 0.9752 | 0.8917 |
| standard | GraphSAGE | 0.9437 | 0.6667 | 0.8217 | 0.5000 | 0.9525 | 0.7909 |
| standard | Random Forest | 0.5215 | 0.1667 | 0.6100 | 0.2000 | 0.6550 | 0.2794 |

On standard seeds 1, 2, and 19, the Random Forest recall was higher than GraphSAGE recall. The mean comparison still favored GraphSAGE. No model or generator setting was changed after seeing these scores.

## Ring holdout

| Preset | Model | Precision mean | Precision worst | Recall mean | Recall worst | PR-AUC mean | PR-AUC worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| easy | GraphSAGE | 1.0000 | 1.0000 | 0.9938 | 0.8750 | 1.0000 | 1.0000 |
| easy | Random Forest | 0.9833 | 0.8889 | 0.8750 | 0.5000 | 0.9959 | 0.9318 |
| standard | GraphSAGE | 1.0000 | 1.0000 | 0.8149 | 0.2222 | 0.9936 | 0.9429 |
| standard | Random Forest | 0.9487 | 0.6667 | 0.5692 | 0.1111 | 0.9240 | 0.7028 |

Per-seed rows are in `seed_benchmark.json`.
