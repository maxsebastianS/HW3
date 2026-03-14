# MLOps Homework 3: DVC-Based Spam Detection Pipeline

## Experiment Results

### Experiment Summary

Three experiments were conducted to optimize the spam detection model using DVC and parameter tuning:

| Experiment | max_features | n_estimators | Accuracy | Precision | Recall | AUC |
|---|---|---|---|---|---|---|
| **Baseline** | 50 | 25 | 0.9500 | 0.8976 | 0.7308 | 0.9336 |
| **Exp 1** | 100 | 50 | 0.9582 | 0.9231 | 0.7692 | 0.9460 |
| **Exp 2** (Best) | 150 | 100 | **0.9628** | **0.9675** | 0.7628 | **0.9542** |

### Best Model: Experiment 2
- **Accuracy**: 96.28%
- **Precision**: 96.75%
- **Recall**: 76.28%
- **AUC**: 0.9542
