# TrueClick Model Evaluation Report

## Metrics

- **ROC-AUC**: 0.9458
- **PR-AUC**: 0.9805
- **F1 Score**: 0.9273
- **Precision**: 0.9036
- **Recall**: 0.9524
- **Precision @ 90% Recall**: 0.9355
- **Recall @ 95% Precision**: 0.8565
- **Optimal Threshold (F1)**: 0.60

## Per-Traffic-Type Performance

| traffic_type   |   count |   actual_valid_pct |   predicted_valid_pct |   precision |   recall |       f1 |
|:---------------|--------:|-------------------:|----------------------:|------------:|---------:|---------:|
| click_farm     |    1647 |                  0 |              31.694   |           0 | 0        | 0        |
| disposable     |     141 |                  0 |               0.70922 |           0 | 0        | 0        |
| legitimate     |   11338 |                100 |              95.2373  |           1 | 0.952373 | 0.975605 |
| scanner_bot    |    2054 |                  0 |              30.6232  |           0 | 0        | 0        |

## Plots

All saved to `outputs/model_plots/`:

- roc_curve.png
- precision_recall_curve.png
- confusion_matrix.png
- feature_importance.png
- shap_summary.png
- shap_dependence_*.png
- threshold_analysis.png
- learning_curves.png