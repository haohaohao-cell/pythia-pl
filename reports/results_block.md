**Out-of-sample: 3,114 matches, 9 seasons (2018-19 → 2026-27).** Lower log loss is better.

| Model | Log loss | Brier | RPS | Accuracy |
| --- | --- | --- | --- | --- |
| Closing line (de-vigged) | 0.9587 | 0.5679 | 0.1957 | 0.5475 |
| Blend (Elo + DC + GBDT) | 0.9786 | 0.5817 | 0.2022 | 0.5305 |
| Elo + softmax | 0.9809 | 0.5830 | 0.2027 | 0.5321 |
| Gradient boosting | 0.9923 | 0.5901 | 0.2055 | 0.5244 |
| Dixon-Coles | 0.9961 | 0.5936 | 0.2080 | 0.5112 |
| Base rates | 1.0690 | 0.6471 | 0.2338 | 0.4374 |

Gap to the closing line: **+0.0199** log loss (95% CI +0.0138 to +0.0264). Not statistically distinguishable from the market — by design.

| Club | Projected pts | Title | Top 4 | Relegated |
| --- | --- | --- | --- | --- |
| Arsenal | 80.86 | 79.0% | 99.7% | 0.0% |
| Man City | 73.38 | 17.6% | 94.8% | 0.0% |
| Brighton | 65.07 | 1.7% | 61.8% | 0.0% |
| Liverpool | 62.73 | 0.8% | 45.6% | 0.0% |
| Brentford | 61.79 | 0.6% | 39.7% | 0.0% |
| Hull | 57.77 | 0.1% | 17.8% | 0.0% |