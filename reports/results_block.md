**Out-of-sample: 3,094 matches, 9 seasons (2018-19 → 2026-27).** Lower log loss is better.

| Model | Log loss | Brier | RPS | Accuracy |
| --- | --- | --- | --- | --- |
| Closing line (de-vigged) | 0.9578 | 0.5674 | 0.1958 | 0.5485 |
| Blend (Elo + DC + GBDT) | 0.9783 | 0.5815 | 0.2024 | 0.5310 |
| Elo + softmax | 0.9802 | 0.5825 | 0.2028 | 0.5330 |
| Gradient boosting | 0.9933 | 0.5906 | 0.2058 | 0.5229 |
| Dixon-Coles | 0.9958 | 0.5934 | 0.2082 | 0.5120 |
| Base rates | 1.0687 | 0.6469 | 0.2341 | 0.4373 |

Gap to the closing line: **+0.0206** log loss (95% CI +0.0142 to +0.0266). Not statistically distinguishable from the market — by design.

| Club | Projected pts | Title | Top 4 | Relegated |
| --- | --- | --- | --- | --- |
| Arsenal | 82.88 | 84.4% | 99.8% | 0.0% |
| Man City | 72.76 | 11.6% | 91.5% | 0.0% |
| Brighton | 66.22 | 1.9% | 64.7% | 0.0% |
| Liverpool | 64.62 | 1.2% | 54.0% | 0.0% |
| Brentford | 62.01 | 0.6% | 36.7% | 0.0% |
| Bournemouth | 59.73 | 0.2% | 24.4% | 0.0% |