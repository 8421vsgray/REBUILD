# Historical results

The following final-epoch mean ACC values at MR=0.8 cover seeds 1–5 under the settings listed below. Full run logs and checkpoints are not included.

| Dataset | Prior lock threshold in the recorded run | Other differences from current defaults | Mean ACC |
|---|---:|---|---:|
| Scene15 | 0.001 | Cold start | 43.30% |
| Handwritten | Disabled | 8 GW steps, dropout 0.4 | 87.82% |
| CCV20 | 0.1 | `l2-norm` normalization | 22.31% |
| Food101 | Disabled | None | 45.01% |
| Reuters | 0.15 | None | 55.59% |
