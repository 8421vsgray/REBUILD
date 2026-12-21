# Historical results

The following final-epoch mean ACC values at MR=0.8 cover seeds 1–5 under the settings listed below. The recorded runs predate the switch to cold starts on Handwritten, CCV20, Food101 and Reuters. Full run logs and checkpoints are not included.

| Dataset | Prior lock threshold in the recorded run | Other differences from current defaults | Mean ACC |
|---|---:|---|---:|
| Scene15 | 0.001 | None | 43.30% |
| Handwritten | Disabled | 8 GW steps, dropout 0.4, warm start | 87.82% |
| CCV20 | 0.1 | `l2-norm` normalization, warm start | 22.31% |
| Food101 | Disabled | Warm start | 45.01% |
| Reuters | 0.15 | Warm start | 55.59% |
