# Engineering pilot · 32 starts

Exploratory replay checks only. These starts are excluded from the final tests.

| Condition | Arrived | Mean steps | Progress |
| --- | ---: | ---: | ---: |
| Original policy | 96.9% | 71.7 | 3.919 |
| Zero commands | 3.1% | 968.8 | -0.067 |
| Random commands | 6.2% | 938.6 | -1.633 |
| Wrong target | 6.2% | 937.8 | -1.824 |

Paired difference in arrival rate between the original and wrong-target conditions +90.6 percentage points (95% bootstrap interval +78.1 to +100.0). Starts already at the target: 1. The interval is approximate because each goal is reused for another trial's control. Wall time 59.9 s. Maximum motor discrepancy on the reference reset 4.17e-07.

Paired pilot replays across 2 starts. No-change and whole-layer action checks passed. Tested 16 single-unit swaps per direction. Mean signed displacement after five decisions was -0.01182 for the layer pulse and -0.04930 for the sustained goal change. Positive values indicate movement toward the donor relative to the unchanged path.

Discovery produced 921 varying responses and 103 constant responses. The paired discovery screen covers 1024 neurons. Valid Qwen discovery descriptions available at this snapshot: 0 of 1024. Pilot replies are excluded. Discovery effects are exploratory.

Local Qwen 3.5 pilot via llama.cpp. 3 of 3 replies finished normally, averaging 3.42 seconds per call. Completion does not measure explanation accuracy.

[Design and interpretation](preregistration.md)
