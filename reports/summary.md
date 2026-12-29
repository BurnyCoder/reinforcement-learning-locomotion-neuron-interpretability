# Ant discovery · exploratory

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

The discovery screen selected 4 candidates on 32 paired starts. Each estimate uses the same data that selected its layer maximum. These magnitudes are optimistically selected and require fresh controls.

Layer 0, neuron 99. Mean signed shift +0.001316 simulator units.

Layer 1, neuron 216. Mean signed shift +0.002891 simulator units.

Layer 2, neuron 243. Mean signed shift +0.003170 simulator units.

Layer 3, neuron 34. Mean signed shift +0.002682 simulator units.

Across discovery starts the whole-layer pulse averaged +0.009308 and the sustained goal change averaged -0.011833. This short horizon may be insensitive to turning. Indices start at zero.

Local Qwen 3.5 pilot via llama.cpp. 3 of 3 replies finished normally, averaging 3.42 seconds per call. Completion does not measure explanation accuracy.

Local Qwen 3.5 pilot via Ollama. 4 of 4 replies finished normally, averaging 60.66 seconds per call. Completion does not measure explanation accuracy.

Across 88 machine-wide samples, mean CPU utilization was 40.0% and peak sampled RAM use was 26.52 GiB. Peak sampled GPU memory was 6.01 GiB and mean GPU utilization was 19.6%. These readings include other applications and cover only the logged intervals.

[Design and interpretation](preregistration.md)
