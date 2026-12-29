# Ant · held-out evaluation

Exploratory replay checks only. These starts are excluded from the final tests.

| Condition | Arrived | Mean steps | Progress |
| --- | ---: | ---: | ---: |
| Original policy | 96.9% | 72.1 | 3.921 |
| Zero commands | 3.1% | 968.8 | -0.067 |
| Random commands | 6.2% | 938.6 | -1.633 |
| Wrong target | 6.2% | 937.8 | -1.737 |

Paired difference in arrival rate between the original and wrong-target conditions +90.6 percentage points (95% bootstrap interval +78.1 to +100.0). Starts already at the target: 1. The interval is approximate because each goal is reused for another trial's control. Wall time 74.9 s. Maximum motor discrepancy on the reference reset 0.

Reference comparison with Stable-Baselines3 2.0.0 and Gymnasium 0.29.0 and 0.29.1. On 2,293 archived decisions the historical NumPy actor exceeded 1e-06 on 34 decisions, with maximum error 3.15905e-06. With PyTorch the largest discrepancy across 18,344 motor values was 0. Maximum hidden-layer error was 0.

Original shared seed. 31 of 32 starts reached their target. Across 2,360 decisions, the maximum action discrepancy was 0. Exact moving-state replay passed on 31 starts and Farama replaced 30 goals after a step.

Separate body and goal seeds. 31 of 32 starts reached their target. Across 2,306 decisions, the maximum action discrepancy was 0. Exact moving-state replay passed on 31 starts and Farama replaced 30 goals after a step.

The two seed designs reuse body states. The simulator versions repeat the same cases. Rewards and joint states matched through first hit or timeout. At arrival the adapter kept the scored destination while Farama supplied a new one. These are engineering checks on PyTorch 2.16.0+cpu and MuJoCo 2.3.7.

The downloaded SafeTensors actor was compared separately on the corrected pilot. Across 2,306 decisions (18,448 commands) the maximum absolute error was 0. The standalone replay ended after 33 decisions at distance 0.1874.

[Reference runs and numerical correction](../docs/reference.md)

Paired pilot replays across 2 starts. No-change and whole-layer action checks passed. Tested 16 single-unit swaps per direction. Mean signed displacement after five decisions was -0.01182 for the layer pulse and -0.04930 for the sustained goal change. Positive values indicate movement toward the donor relative to the unchanged path.

Discovery produced 925 varying responses and 99 constant responses. The paired discovery screen covers 1024 neurons. Valid Qwen discovery descriptions available at this snapshot: 1024 of 1024. Pilot replies are excluded. Discovery effects are exploratory.

The discovery screen selected 4 candidates on 32 paired starts. Each estimate uses the same data that selected its layer maximum. These magnitudes are optimistically selected and require fresh controls.

Layer 0, neuron 99. Mean signed shift +0.001316 simulator units.

Layer 1, neuron 216. Mean signed shift +0.002891 simulator units.

Layer 2, neuron 243. Mean signed shift +0.003170 simulator units.

Layer 3, neuron 34. Mean signed shift +0.002682 simulator units.

Across discovery starts the whole-layer pulse averaged +0.009308 and the sustained goal change averaged -0.011833. This short horizon may be insensitive to turning. Indices start at zero.

Qwen 3.5 produced 2,048 of 2,048 discovery replies. 1,024 native and 1,024 control descriptions had all three required fields. Of these, 582 exceeded the requested 60 words by whitespace count. All responses are retained. Format checks do not measure prediction quality. Mean request time was 2.72 seconds, excluding loading and input preparation.

The input audit reconstructed 2,048 writer prompts from 7,470 sampled discovery states. In 981 prompts, adjacent activity bands shared a boundary value. Tied examples can make a proposed response rule ambiguous. The audited prefix included 198 constant targets and 336 targets above their minimum on at most one tenth of the sampled frames. The original selection and tie handling were retained.

The longest validation pose repeated across an eight-pair text stress check with the longest audited description used 5,764 tokenizer IDs. The local request budget was 8,192 tokens including up to 256 output tokens. This estimate excludes chat formatting and uses the separately released tokenizer.

Across 632 samples, mean CPU utilization was 60.4% and mean RAM use was 76.8%. Peak sampled RAM was 30.81 GiB. Mean GPU utilization was 69.2% and mean video memory use was 66.0%. Peak sampled video memory was 6.47 GiB. These readings include other applications and cover only the logged intervals.

Local Gemma 4 calibration failed, leaving the language evidence inconclusive. On 128 synthetic pairs, accuracy was 49.2% for the exact rule, 50.8% for its reversal and 53.1% without a description. Valid predictions numbered 384.

The reader audit checked 48 raw calibration requests. The server reported 5,525 to 5,539 prompt tokens. Gemma chose A on 50.8% of exact, 50.8% of reversed and 50.0% of undescribed comparisons. Always choosing A would also score 50% on this balanced calibration. The validity gates were kept as specified.

Keeping the example order fixed and reversing the exact rule left 122 of 128 answers unchanged. Without a description, the 16 batches yielded 1 distinct answer sequence(s). In 16 batches the answers alternated at every position. This pattern check was added after observing calibration.

In a separate exploratory check, the same reader received one pair per request. Exact accuracy was 68.8% (+19.5 percentage points relative to batching), reversed accuracy was 18.8% and accuracy without a rule was 39.84%. Reversing the rule changed 74 answers versus 6 with batching. The single-pair reader failed the same thresholds. This diagnostic leaves the original language result inconclusive.

With one pair, Gemma chose A on 54.7% of exact, 54.7% of reversed and 27.3% of undescribed pairs. Invalid positions numbered 0 in this diagnostic. The same poses were used. Prompt length, answer length and the position of each comparison changed together.

## Locked goal-reaching check

| Condition | Arrival | Steps | Progress | Unhealthy | Return |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 99.6% | 51.3 | 4.740 | 4.3% | 874.0 |
| Zero | 2.7% | 972.7 | -0.013 | 0.0% | 969.8 |
| Random | 7.4% | 930.2 | -0.745 | 82.8% | -473.1 |
| Wrong goal | 4.3% | 957.4 | -1.995 | 3.5% | -1760.1 |

Across 256 starts the original policy gained +95.3 percentage points over the wrong goal (paired 95% interval +92.6 to +97.7). The competence check passed. 6 starts already met the arrival criterion. Steps include capped misses. Unhealthy means at least one unhealthy step. Goals are reused across conditions, so the paired interval is approximate. Continuing rewards can favor longer trips.

![Fraction arriving by each decision](../docs/first-hits.svg)

Both policies arrived on 11 starts. Only the correctly instructed actor arrived on 244, only the shuffled actor on 0, and neither on 1. Curves retain misses in the denominator.

[Natural trips](../results/ant-sb3/test/) · [All measured units](../docs/data.json) · [Frozen inputs](../results/ant-sb3/freeze.json)

![Goal response over five decisions, discovery](../docs/goal-response-discovery.png)

Discovery control diagnostic across 32 paired starts. After five decisions the sustained goal change minus the one-action pulse was -0.021141 simulator units (pointwise paired 95% interval -0.036823 to -0.004269). The discovery endpoint was known when this time course was added. The original five-decision test and candidate set are unchanged.

[Design and interpretation](preregistration.md)
