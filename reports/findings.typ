*Ant · held-out evaluation*

Exploratory replay checks only. These starts are excluded from the final tests.

#table(columns: (2fr, 1fr, 1fr, 1fr),
[Condition], [Arrived], [Mean steps], [Progress], [Original policy], [96.9%], [72.1], [3.921], [Zero commands], [3.1%], [968.8], [-0.067], [Random commands], [6.2%], [938.6], [-1.633], [Wrong target], [6.2%], [937.8], [-1.737])

Paired difference in arrival rate between the original and wrong-target conditions +90.6 percentage points (95% bootstrap interval +78.1 to +100.0). Starts already at the target: 1. The interval is approximate because each goal is reused for another trial's control. Wall time 74.9 s. Maximum motor discrepancy on the reference reset 0.

Reference comparison with Stable-Baselines3 2.0.0 and Gymnasium 0.29.0 and 0.29.1. On 2,293 archived decisions the historical NumPy actor exceeded 1e-06 on 34 decisions, with maximum error 3.15905e-06. With PyTorch the largest discrepancy across 18,344 motor values was 0. Maximum hidden-layer error was 0.

Original shared seed. 31 of 32 starts reached their target. Across 2,360 decisions, the maximum action discrepancy was 0. Exact moving-state replay passed on 31 starts and Farama replaced 30 goals after a step.

Separate body and goal seeds. 31 of 32 starts reached their target. Across 2,306 decisions, the maximum action discrepancy was 0. Exact moving-state replay passed on 31 starts and Farama replaced 30 goals after a step.

The two seed designs reuse body states. The simulator versions repeat the same cases. Rewards and joint states matched through first hit or timeout. At arrival the adapter kept the scored destination while Farama supplied a new one. These are engineering checks on PyTorch 2.16.0+cpu and MuJoCo 2.3.7.

The downloaded SafeTensors actor was compared separately on the corrected pilot. Across 2,306 decisions (18,448 commands) the maximum absolute error was 0. The standalone replay ended after 33 decisions at distance 0.1874.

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

Across 1,331 samples, mean CPU utilization was 57.7% and mean RAM use was 76.6%. Peak sampled RAM was 30.81 GiB. Mean GPU utilization was 64.6% and mean video memory use was 56.7%. Peak sampled video memory was 6.47 GiB. These readings include other applications and cover only the logged intervals.

Local Gemma 4 calibration failed, leaving the language evidence inconclusive. On 128 synthetic pairs, accuracy was 49.2% for the exact rule, 50.8% for its reversal and 53.1% without a description. Valid predictions numbered 384.

The reader audit checked 48 raw calibration requests. The server reported 5,525 to 5,539 prompt tokens. Gemma chose A on 50.8% of exact, 50.8% of reversed and 50.0% of undescribed comparisons. Always choosing A would also score 50% on this balanced calibration. The validity gates were kept as specified.

Keeping the example order fixed and reversing the exact rule left 122 of 128 answers unchanged. Without a description, the 16 batches yielded 1 distinct answer sequence(s). In 16 batches the answers alternated at every position. This pattern check was added after observing calibration.

In a separate exploratory check, the same reader received one pair per request. Exact accuracy was 68.8% (+19.5 percentage points relative to batching), reversed accuracy was 18.8% and accuracy without a rule was 39.84%. Reversing the rule changed 74 answers versus 6 with batching. The single-pair reader failed the same thresholds. This diagnostic leaves the original language result inconclusive.

With one pair, Gemma chose A on 54.7% of exact, 54.7% of reversed and 27.3% of undescribed pairs. Invalid positions numbered 0 in this diagnostic. The same poses were used. Prompt length, answer length and the position of each comparison changed together.

== Locked goal-reaching check

#block[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), [Condition], [Arrival], [Steps], [Progress], [Unhealthy], [Return], [Original], [99.6%], [51.3], [4.740], [4.3%], [874.0], [Zero], [2.7%], [972.7], [-0.013], [0.0%], [969.8], [Random], [7.4%], [930.2], [-0.745], [82.8%], [-473.1], [Wrong goal], [4.3%], [957.4], [-1.995], [3.5%], [-1760.1])
]

Across 256 starts the original policy gained +95.3 percentage points over the wrong goal (paired 95% interval +92.6 to +97.7). The competence check passed. 6 starts already met the arrival criterion. Steps include capped misses. Unhealthy means at least one unhealthy step. Goals are reused across conditions, so the paired interval is approximate. Continuing rewards can favor longer trips.

#figure(image("../docs/first-hits.svg", width: 100%), caption: [Both policies arrived on 11 starts. Only the correctly instructed actor arrived on 244, only the shuffled actor on 0, and neither on 1. Curves retain misses in the denominator.])

== H1 · Individual neurons versus rotations

Mean native skill 0.17588, mean rotated skill 0.11603. The difference was +0.05985 (95% interval +0.05096 to +0.07246). The registered advantage was supported. The lower limit exceeded the 0.02 practical margin. Rotation-bank standard deviation was 0.00119.

#block[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), [Layer], [Varying], [Native], [Rotated], [Gap], [Newly varying], [0], [256], [0.36835], [0.22998], [+0.13837], [0], [1], [252], [0.21809], [0.14784], [+0.07025], [0], [2], [250], [0.10828], [0.08098], [+0.02730], [3], [3], [167], [0.00879], [0.00531], [+0.00348], [4])
]

Each layer received equal weight. The interval resamples 256 starts and 32 rotation banks. Newly varying counts refer to previously constant units outside the primary score. The result is conditional on this checkpoint and tree family.

The offline check reproduced each native error from the archived trees and verified every rotation error file against the comparison matrix. Pooling within-start differences before division gave the same primary estimate and interval. Layer intervals below are pointwise descriptions with no separate hypothesis tests.

#block[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr), [Layer], [Gap], [Low 95%], [High 95%], [0], [+0.13837], [+0.12708], [+0.14647], [1], [+0.07025], [+0.05607], [+0.08627], [2], [+0.02730], [+0.01641], [+0.04210], [3], [+0.00348], [+0.00198], [+0.02056])
]

#figure(image("../docs/rule-effects.svg", width: 100%), caption: [The primary contrast is the equal-layer mean. Points to the right of zero favor individual neurons. The dashed line marks the prespecified practical margin for the overall estimate. Whiskers show paired bootstrap intervals.])

An exploratory check after seeing the layer results omitted one held-out start at a time. The overall difference ranged from +0.05954 to +0.06544. These are deletion ranges. The original estimate retains every start. The next table reports the largest shares of each layer's baseline squared error from one start and one coordinate, respectively. Worse counts native rules with negative test skill among units with a defined score.

#block[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), [Layer], [Trip share], [Unit share], [Unit ID], [Median skill], [Worse], [0], [4.3%], [1.0%], [72], [0.3660], [11/256], [1], [9.5%], [8.2%], [185], [0.2888], [18/252], [2], [18.6%], [5.5%], [24], [0.1898], [32/250], [3], [52.9%], [35.5%], [162], [0.0795], [38/167])
]

Zero-based start 70 accounted for the largest share in every layer. Of 925 native units with a defined score, 99 were worse than predicting their discovery means. Equal weighting of trips does not constrain the size of a standardized response within each trip.

== Secondary rule comparisons

Each predictor is fitted separately. Removing the goal hides the two offsets from the tree only. The policy still sees them. The body-frame tree uses torso-relative velocity and goal direction. Short formulas use at most two terms. Each comparison uses the first rotation banks from the primary analysis. These are descriptive checks.

#block[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), [Predictor], [Native], [Rotated], [Gap], [Low 95%], [High 95%], [Depth 2], [0.14048], [0.08688], [0.05360], [0.04562], [0.06381], [Depth 3], [0.17588], [0.11601], [0.05987], [0.05121], [0.07194], [Depth 4], [0.19969], [0.13935], [0.06035], [0.05085], [0.07314], [No goal], [0.14680], [0.09880], [0.04800], [0.04022], [0.05931], [Body frame], [0.16863], [0.11273], [0.05590], [0.04713], [0.06762], [Symbolic], [0.14516], [0.09499], [0.05017], [0.04495], [0.06330], [Linear], [0.24956], [0.24956], [0.00000], [0.00000], [0.00000], [Discovery mean], [0.00000], [0.00000], [0.00000], [0.00000], [0.00000])
]

These descriptive checks use 4 rotation banks. On layer zero, skill was 0.36835 for the pretrained features and 0.45200 for random rectified features. Difference -0.08365 (95% interval -0.10692 to -0.06605). The mean absolute activation-frequency mismatch was 0.000054. These controls cannot isolate the effect of training.

#figure(image("../docs/feature-controls.svg",width:100%), caption: [First-layer comparisons for depth-three trees. Rotation preserves every learned response up to a change of basis. Random rectified features project the physical input in new directions with thresholds chosen to match discovery activation frequencies.])

The linear fit can use every input. An orthogonal change of the output coordinates must preserve its total squared error. The largest relative discrepancy across trips was 8.69e-16. The depth-three outcomes also matched the corresponding primary scores. We independently replayed the full-precision formulas on the original test observations.

== Validation of short formulas

Accept the smallest expression within 0.01 discovery variances of the lowest validation error for that coordinate. The table shows mean validation squared error for each size across the varying neurons and the numbers selecting each size. A two-term expression can include products and absolute values. The discovery-constant neurons retain their original constants separately.

#block[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr), [Layer], [Constant], [One term], [Two terms], [Selected counts], [0], [1.5699], [1.3726], [1.2801], [22 / 15 / 219], [1], [44.2226], [44.0717], [43.7767], [33 / 28 / 191], [2], [18.1176], [17.9930], [17.9554], [42 / 11 / 197], [3], [9.4107], [9.4732], [9.4112], [49 / 20 / 98])
]

#figure(image("../docs/goal-response-discovery.png", width: 100%), caption: [Discovery control diagnostic across 32 paired starts. After five decisions the sustained goal change minus the one-action pulse was -0.021141 simulator units (pointwise paired 95% interval -0.036823 to -0.004269). The discovery endpoint was known when this time course was added. The original five-decision test and candidate set are unchanged.])
