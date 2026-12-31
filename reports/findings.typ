*Ant · neuron comparisons complete*

Exploratory replay checks only. These starts are excluded from the final tests.

#table(columns: (2fr, 1fr, 1fr, 1fr),
[Condition], [Arrived], [Mean steps], [Progress], [Original policy], [96.9%], [72.1], [3.921], [Zero commands], [3.1%], [968.8], [-0.067], [Random commands], [6.2%], [938.6], [-1.633], [Wrong target], [6.2%], [937.8], [-1.737])

Paired difference in arrival rate between the original and wrong-target conditions +90.6 percentage points (95% bootstrap interval +78.1 to +100.0). Starts already at the target: 1. The interval is approximate because each goal is reused for another trial's control. Wall time 74.9 s. Maximum motor discrepancy on the reference reset 0.

Reference comparison with Stable-Baselines3 2.0.0 and Gymnasium 0.29.0 and 0.29.1. On 2,293 archived decisions the historical NumPy actor exceeded 1e-06 on 34 decisions, with maximum error 3.15905e-06. With PyTorch the largest discrepancy across 18,344 motor values was 0. Maximum hidden-layer error was 0.

Original shared seed. 31 of 32 starts reached their target. Across 2,360 decisions, the maximum action discrepancy was 0. Exact moving-state replay passed on 31 starts and Farama replaced 30 goals after a step.

Separate body and goal seeds. 31 of 32 starts reached their target. Across 2,306 decisions, the maximum action discrepancy was 0. Exact moving-state replay passed on 31 starts and Farama replaced 30 goals after a step.

The two seed designs reuse body states. The simulator versions repeat the same cases. Rewards and joint states matched through first hit or timeout. At arrival the adapter kept the scored destination while Farama supplied a new one. These are engineering checks on PyTorch 2.16.0+cpu and MuJoCo 2.3.7.

The downloaded SafeTensors actor was compared separately on the corrected pilot. Across 2,306 decisions (18,448 commands) the maximum absolute error was 0. The standalone replay ended after 33 decisions at distance 0.1874.

Paired test replays across 128 starts. No-change and whole-layer action checks passed. Tested 1024 single-unit swaps per direction. Mean signed displacement after five decisions was +0.00702 for the layer pulse and -0.01280 for the sustained goal change. Positive values indicate movement toward the donor relative to the unchanged path.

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

Across 1,924 samples, mean CPU utilization was 50.9% and mean RAM use was 75.9%. Peak sampled RAM was 30.81 GiB. Mean GPU utilization was 63.2% and mean video memory use was 54.4%. Peak sampled video memory was 6.47 GiB. These readings include other applications and cover only the logged intervals.

Local Gemma 4 calibration failed, leaving the language evidence inconclusive. On 128 synthetic pairs, accuracy was 49.2% for the exact rule, 50.8% for its reversal and 53.1% without a description. Valid predictions numbered 384.

The reader audit checked 48 raw calibration requests. The server reported 5,525 to 5,539 prompt tokens. Gemma chose A on 50.8% of exact, 50.8% of reversed and 50.0% of undescribed comparisons. Always choosing A would also score 50% on this balanced calibration. The validity gates were kept as specified.

Keeping the example order fixed and reversing the exact rule left 122 of 128 answers unchanged. Without a description, the 16 batches yielded 1 distinct answer sequence(s). In 16 batches the answers alternated at every position. This pattern check was added after observing calibration.

In a separate exploratory check, the same reader received one pair per request. Exact accuracy was 68.8% (+19.5 percentage points relative to batching), reversed accuracy was 18.8% and accuracy without a rule was 39.84%. Reversing the rule changed 74 answers versus 6 with batching. The single-pair reader failed the same thresholds. This diagnostic leaves the original language result inconclusive.

With one pair, Gemma chose A on 54.7% of exact, 54.7% of reversed and 27.3% of undescribed pairs. Invalid positions numbered 0 in this diagnostic. The same poses were used. Prompt length, answer length and the position of each comparison changed together.

== Locked goal-reaching check

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Condition], [Arrival], [Steps], [Progress], [Unhealthy], [Return], [Original], [99.6%], [51.3], [4.740], [4.3%], [874.0], [Zero], [2.7%], [972.7], [-0.013], [0.0%], [969.8], [Random], [7.4%], [930.2], [-0.745], [82.8%], [-473.1], [Wrong goal], [4.3%], [957.4], [-1.995], [3.5%], [-1760.1])
]

Across 256 starts the original policy gained +95.3 percentage points over the wrong goal (paired 95% interval +92.6 to +97.7). The competence check passed. 6 starts already met the arrival criterion. Steps include capped misses. Unhealthy means at least one unhealthy step. Goals are reused across conditions, so the paired interval is approximate. The fixed bonus accrues on every step, including unhealthy ones. A longer trip can therefore earn more reward despite missing the goal.

#figure(image("../docs/first-hits.svg", width: 100%), caption: [Both policies arrived on 11 starts. Only the correctly instructed actor arrived on 244, only the shuffled actor on 0, and neither on 1. Curves retain misses in the denominator.])

== H1 · Individual neurons versus rotations

Mean native skill 0.17588, mean rotated skill 0.11603. The difference was +0.05985 (95% interval +0.05096 to +0.07246). The registered advantage was supported. The lower limit exceeded the 0.02 practical margin. Rotation-bank standard deviation was 0.00119.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Layer], [Varying], [Native], [Rotated], [Gap], [Newly varying], [0], [256], [0.36835], [0.22998], [+0.13837], [0], [1], [252], [0.21809], [0.14784], [+0.07025], [0], [2], [250], [0.10828], [0.08098], [+0.02730], [3], [3], [167], [0.00879], [0.00531], [+0.00348], [4])
]

Each layer received equal weight. The interval resamples 256 starts and 32 rotation banks. Newly varying counts refer to previously constant units outside the primary score. The result is conditional on this checkpoint and tree family.

The offline check reproduced each native error from the archived trees and verified every rotation error file against the comparison matrix. Pooling within-start differences before division gave the same primary estimate and interval. Layer intervals below are pointwise descriptions with no separate hypothesis tests.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Layer], [Gap], [Low 95%], [High 95%], [0], [+0.13837], [+0.12708], [+0.14647], [1], [+0.07025], [+0.05607], [+0.08627], [2], [+0.02730], [+0.01641], [+0.04210], [3], [+0.00348], [+0.00198], [+0.02056])
]

#figure(image("../docs/rule-effects.svg", width: 100%), caption: [The primary contrast is the equal-layer mean. Points to the right of zero favor individual neurons. The dashed line marks the prespecified practical margin for the overall estimate. Whiskers show paired bootstrap intervals.])

An exploratory check after seeing the layer results omitted one held-out start at a time. The overall difference ranged from +0.05954 to +0.06544. These are deletion ranges. The original estimate retains every start. The next table reports the largest shares of each layer's baseline squared error from one start and one coordinate, respectively. Worse counts native rules with negative test skill among units with a defined score.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Layer], [Trip share], [Unit share], [Unit ID], [Median skill], [Worse], [0], [4.3%], [1.0%], [72], [0.3660], [11/256], [1], [9.5%], [8.2%], [185], [0.2888], [18/252], [2], [18.6%], [5.5%], [24], [0.1898], [32/250], [3], [52.9%], [35.5%], [162], [0.0795], [38/167])
]

Zero-based start 70 accounted for the largest share in every layer. Of 925 native units with a defined score, 99 were worse than predicting their discovery means. Equal weighting of trips does not constrain the size of a standardized response within each trip.

== H2 · Blind description test

Calibration failed. All language comparisons remain inconclusive, including positive estimates.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Targets], [Actual], [Shuffled], [Absent], [Untied], [Valid], [Neurons], [50.168%], [50.158%], [50.159%], [50.492%], [100.000%], [Rotation panel], [49.872%], [49.862%], [49.863%], [49.858%], [100.000%])
]

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Targets], [Patterns], [Mode], [Match], [First], [Null], [Gain], [Neurons], [7], [98.535%], [98.535%], [50.012%], [50.463%], [0.030%], [Rotation panel], [5], [99.414%], [99.414%], [50.009%], [49.847%], [0.011%])
]

The audit verified 8,557 reader requests against the source poses and raw choices. Each pattern is one complete answer sequence on 32 common pairs. Mode gives the share with the most frequent sequence, Match the share identical to the absent-description sequence and First the frequency of A. Null and Gain are the shuffled accuracy and absolute accuracy gain on untied pairs only. Repeated answers alone cannot identify what prompted a choice.

With no description, the common sequence was ABABABABABABABABABABABABABABABAB. 1,009 of 1,024 native targets matched the full sequence (44 of 32,768 individual answers differed) and 1,018 of 1,024 rotation targets matched the full sequence (17 of 32,768 individual answers differed).

#figure(image("../docs/reader-patterns.svg", width: 100%), caption: [The share choosing A across targets at each question, with half credit for ties in the reference ordering. Each dashed boundary starts a new request. The last row shows the answer without any description. The observations vary with the question, so this display cannot isolate a position effect.])

The realized choices alone bound the absolute gain over the same shuffles, for any answer key. The limits were 0.266 percentage points for native targets and 0.103 for the rotation panel. This exploratory calculation describes how much predictions vary with the assignment. It cannot evaluate a different reader.

Each batch uses one generated answer array, so errors within it can be dependent. Omitting each of the 4 common batches in turn gave gains ranging from +0.006 to +0.014 percentage points for neurons and from -0.007 to +0.021 for the rotation panel. These are descriptive deletion ranges. The registered intervals resample pairs and can understate uncertainty from dependence within a batch.

Neurons gain contrast +0.0101 percentage points (95% interval -0.0041 to +0.0250). The decision was inconclusive.

Rotation panel gain contrast +0.0100 percentage points (95% interval -0.0076 to +0.0313). The decision was inconclusive.

Neuron minus rotation gain contrast +0.0001 percentage points (95% interval -0.0210 to +0.0201). The decision was inconclusive.

Neurons included 21,594 exact tied comparisons. Reversed descriptions covered 4 targets with accuracy 42.188%. Active versus quiet pairs covered 329 targets with mean accuracy 49.793%.

Rotation panel included 3,168 exact tied comparisons. Reversed descriptions covered 4 targets with accuracy 46.094%. Active versus quiet pairs covered 0 targets with mean accuracy —.

Of 336 eligible native targets, 329 had at least one active versus quiet comparison. The other 7 had none. The mean weights each scored target equally across 2,417 pairs in total.

The comparison reuses common observation pairs and resamples whole pairs. Ties receive half credit. Invalid predictions receive zero. Discovery-constant placeholders stay in both inventories. Only varying coordinates were mixed. The two diagnostic panels cover subsets of targets.

== H3 · Paired intervention test

Of 4 preselected candidates, 0 met all steering criteria. A positive shift is a displacement component along the direction of the donor contrast. A nonpositive lower limit fails the positive-effect test.

Sustained donor goal gave a mean shift of -0.012801 (95% interval -0.026697 to +0.001358) after five decisions.

One-action layer swap gave a mean shift of +0.007016 (95% interval -0.000085 to +0.014521) after five decisions.

At least one early positive control lacked a positive lower bound. This short horizon can miss a later turn. An inconclusive steering result cannot exclude later control.

#figure(image("../docs/steering-effects.svg",width:100%), caption: [Each group shows the candidate swap relative to the original path, then minus the peer and matched random directional effects. The lines show unadjusted intervals. The tables give the simultaneous one-sided lower bounds for decisions.])

The offline check recovered the frozen candidates, peer groups and shuffled rules, then reproduced all 16 contrasts and their lower limits with 10,000 paired draws. The maximum absolute discrepancy between a random edit's realized length and the intended neuron change was 9.54e-07 activation units.

#block(breakable: false)[
Layer 0, neuron 99 predicted the response-change sign with 50.0% accuracy versus 50.2% shuffled. Joint inactivity occurred on 0 starts. Steering criteria unmet.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Contrast], [Mean], [Low 95%], [High 95%], [Adjusted low], [Nonzero], [Sign gain], [-0.002422], [-0.004141], [-0.000742], [-0.004883], [113], [Shift], [-0.000420], [-0.001312], [+0.000401], [-0.001745], [128], [Over peers], [+0.000264], [-0.000571], [+0.001121], [-0.000949], [128], [Over random], [-0.000282], [-0.001149], [+0.000499], [-0.001570], [128])
]
]

#block(breakable: false)[
Layer 1, neuron 216 predicted the response-change sign with 78.5% accuracy versus 51.2% shuffled. Joint inactivity occurred on 42 starts. Steering criteria unmet.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Contrast], [Mean], [Low 95%], [High 95%], [Adjusted low], [Nonzero], [Sign gain], [+0.273125], [+0.230469], [+0.314337], [+0.213486], [86], [Shift], [-0.000290], [-0.001801], [+0.001157], [-0.002423], [86], [Over peers], [-0.000719], [-0.002180], [+0.000654], [-0.002782], [128], [Over random], [+0.000019], [-0.001144], [+0.001174], [-0.001624], [86])
]
]

#block(breakable: false)[
Layer 2, neuron 243 predicted the response-change sign with 72.3% accuracy versus 49.6% shuffled. Joint inactivity occurred on 55 starts. Steering criteria unmet.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Contrast], [Mean], [Low 95%], [High 95%], [Adjusted low], [Nonzero], [Sign gain], [+0.226289], [+0.182616], [+0.270001], [+0.166523], [73], [Shift], [+0.000202], [-0.001293], [+0.001671], [-0.001853], [73], [Over peers], [+0.000167], [-0.001016], [+0.001313], [-0.001502], [128], [Over random], [-0.000121], [-0.001349], [+0.001132], [-0.001793], [73])
]
]

#block(breakable: false)[
Layer 3, neuron 34 predicted the response-change sign with 71.9% accuracy versus 50.3% shuffled. Joint inactivity occurred on 52 starts. Steering criteria unmet.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Contrast], [Mean], [Low 95%], [High 95%], [Adjusted low], [Nonzero], [Sign gain], [+0.215859], [+0.170391], [+0.259141], [+0.154453], [68], [Shift], [+0.000215], [-0.001480], [+0.002369], [-0.002094], [76], [Over peers], [+0.000402], [-0.001227], [+0.002442], [-0.001742], [128], [Over random], [+0.000618], [-0.001258], [+0.002579], [-0.001892], [76])
]
]

Sign gain is an accuracy difference. The remaining contrasts use simulator distances. The adjusted lower bound uses the 0.05/16 bootstrap quantile for the four planned contrasts in each layer. Both directions remain paired within each reset. Recovery and sustained ablations are separate descriptive tests.

By decision 25, keeping the alternative goal visible gave a signed shift of +3.4322 (pointwise paired 95% interval +3.2999 to +3.5593). This descriptive recovery check leaves the five-decision criterion unchanged.

The following tables show mean absolute command changes per motor before and after the output nonlinearity. Shift is projected displacement at decision 25. Speed is horizontal speed and angle measures the relative torso rotation in degrees at that decision or earlier arrival. Steps include misses at the cap. Hit uses the destination shown throughout the run. Flag means at least one unhealthy state. The new goal row reverses the assigned destinations and is a replay check. The intervals for the additional outcomes describe the observed starts without a multiplicity correction.

== Recovery for layer 0, neuron 99

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Raw], [Motor], [Shift], [Speed], [Angle], [Steps], [Hit], [Flag], [Original], [0.0000], [0.0000], [+0.0000], [3.09], [0.00], [65.0], [98.4%], [3.9%], [New goal], [1.3818], [0.6030], [+3.4322], [3.09], [51.04], [65.0], [98.4%], [3.9%], [Swap], [0.0220], [0.0080], [-0.0195], [3.09], [25.30], [60.4], [98.8%], [5.1%], [Mean pulse], [0.0266], [0.0102], [+0.0146], [3.07], [26.36], [60.4], [98.8%], [4.7%], [Zero pulse], [0.0599], [0.0231], [+0.0036], [3.05], [29.71], [76.1], [97.3%], [6.6%], [Hold mean], [0.0266], [0.0102], [+0.0090], [3.01], [30.28], [72.5], [97.7%], [5.1%], [Hold zero], [0.0599], [0.0231], [-0.0183], [3.14], [32.05], [76.3], [97.3%], [6.2%], [Random], [0.0303], [0.0103], [-0.0112], [3.05], [26.08], [65.0], [98.4%], [5.0%])
]

At decision 25 the pointwise paired 95% interval for the swap's signed shift was -0.0606 to +0.0213.

Random perturbations made a coordinate negative in 100.0% of trials and left a discovery range in 100.0%. Arrival differences below are in percentage points with pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Edit], [vs original], [Low], [High], [vs peers], [Low], [High], [Swap], [+0.39], [-1.17], [+1.95], [+0.83], [-0.54], [+1.90], [Mean pulse], [+0.39], [-1.56], [+2.34], [+0.63], [-1.07], [+2.20], [Zero pulse], [-1.17], [-3.52], [+1.17], [-0.68], [-2.69], [+1.07], [Hold mean], [-0.78], [-3.12], [+1.56], [+4.10], [+2.05], [+5.91], [Hold zero], [-1.17], [-3.91], [+1.17], [+0.20], [-2.10], [+2.20])
]

== Recovery for layer 1, neuron 216

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Raw], [Motor], [Shift], [Speed], [Angle], [Steps], [Hit], [Flag], [Original], [0.0000], [0.0000], [+0.0000], [3.09], [0.00], [65.0], [98.4%], [3.9%], [New goal], [1.3818], [0.6030], [+3.4322], [3.09], [51.04], [65.0], [98.4%], [3.9%], [Swap], [0.1655], [0.0652], [+0.0335], [3.10], [21.81], [60.2], [98.8%], [4.3%], [Mean pulse], [0.1166], [0.0500], [+0.0216], [3.03], [29.35], [57.6], [99.2%], [5.5%], [Zero pulse], [0.1056], [0.0503], [+0.0332], [3.07], [15.43], [53.0], [99.6%], [2.7%], [Hold mean], [0.1166], [0.0500], [+0.0923], [2.99], [33.06], [77.0], [97.3%], [3.9%], [Hold zero], [0.1056], [0.0503], [+0.0303], [2.99], [13.75], [61.3], [98.8%], [2.3%], [Random], [0.1273], [0.0450], [-0.0049], [3.09], [20.49], [62.7], [98.5%], [4.3%])
]

At decision 25 the pointwise paired 95% interval for the swap's signed shift was -0.0121 to +0.0803.

Random perturbations made a coordinate negative in 67.2% of trials and left a discovery range in 67.2%. Arrival differences below are in percentage points with pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Edit], [vs original], [Low], [High], [vs peers], [Low], [High], [Swap], [+0.39], [-1.56], [+2.34], [+0.49], [-1.27], [+2.10], [Mean pulse], [+0.78], [-1.17], [+2.73], [+1.07], [-0.24], [+2.25], [Zero pulse], [+1.17], [-0.39], [+3.12], [+1.37], [+0.10], [+2.69], [Hold mean], [-1.17], [-3.91], [+1.17], [-1.07], [-3.32], [+0.83], [Hold zero], [+0.39], [-1.56], [+2.34], [+1.22], [-0.39], [+2.73])
]

== Recovery for layer 2, neuron 243

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Raw], [Motor], [Shift], [Speed], [Angle], [Steps], [Hit], [Flag], [Original], [0.0000], [0.0000], [+0.0000], [3.09], [0.00], [65.0], [98.4%], [3.9%], [New goal], [1.3818], [0.6030], [+3.4322], [3.09], [51.04], [65.0], [98.4%], [3.9%], [Swap], [0.1286], [0.0457], [-0.0123], [3.10], [17.96], [80.4], [96.9%], [5.1%], [Mean pulse], [0.0838], [0.0274], [-0.0104], [3.06], [30.72], [75.9], [97.3%], [4.3%], [Zero pulse], [0.0505], [0.0192], [-0.0055], [3.12], [11.11], [73.1], [97.7%], [5.9%], [Hold mean], [0.0838], [0.0274], [+0.0541], [3.03], [33.92], [53.6], [99.6%], [5.1%], [Hold zero], [0.0505], [0.0192], [-0.0077], [3.13], [11.96], [80.3], [96.9%], [6.6%], [Random], [0.1930], [0.0606], [+0.0010], [3.06], [17.64], [75.7], [97.3%], [4.6%])
]

At decision 25 the pointwise paired 95% interval for the swap's signed shift was -0.0508 to +0.0266.

Random perturbations made a coordinate negative in 57.0% of trials and left a discovery range in 57.4%. Arrival differences below are in percentage points with pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Edit], [vs original], [Low], [High], [vs peers], [Low], [High], [Swap], [-1.56], [-3.12], [-0.39], [-0.98], [-2.88], [+0.63], [Mean pulse], [-1.17], [-3.52], [+1.17], [-0.83], [-2.88], [+0.98], [Zero pulse], [-0.78], [-1.95], [+0.00], [-0.54], [-1.90], [+0.59], [Hold mean], [+1.17], [-0.39], [+3.12], [+1.07], [-0.10], [+2.05], [Hold zero], [-1.56], [-3.12], [-0.39], [-1.17], [-2.93], [+0.24])
]

== Recovery for layer 3, neuron 34

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Raw], [Motor], [Shift], [Speed], [Angle], [Steps], [Hit], [Flag], [Original], [0.0000], [0.0000], [+0.0000], [3.09], [0.00], [65.0], [98.4%], [3.9%], [New goal], [1.3818], [0.6030], [+3.4322], [3.09], [51.04], [65.0], [98.4%], [3.9%], [Swap], [0.1261], [0.0416], [+0.0006], [3.03], [19.62], [77.0], [97.3%], [6.2%], [Mean pulse], [0.0920], [0.0257], [-0.0152], [3.14], [27.60], [55.7], [99.2%], [5.5%], [Zero pulse], [0.0803], [0.0266], [+0.0072], [3.02], [12.46], [73.1], [97.7%], [4.3%], [Hold mean], [0.0920], [0.0257], [+0.0262], [3.05], [31.13], [68.3], [98.0%], [5.5%], [Hold zero], [0.0803], [0.0266], [+0.0562], [2.96], [30.55], [76.2], [97.3%], [6.2%], [Random], [0.3388], [0.1159], [-0.0017], [3.05], [18.68], [75.0], [97.4%], [4.7%])
]

At decision 25 the pointwise paired 95% interval for the swap's signed shift was -0.0457 to +0.0475.

Random perturbations made a coordinate negative in 59.4% of trials and left a discovery range in 59.4%. Arrival differences below are in percentage points with pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Edit], [vs original], [Low], [High], [vs peers], [Low], [High], [Swap], [-1.17], [-2.73], [+0.00], [-0.83], [-2.69], [+0.78], [Mean pulse], [+0.78], [-0.78], [+2.34], [+0.88], [-0.15], [+1.66], [Zero pulse], [-0.78], [-1.95], [+0.00], [-0.54], [-2.20], [+0.88], [Hold mean], [-0.39], [-2.73], [+1.95], [+0.00], [-2.00], [+1.76], [Hold zero], [-1.17], [-3.91], [+1.17], [-0.05], [-2.29], [+1.95])
]

The following arrival differences from the original excluded zero in their pointwise intervals, layer 2 neuron 243 (swap, -1.56 percentage points) and layer 2 neuron 243 (hold zero, -1.56 percentage points). These comparisons were selected after inspecting all intervals. They cannot establish a selective steering mechanism or a familywise difference in success.

== Secondary rule comparisons

Each predictor is fitted separately. Removing the goal hides the two offsets from the tree only. The policy still sees them. The body-frame tree uses torso-relative velocity and goal direction. Short formulas use at most two terms. Each comparison uses the first rotation banks from the primary analysis. These are descriptive checks.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Predictor], [Native], [Rotated], [Gap], [Low 95%], [High 95%], [Depth 2], [0.14048], [0.08688], [0.05360], [0.04562], [0.06381], [Depth 3], [0.17588], [0.11601], [0.05987], [0.05121], [0.07194], [Depth 4], [0.19969], [0.13935], [0.06035], [0.05085], [0.07314], [No goal], [0.14680], [0.09880], [0.04800], [0.04022], [0.05931], [Body frame], [0.16863], [0.11273], [0.05590], [0.04713], [0.06762], [Symbolic], [0.14516], [0.09499], [0.05017], [0.04495], [0.06330], [Linear], [0.24956], [0.24956], [0.00000], [0.00000], [0.00000], [Discovery mean], [0.00000], [0.00000], [0.00000], [0.00000], [0.00000])
]

These descriptive checks use 4 rotation banks. On layer zero, skill was 0.36835 for the pretrained features and 0.45200 for random rectified features. Difference -0.08365 (95% interval -0.10692 to -0.06605). The mean absolute activation-frequency mismatch was 0.000054. These controls cannot isolate the effect of training.

#figure(image("../docs/feature-controls.svg",width:100%), caption: [First-layer comparisons for depth-three trees. Rotation preserves every learned response up to a change of basis. Random rectified features project the physical input in new directions with thresholds chosen to match discovery activation frequencies.])

The linear fit can use every input. An orthogonal change of the output coordinates must preserve its total squared error. The largest relative discrepancy across trips was 8.69e-16. The depth-three outcomes also matched the corresponding primary scores. We independently replayed the full-precision formulas on the original test observations.

== Validation of short formulas

Accept the smallest expression within 0.01 discovery variances of the lowest validation error for that coordinate. The table shows mean validation squared error for each size across the varying neurons and the numbers selecting each size. A two-term expression can include products and absolute values. The discovery-constant neurons retain their original constants separately.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Layer], [Constant], [One term], [Two terms], [Selected counts], [0], [1.5699], [1.3726], [1.2801], [22 / 15 / 219], [1], [44.2226], [44.0717], [43.7767], [33 / 28 / 191], [2], [18.1176], [17.9930], [17.9554], [42 / 11 / 197], [3], [9.4107], [9.4732], [9.4112], [49 / 20 / 98])
]

#pagebreak()
= Sustained single-neuron interventions in Ant

The two central effects are equally close to the exact median. Rounding the midpoint favored a later reset in the following clips. ant-sideways filmed 035, protocol 031. The films are preserved. All starts contribute to the estimates.

The goal remains fixed. After 4 ordinary decisions, one hidden output is held for 40 decisions, then released for up to 80 more. A success ends the trial. These additional experiments follow the negative five-step target-swap test. They ask whether changing one response for longer produces a visible, repeatable movement.

Identity reinsertion reproduced the original poses, commands and health records in all 4 layers on 2 pilot starts.

== Discovery screen

Across 16 new bodies, 49,152 unit, level and start combinations tested zero, an upper percentile and the largest sampled activation. Repeated values reuse the same deterministic trajectory. The stability criterion held in 81.2% of these combinations. Selection favored a large mean with low variation across starts.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Outcome], [Unit], [Level], [Value], [Mean], [SD], [Rightward shift], [L0 U217], [maximum], [5.5301], [-1.160], [0.456], [Counterclockwise turn], [L3 U34], [maximum], [20.3753], [+75.052], [44.857], [Reduced progress], [L1 U3], [maximum], [25.5171], [+6.097], [0.938])
]

Discovery means are signed raw changes. Leftward travel and counterclockwise rotation are positive. Lost progress is positive for slowing along the initial goal axis. Movement is in simulator units and torso rotation is in degrees. Rotation and direction of travel can differ. These estimates were used to select the neurons.

== Fresh starts and matched interventions

Replication used 128 new starts with targets within 15 degrees of the positive horizontal axis. The first table uses signs fixed by discovery. Each directional change must exceed the practical minimum. Each control advantage must exceed zero. Lower bounds use the 0.05/9 quantile of 10,000 paired reset resamples. At least 90% of held trials must remain upright and healthy. Ordinary 95% intervals are pointwise.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Neuron], [Minimum], [Effect low], [Peer low], [Random low], [Stable], [Verdict], [L0 U217], [0.5], [+0.774], [+1.070], [+0.971], [95.3%], [Pass], [L3 U34], [30.0], [+43.474], [+61.355], [+33.160], [97.7%], [Pass], [L1 U3], [0.8], [+5.715], [+2.325], [+1.848], [92.2%], [Pass])
]

#pagebreak()

== L0 U217 · Rightward shift

Signed effect +0.958 (+0.820 to +1.091). Advantage over matched peers +1.206 (+1.102 to +1.306) and random directions +1.112 (+1.003 to +1.216). The median change was +0.983. The predicted sign appeared on 93.0% of starts. We show start 35, one of the starts closest to the median signed change. Each row below shows the three raw changes from the intact controller at release. Arrival is measured through the end of the limited recovery window.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Intervention], [Left], [Turn (°)], [Lost], [Stable], [Arrival], [Outside], [Original], [+0.000], [+0.000], [+0.000], [88.3%], [93.8%], [—], [Full], [-0.958], [-4.743], [+1.207], [95.3%], [95.3%], [8.4%], [Sham], [+0.000], [+0.000], [+0.000], [88.3%], [93.8%], [9.0%], [Half], [-0.558], [-1.621], [+0.473], [93.0%], [98.4%], [6.7%], [Pulse], [+0.082], [+0.007], [-0.183], [91.4%], [99.2%], [0.3%], [Peer], [+0.248], [+1.598], [+2.268], [94.0%], [93.8%], [6.9%], [Random], [+0.154], [+2.469], [+0.891], [89.5%], [94.3%], [100.0%])
]

#figure(image("../docs/ant-sideways.png", width: 100%), caption: [L0 U217 at release on start 035. Left to right, intact actor, first matched random direction, and sustained edit. The lower panel separates one trajectory from the replication mean. The arrow shows the torso axis. #link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-sideways.mp4")[Film] · #link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/ant-hold/replicate/035.npz")[Recorded poses]])

#pagebreak()

== L3 U34 · Counterclockwise turn

Signed effect +55.539 (+45.748 to +68.341). Advantage over matched peers +68.313 (+63.032 to +73.083) and random directions +40.770 (+35.036 to +46.274). The median change was +54.490. The predicted sign appeared on 94.5% of starts. We show start 14, one of the starts closest to the median signed change. Each row below shows the three raw changes from the intact controller at release. Arrival is measured through the end of the limited recovery window.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Intervention], [Left], [Turn (°)], [Lost], [Stable], [Arrival], [Outside], [Original], [+0.000], [+0.000], [+0.000], [88.3%], [93.8%], [—], [Full], [+0.223], [+55.539], [+4.930], [97.7%], [89.1%], [2.4%], [Sham], [+0.000], [+0.000], [+0.000], [88.3%], [93.8%], [5.4%], [Half], [+0.387], [+14.160], [+0.484], [96.9%], [96.9%], [3.3%], [Pulse], [+0.157], [+4.326], [-0.016], [90.6%], [98.4%], [0.0%], [Peer], [+0.103], [-12.774], [+1.812], [85.6%], [91.3%], [8.0%], [Random], [+0.256], [+14.769], [+3.503], [73.0%], [78.1%], [100.0%])
]

#figure(image("../docs/ant-rotation.png", width: 100%), caption: [L3 U34 at release on start 014. Left to right, intact actor, first matched random direction, and sustained edit. The lower panel separates one trajectory from the replication mean. The arrow shows the torso axis. #link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-rotation.mp4")[Film] · #link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/ant-hold/replicate/014.npz")[Recorded poses]])

#pagebreak()

== L1 U3 · Reduced progress

Signed effect +5.984 (+5.776 to +6.171). Advantage over matched peers +2.489 (+2.363 to +2.616) and random directions +1.988 (+1.877 to +2.097). The median change was +6.216. The predicted sign appeared on 99.2% of starts. We show start 71, one of the starts closest to the median signed change. Each row below shows the three raw changes from the intact controller at release. Arrival is measured through the end of the limited recovery window.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Intervention], [Left], [Turn (°)], [Lost], [Stable], [Arrival], [Outside], [Original], [+0.000], [+0.000], [+0.000], [88.3%], [93.8%], [—], [Full], [+0.171], [+59.722], [+5.984], [92.2%], [76.6%], [14.4%], [Sham], [+0.000], [+0.000], [+0.000], [88.3%], [93.8%], [10.7%], [Half], [-0.008], [+34.488], [+5.364], [99.2%], [90.6%], [1.5%], [Pulse], [+0.117], [-5.126], [+0.231], [85.9%], [93.0%], [0.1%], [Peer], [+0.082], [+7.182], [+3.495], [85.3%], [85.5%], [14.6%], [Random], [+0.139], [+17.219], [+3.996], [83.9%], [83.9%], [100.0%])
]

#figure(image("../docs/ant-delay.png", width: 100%), caption: [L1 U3 at release on start 071. Left to right, intact actor, first matched random direction, and sustained edit. The lower panel separates one trajectory from the replication mean. The arrow shows the torso axis. #link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-delay.mp4")[Film] · #link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/ant-hold/replicate/071.npz")[Recorded poses]])

Outside is the mean fraction of edited steps where at least one layer coordinate lies beyond its discovery range. A half-strength hold moves the current response halfway to the selected value on each step. A pulse lasts one decision. Random directions use the signed perturbation magnitude recorded in the corresponding full treatment.

Simultaneous changes across several motion measures imply that an edit can have more than one consequence. Holding even a naturally observed value across strides can put the network into a state it rarely visits on its own.

#pagebreak()

== Do the directions persist around the full circle?

The exploratory check includes 64 fresh starts with uniformly distributed target bearings. Positive effects refer to the direction selected in the original screen.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Unit], [Effect], [Low 95%], [High 95%], [Stable], [Arrival], [L0 U217], [-0.021], [-0.279], [+0.226], [95.3%], [87.5%], [L3 U34], [+4.369], [-11.877], [+22.985], [93.8%], [90.6%], [L1 U3], [+3.838], [+3.376], [+4.312], [76.6%], [78.1%])
]

The intervals for rightward travel and counterclockwise rotation included zero. Reduced forward progress persisted on average, with a lower share of upright and healthy trials than in the original sector. This exploratory comparison has no peer or random-direction arms. The estimates are averages over directions and do not guarantee the same sign at every bearing.

#figure(image("../docs/ant-bearings.svg",width:100%), caption: [Each point shows the change relative to the original for a single start. Positive values follow the predicted direction. Vertical scales are shared within each row. Gold markers identify the filmed starts. Extreme yaw values include full turns and rotations near a vertical torso axis.])

Post hoc yaw check. The largest absolute difference in each sample came from an inverted unedited body. A rotation in projection can then be hard to interpret. We keep all starts in the main calculation.

Narrow sector. Excluding start 16 (+651.9 degrees) gives a mean of +50.8 degrees. Restricting to the 113 starts with a stable original gives +50.1 degrees.

Full circle. Excluding start 22 (+374.9 degrees) gives a mean of -1.5 degrees. Restricting to the 60 starts with a stable original gives -0.9 degrees.

#pagebreak()
= More Ant interventions and changes in posture

The two central effects are equally close to the exact median. Rounding the midpoint favored a later reset in the following clips. ant-lean filmed 107, protocol 095. ant-hip filmed 040, protocol 018. The films are preserved. All starts contribute to the estimates.

One leftward lead came from the earlier Ant screen. The other comparisons use a new screen. We exclude each of the three previously illustrated units. Torso tilt, the height of one foot and the clearance of the entire robot are separate quantities. Inversion is an adverse outcome.

On 2 new pilot starts, identity reinsertion in each of 4 hidden layers left the full motor sequence and trajectory unchanged. The largest absolute discrepancy between analytic kinematics and MuJoCo pose transformations was 5.55e-16.

The new screen included 65,536 start, unit and level combinations. 91.0% stayed healthy and upright. Identical levels shared a trajectory. Above and below refer to the scalar range in the discovery sample. Full trips can have larger peaks. The signed discovery mean and sample standard deviation describe the selection data only.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Outcome], [Unit], [Level], [Value], [Mean], [SD], [Upright and healthy], [Leftward shift], [L2 U41], [maximum], [34.775], [+1.261], [0.788], [93.8%], [Foot 1 lift], [L1 U165], [twice maximum], [24.617 above], [+0.156], [0.070], [100.0%], [Lower torso], [L1 U229], [maximum], [26.176], [+0.206], [0.045], [100.0%], [X axis up], [L2 U250], [twice maximum], [24.203 above], [+12.945], [5.127], [100.0%], [Peak clearance], [L2 U182], [99.5th percentile], [8.329], [+0.038], [0.057], [100.0%], [Hip 1 negative], [L2 U104], [maximum], [26.284], [+46.021], [4.481], [100.0%], [Time inverted], [L0 U21], [maximum], [2.601], [+0.002], [0.006], [93.8%])
]

Of 7 distinct additional neurons, 5 cleared all their gates on 128 fresh paired starts with target directions within 15 degrees of +x. We recorded 141 arms per start. Positive means change in the specified direction. The left shift, clearance, foot lift and change in torso height use simulator units. Tilt and hip angle use degrees. Inversion is the fraction of decision poses with the local up axis pointing below horizontal. It is an adverse change. Arrival includes recovery.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Outcome], [Mean change], [95% low], [95% high], [Upright and healthy], [Arrived], [Passed], [Leftward shift], [+1.431], [+1.296], [+1.569], [97.7%], [96.1%], [Yes], [Foot 1 lift], [+0.164], [+0.141], [+0.187], [93.0%], [79.7%], [Yes], [Lower torso], [+0.224], [+0.215], [+0.233], [100.0%], [93.8%], [Yes], [X axis up], [+15.110], [+13.854], [+16.387], [94.5%], [93.8%], [Yes], [Peak clearance], [-0.004], [-0.029], [+0.021], [89.1%], [96.9%], [No], [Hip 1 negative], [+43.887], [+42.612], [+45.061], [100.0%], [93.8%], [Yes], [Time inverted], [-0.017], [-0.035], [-0.003], [94.5%], [97.7%], [No])
]

One-sided lower bounds use 10,000 paired whole-start draws and a tail of 0.05 divided by 21. The first must exceed the specified cutoff. The other two must exceed zero. A positive result also requires the stability rule for all measures except inversion. Separate 95% intervals are descriptive. All results concern one policy and one simulator.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Outcome], [Cutoff], [vs original], [vs peers], [vs random], [Positive starts], [Leftward shift], [0.500], [+1.233], [+1.107], [+1.150], [96.9%], [Foot 1 lift], [0.090], [+0.131], [+0.132], [+0.183], [92.2%], [Lower torso], [0.060], [+0.211], [+0.131], [+0.166], [100.0%], [X axis up], [9.000], [+13.387], [+13.154], [+13.353], [98.4%], [Peak clearance], [0.045], [-0.040], [-0.003], [-0.017], [48.4%], [Hip 1 negative], [15.000], [+42.092], [+34.778], [+35.267], [100.0%], [Time inverted], [0.200], [-0.045], [-0.016], [-0.022], [0.0%])
]

#pagebreak()
== Intervention dose and other changes

The entries below are mean changes relative to the original. A pulse affects one decision. The halfway intervention moves the current scalar halfway to its assigned value each time. Peer and random entries average their eight draws within start. The random comparison uses the signed change from the full edit in a fixed Gaussian direction.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Outcome], [Identity], [Pulse], [Half], [Full], [Peer], [Random], [Leftward shift], [+0.000], [-0.059], [+0.607], [+1.431], [+0.177], [+0.112], [Foot 1 lift], [+0.000], [+0.015], [+0.061], [+0.164], [+0.007], [-0.048], [Lower torso], [+0.000], [+0.017], [+0.210], [+0.224], [+0.087], [+0.047], [X axis up], [+0.000], [+0.891], [+4.875], [+15.110], [+0.647], [+0.310], [Peak clearance], [+0.000], [-0.016], [+0.000], [-0.004], [-0.025], [-0.012], [Hip 1 negative], [+0.000], [-0.597], [+20.750], [+43.887], [+8.312], [+6.817], [Time inverted], [+0.000], [-0.004], [-0.017], [-0.017], [-0.009], [-0.008])
]

Mean change for each of the seven measures under each full intervention. Read down a column. Measurement units differ, so magnitudes across columns are not comparable. Multiple nonzero effects limit functional interpretation.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Unit], [Left], [Foot], [Lower], [Lean], [Clear], [Hip], [Invert], [L2 U41], [+1.431], [+0.079], [+0.007], [+3.777], [-0.089], [+12.342], [-0.017], [L1 U165], [+0.458], [+0.164], [+0.000], [+11.551], [-0.159], [-11.336], [-0.002], [L1 U229], [+0.036], [-0.283], [+0.224], [-1.809], [-0.238], [+27.437], [-0.017], [L2 U250], [+0.209], [+0.093], [+0.075], [+15.110], [-0.166], [+16.525], [-0.009], [L2 U182], [+0.109], [-0.006], [+0.003], [-0.097], [-0.004], [-7.577], [-0.011], [L2 U104], [+0.079], [-0.273], [+0.221], [-1.461], [-0.239], [+43.887], [-0.017], [L0 U21], [-0.126], [-0.019], [+0.021], [-0.741], [-0.033], [+0.857], [-0.017])
]

Support measures the mean fraction of edited steps where any coordinate in the selected layer lies outside its sampled discovery range. It can be high even for an intervention within the selected scalar's range. Matching length cannot ensure typical neural activity. Dose is the mean across trips of the root mean square activation change during the actual hold.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Outcome], [Identity], [Full], [Peer], [Random], [Full dose], [Leftward shift], [6.7%], [4.5%], [8.2%], [100.0%], [34.771], [Foot 1 lift], [9.7%], [100.0%], [100.0%], [100.0%], [20.272], [Lower torso], [9.7%], [0.5%], [9.9%], [100.0%], [26.176], [X axis up], [6.7%], [100.0%], [100.0%], [100.0%], [22.908], [Peak clearance], [6.7%], [4.6%], [5.0%], [100.0%], [8.239], [Hip 1 negative], [6.7%], [0.3%], [9.8%], [100.0%], [26.282], [Time inverted], [7.4%], [5.3%], [6.6%], [100.0%], [2.587])
]

Exploratory generalization to 64 starts with bearings across the entire circle. The goal distance and hold levels stay fixed. These checks use the original and the seven full interventions. The screen and replication decision do not use these results.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Outcome], [Mean change], [95% low], [95% high], [Upright and healthy], [Arrived], [Leftward shift], [+0.025], [-0.306], [+0.360], [84.4%], [90.6%], [Foot 1 lift], [-0.004], [-0.048], [+0.042], [89.1%], [82.8%], [Lower torso], [+0.192], [+0.171], [+0.214], [98.4%], [84.4%], [X axis up], [+5.856], [+3.289], [+8.324], [93.8%], [96.9%], [Peak clearance], [-0.034], [-0.078], [+0.010], [90.6%], [96.9%], [Hip 1 negative], [+39.743], [+37.020], [+42.459], [98.4%], [93.8%], [Time inverted], [-0.010], [-0.030], [+0.000], [92.2%], [96.9%])
]

The lowered torso and hip change retained clear effects across directions. The tilt weakened. The intervals for foot height and lateral travel crossed zero. These averages can mask effects of opposite sign at different bearings. The increase in one foot's height near the tested direction came with lower peak clearance of the whole body. The hip intervention also lowered the torso. Assigning each neuron a unique purpose would go beyond these measurements.

Independent replay measured 721,920 positions, including any repeated endpoints, across 18,048 arms. The maximum absolute difference in the physical summaries was 6.13e-14. The audit recomputed the paired bounds directly from the resampled starts.

#pagebreak()
== Additional single-unit examples

#link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-highlights.mp4")[All 8 passing interventions across both studies, in one chaptered movie]

#figure(image("../docs/ant-left.png", width: 90%), caption: [L2 U41 · Leftward shift · Passed. Start 017, at release. Left to right, original, first matched direction and edit at 34.775. The initial goal is to the right in every camera. Follow the leftward coordinate in the trace below. #link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-left.mp4")[Movie] · #link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/ant-posture/replicate/017.npz")[Poses]])

#figure(image("../docs/ant-foot.png", width: 90%), caption: [L1 U165 · Foot 1 lift · Passed. Start 061, at release. Left to right, original, first matched direction and edit at 24.617 above. The ring marks the distal tip, including when it passes behind the body. Compare the height of that foot with the whole-body clearance test. #link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-foot.mp4")[Movie] · #link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/ant-posture/replicate/061.npz")[Poses]])

#figure(image("../docs/ant-crouch.png", width: 90%), caption: [L1 U229 · Lower torso · Passed. Start 024, at release. Left to right, original, first matched direction and edit at 26.176. The trace follows the torso center. Positive change here means the body rode lower during the hold. #link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-crouch.mp4")[Movie] · #link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/ant-posture/replicate/024.npz")[Poses]])

#figure(image("../docs/ant-lean.png", width: 90%), caption: [L2 U250 · X axis up · Passed. Start 107, at release. Left to right, original, first matched direction and edit at 24.203 above. The trace measures elevation of the indicated body axis, averaged over the hold. The gold arrow follows the torso. #link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-lean.mp4")[Movie] · #link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/ant-posture/replicate/107.npz")[Poses]])

#figure(image("../docs/ant-spring.png", width: 90%), caption: [L2 U182 · Peak clearance · Did not pass. Start 015, at release. Left to right, original, first matched direction and edit at 8.329. The peak is measured at the lowest surface of the entire robot. Higher foot clearance by itself would not show the body leaving the ground. #link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-spring.mp4")[Movie] · #link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/ant-posture/replicate/015.npz")[Poses]])

#figure(image("../docs/ant-hip.png", width: 90%), caption: [L2 U104 · Hip 1 negative · Passed. Start 040, at release. Left to right, original, first matched direction and edit at 26.284. The ring tracks the joint, even when hidden. The trace shows its angle. A positive effect here means the angle became more negative. The torso also dropped. #link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-hip.mp4")[Movie] · #link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/ant-posture/replicate/040.npz")[Poses]])

#figure(image("../docs/ant-inversion.png", width: 90%), caption: [L0 U21 · Time inverted · Did not pass. Start 000, at release. Left to right, original, first matched direction and edit at 2.601. The trace equals one only when the torso points its local up axis below horizontal. This is a test of loss of balance. #link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-inversion.mp4")[Movie] · #link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/ant-posture/replicate/000.npz")[Poses]])

== When did the filmed interventions reach the goal?

#figure(image("../docs/film-arrivals.svg", width: 100%), caption: [Each curve shows the fraction of runs that reached the target by that point on the simulation clock. Purple averages all 8 random directions per start. Each video shows just one. The times at right mark the first moment at which at least half had arrived. The two studies used different sets of starts near the same goal direction. These descriptive comparisons do not affect the movement tests.])

The foot-lift clip ends with orange still short of the goal. Across all 128 starts, 102 reached it with that edit. Half had arrived by 5.50 s, compared with 3.40 s without the edit. We chose the clip for a typical change in foot height. Its ending was less common.

On the additional full-circle starts, the same intervention increased mean foot height on 29 trials and decreased it on 35. Both body pose and target bearing vary across trials. Comparing two such starts cannot determine the effect of target bearing in isolation.

#link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-foot")[Replay the recorded starts in 3D]

== The first command in each filmed Ant trial

Each row uses one illustrated start. Before and Held are the computed and forced outputs of the neuron. We show the motor with the largest absolute command difference between Held and Original at that decision, using the first motor in model order for ties. Random uses that same motor from the filmed random direction. Each command lies between −1 and +1. It is a drive signal and does not specify a joint angle.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Neuron], [Before], [Held], [Motor], [Original], [Random], [Edited], [L1 U229], [0.00], [26.18], [hip 2], [+0.976], [-0.970], [+0.214], [L2 U104], [0.00], [26.28], [hip 1], [+0.371], [-0.917], [-0.836], [L1 U3], [0.00], [25.52], [hip 3], [-0.909], [+0.505], [+0.930], [L2 U250], [0.00], [24.20], [hip 2], [+0.983], [+1.000], [-0.691], [L2 U41], [0.00], [34.77], [hip 3], [-0.466], [+0.856], [+0.532], [L3 U34], [3.31], [20.38], [hip 2], [-0.588], [+0.530], [-0.998], [L0 U217], [2.54], [5.53], [hip 4], [+0.496], [+0.571], [+0.894], [L1 U165], [6.48], [24.62], [ankle 4], [+0.135], [-0.823], [-0.790], [L2 U182], [0.00], [8.33], [hip 1], [+0.715], [+0.012], [+0.811], [L0 U21], [0.00], [2.60], [hip 4], [+0.247], [+0.079], [+0.422])
]

#figure(image("../docs/film-commands.svg",width:100%),caption:[Each number counts starts on which that motor had the largest absolute command change between the held and original controllers. Each start counts once per row. Orange outlines mark the motor in the filmed trial. Darker cells mean more starts. The counts do not measure the size of the change.])

We chose each film for a movement close to the median. The motor commands can still be unusual. In the foot-lift film, ankle 4 changed most on the first edited decision. That happened on 4 of 128 starts. The most frequent motor was hip 2 on 67 starts. The ring shows the foot being measured. A different leg can change how the body is supported.

In 5 of 10 examples, the response computed on the edited trajectory was zero before every overwrite. This describes the feedback states reached under the hold. Only the first decision compares identical inputs. The largest initial change may occur on a different leg from the measured movement. The table is a post hoc description of filmed starts and does not identify a unique path.

== What happens when the edit ends?

Each entry compares orange with teal on the same starts. Release and Later give mean orange minus teal, at release and a quarter-second later in the main test. A negative gap means lower, less forward, farther right or more clockwise for the corresponding measurement. Height and travel use simulator units. Inversion uses percentage points (pp). Change is the later gap minus the gap at release.

#figure(image("../docs/film-release.svg",width:100%),caption:[The green area on the left marks starts where the orange hip angle went from smaller than teal’s to larger. On the right it marks an increase in orange’s leftward position relative to teal. The filmed hip is inside the shaded region. The filmed leftward shift is outside it. We chose these two contrasts after inspecting the recordings.])

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Neuron and measure], [Pairs], [Release], [Later], [Change], [95% interval], [L1 U229 · Torso height], [127/128], [−0.213], [−0.087], [+0.126], [+0.102 to +0.149], [L2 U104 · Hip 1 angle], [127/128], [−47.0°], [+6.4°], [+53.5°], [+49.4° to +57.6°], [L1 U3 · Forward travel], [128/128], [−5.984], [−6.559], [−0.575], [−0.622 to −0.526], [L2 U250 · Torso tilt], [127/128], [+16.0°], [+12.1°], [−3.9°], [−6.9° to −0.9°], [L2 U41 · Leftward travel], [127/128], [+1.434], [+1.564], [+0.131], [+0.095 to +0.166], [L3 U34 · Turn since hold began], [128/128], [+55.5°], [+39.2°], [−16.3°], [−18.9° to −13.7°], [L0 U217 · Leftward travel], [128/128], [−0.958], [−1.030], [−0.072], [−0.110 to −0.035], [L1 U165 · Foot 1 height], [127/128], [+0.133], [+0.206], [+0.072], [+0.002 to +0.142], [L2 U182 · Lowest surface], [127/128], [+0.016], [+0.004], [−0.012], [−0.043 to +0.020], [L0 U21 · Inverted], [127/128], [−3.15 pp], [−3.15 pp], [0], [No variation])
]

The average hip angle difference changes sign, while the forward distance gap grows. Once the hold ends, the same controller sees different poses, speeds and distances to the goal. These two frames cannot tell us how long a difference lasts or what caused it to persist.

Only pairs recorded at both times enter either column. A frozen arrival frame supplies no later observation. The intervals use 10,000 paired bootstrap resamples and describe each change separately. The comparison was chosen after viewing the films. It leaves the original tests and ranking unchanged.

The supplementary goal-switch test holds the warmed body constant and compares a target to the east with one to the south. The largest observed drop in the earlier recordings informed this choice. We reserved new resets for the comparison.

== Does the goal change the effect of the same hold?

The same hold raised the marked foot by 0.132 units for an eastern goal and lowered it by 0.127 for a southern one. The difference was 0.259 (95% interval 0.215 to 0.304). After averaging the two warm-ups, 56 of 64 bodies showed both signs. To the south, all four feet were lower on average and the torso dropped by 0.151. Relative to the torso the marked foot actually rose by 0.024 on average. The effect involves the whole gait.

The original film used a hold at twice the sampled maximum of L1 U165. We ran the same intervention on fresh bodies, using four unedited decisions toward each direction to prepare two poses. For each pose we placed the goal nine units east or south. Each comparison subtracts its own unedited gait at the same target. We resampled whole bodies, keeping both histories and all controls together.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Foot 1 contrast], [Mean], [Low 95%], [High 95%], [Adj. low], [East minus south], [+0.259], [+0.215], [+0.304], [+0.208], [East lift], [+0.132], [+0.104], [+0.160], [+0.099], [South drop], [+0.127], [+0.100], [+0.156], [+0.094], [Beyond peers], [+0.311], [+0.284], [+0.339], [+0.279], [Beyond directions], [+0.300], [+0.271], [+0.330], [+0.265])
]

South drop is positive when the foot descends. The last two rows compare the difference between directions with the corresponding difference for eight peer neurons and eight random directions matched to the delivered change. All five one-sided lower bounds exceed zero after dividing the error budget among five contrasts. The middle two columns show ordinary two-sided percentile intervals. The bounds are approximate for this fixed controller.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Hold], [East], [South], [Difference], [Stable], [Original], [+0.000], [+0.000], [+0.000], [85.5%], [Sham], [+0.000], [+0.000], [+0.000], [85.5%], [Twice maximum], [+0.132], [-0.127], [+0.259], [93.0%], [Maximum], [+0.036], [-0.063], [+0.099], [88.7%], [Peer holds], [-0.038], [+0.014], [-0.052], [74.9%], [Random], [-0.070], [-0.028], [-0.042], [82.4%])
]

The second table uses the physical sign in both directions. Stability requires a healthy body with no inversion throughout the hold. All starts remain in the comparison. The lower dose is a descriptive check. The whole-body response and the greater-than-observed activation prevent a specific claim about the natural function of this neuron.

#link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/goal-switch.html")[Replay both goals from the same body state]

#link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-goal-switch.mp4?v=69059fa2")[Watch both warm-ups and both hold strengths]

#pagebreak()
= Transfer to other policies

These are descriptive tests on different controllers and tasks. A transfer swap copies one response from another state of the same intact trip. The command projection measures the component of the change along the direction to the donor command. The distance to that command can increase even for a positive projection. The controller continues from the recipient's unchanged physical state. This quantity has different units from the Ant displacement. Intervals use whole starts.

#figure(image("../docs/policies.svg",width:100%),caption:[Depth-three tree prediction skill for neurons minus random rotations. Each row uses a single pretrained controller. Car refers to MountainCar. Bars give pointwise 95% intervals over test starts and rotations. Positive values favor the original neurons. Different policies and tasks do not isolate the effect of a training algorithm.])

How predictable was the activity? Tree and Linear predict ordinary neuron outputs on held-out trips. Mixed gives the same tree method random mixtures of each layer. Zero skill matches guessing the discovery mean. A score of one means zero squared error. The last three columns test Gemma separately on validation pairs with an exact rule, its reversal or no description.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Controller], [Tree], [Mixed], [Linear], [Exact], [Reversed], [Absent], [Ant], [0.1759], [0.1160], [0.2496], [49.2%], [50.8%], [53.1%], [Car · ARS], [0.8378], [0.7750], [0.6349], [51.6%], [46.1%], [50.8%], [Car · PPO], [0.8435], [0.8514], [0.8896], [52.3%], [47.7%], [53.9%], [PointMass], [0.7218], [0.7180], [0.6400], [60.9%], [49.2%], [51.6%], [Swimmer], [0.9485], [0.9356], [0.9539], [63.3%], [57.0%], [62.5%], [Hopper], [0.8747], [0.7955], [0.8268], [49.2%], [44.5%], [50.8%], [BipedalWalker], [0.6929], [0.6362], [0.8057], [52.3%], [50.8%], [53.1%])
]

The paired interval favored individual neurons for 5 of 7 controllers (Ant, Car · ARS, Swimmer, Hopper, BipedalWalker), favored mixtures for Car · PPO and included zero for PointMass. The lower endpoint exceeded the proposed 0.02 margin for Ant, Car · ARS, Hopper, BipedalWalker. These are separate comparisons on fixed checkpoints. They share tasks and cannot estimate prevalence across trained policies.

Ant illustrates why the two questions differ. Its native tree score of 0.1759 exceeds the mixed score of 0.1160, yet the native linear rule scores 0.2496. This last comparison is descriptive. Gemma failed the calibration requirements for 7 of 7 controllers. A failed reader leaves the quality of the explanations unresolved.

== MountainCar ARS

The released ARS controller has widths 2 → 16 → 1 from input to motor. The archive records 501,072 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a8 reference comparison covered 6,987 decisions, 111,792 hidden values and 6,987 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Phase or arm], [Starts], [Arrivals], [Steps], [Return], [Falls], [Cap], [pilot], [32], [32/32], [218.3], [96.58], [0], [0], [zero], [32], [0/32], [999.0], [0.00], [0], [32], [random], [32], [0/32], [999.0], [-33.07], [0], [32], [discovery], [256], [256/256], [243.5], [96.63], [0], [0], [validation], [128], [128/128], [249.9], [96.75], [0], [0], [test], [256], [256/256], [242.1], [96.65], [0], [0])
]

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use arrival fractions. The original minus control estimates with paired 95% intervals are +1 (+1 to +1) for zero and +1 (+1 to +1) for random.

Supplementary marginal 95% Clopper–Pearson intervals for arrival on independent resets are actor 89.11% to 100.00%, zero 0.00% to 10.89%, random 0.00% to 10.89%. These quantify each rate separately. Identical paired outcomes can give an empirical bootstrap interval of zero width even with uncertain future success.

The offline trajectory audit covered 227,223 commands across the following phases (pilot, controls, discovery, validation, test). It checked arrivals, stops, speed, return totals and the sampling indices from the archives. An independent calculation also reproduced each recorded position, velocity, target crossing and effort cost.

In the intact pilot, 0.00% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 8.93e-08.

Discovery yielded 16 varying and 0 constant responses. All retain individual records.

The primary transfer comparison uses 32 rotations and 256 new starts. The other rules use 4 rotations. Positive gaps favor the native responses. Intervals use crossed resampling of starts and rotation banks.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Predictor], [Native], [Rotated], [Gap], [Low 95%], [High 95%], [Depth 3], [0.83778], [0.77502], [0.06277], [0.05817], [0.06734], [Depth 2], [0.73880], [0.65516], [0.08364], [0.07336], [0.09475], [Depth 4], [0.88431], [0.85046], [0.03386], [0.02682], [0.04091], [Linear], [0.63489], [0.63489], [0.00000], [-0.00000], [0.00000], [Formula], [0.77843], [0.74378], [0.03465], [0.01695], [0.05789], [Mean], [0.00000], [0.00000], [-0.00000], [-0.00000], [0.00000])
]

Qwen provided 32 descriptions with all required fields in 32 requests, including the control panel. 1 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 51.6% for a known rule, 46.1% for its reversal and 50.8% without a description.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Basis], [Assigned], [Shuffled], [Gain], [Low 95%], [High 95%], [Untied], [Native], [55.47%], [51.44%], [4.03%], [1.97%], [6.30%], [58.86%], [Rotated], [46.29%], [46.27%], [0.02%], [-3.02%], [2.99%], [46.29%])
]

The native description advantage is inconclusive. Gemma produced 16 distinct sequences over 16 native targets. Untied accuracy excludes exact activation ties.

Matching covered 127 of 128 scheduled test starts. The estimates below condition on a match. Both directions count equally within each start.

Commands were identical on 0.0% of matches. Those projections count as zero. Each registered comparison uses the same recipients.

Layer 0, unit 8 was selected in discovery. Mean projected command change was +0.18259 (+0.17025 to +0.19542). Its advantage over same-layer peers was +0.12888 (+0.12055 to +0.13754), and over equal-length random directions +0.16996 (+0.15752 to +0.18295). The rule's sign accuracy gain over shuffling was +0.60673 (+0.59957 to +0.61413). Intervals are pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Projection], [Motor MAE], [Steps], [Hit], [Fell], [original], [0.0000], [0.0000], [115.4528], [1.0000], [0.0000], [peers], [0.0537], [0.0587], [116.1383], [1.0000], [0.0000], [swap], [0.1826], [0.1826], [117.7677], [1.0000], [0.0000], [random], [0.0126], [0.1187], [116.0236], [1.0000], [0.0000], [mean], [0.0855], [0.0855], [117.1024], [1.0000], [0.0000], [zero], [0.0993], [0.1879], [116.3701], [1.0000], [0.0000], [held mean], [0.0855], [0.0855], [160.6378], [1.0000], [0.0000], [held zero], [0.0993], [0.1879], [156.7598], [1.0000], [0.0000])
]

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Time is in decisions. Road height follows the rendering equation at the car’s horizontal position.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Early change], [Donor swap], [Random direction], [Mean x speed], [+1.8124e-05 (+9.8604e-06 to +2.6759e-05)], [-3.9569e-06 (-1.4491e-05 to +6.4045e-06)], [Position], [+9.0619e-05 (+4.9302e-05 to +0.00013379)], [-1.9785e-05 (-7.2457e-05 to +3.2023e-05)], [Velocity], [+1.8037e-05 (+9.2112e-06 to +2.7244e-05)], [-4.2003e-06 (-1.4853e-05 to +6.2935e-06)], [Road height], [-0.00049812 (-0.00058312 to -0.00041893)], [-3.1362e-05 (-7.0518e-05 to +6.415e-06)])
]

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +2.315 (+0.2874 to +4.8346), held zero +41.307 (+34.374 to +48.217), held mean +45.185 (+39.141 to +51.292). The fraction with any activation outside that layer’s discovery ranges was 0.00% for a swap and 99.95% for a matched random perturbation.

Exploratory direction check on 127 opposite passes. After seeing Qwen’s examples and before opening the test we manually selected unqualified velocity rules. The selection covered 9 of 32 targets. The table gives the predicted side, fraction correct with half credit for ties, uncorrected 95% reset intervals and the tree’s ordering accuracy for native targets. Mixed targets use the writer’s original rotated panel. The IDs are from the complete writer list. This checks only one ordering in selected statements.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (0.6fr, 1fr, 1fr, 0.7fr, 1fr, 2fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [ID], [Panel], [Larger], [Ties], [Correct], [95% interval], [Tree], [0], [Native], [Right], [39], [15.4%], [11.4% to 19.3%], [78.7%], [7], [Native], [Left], [93], [63.4%], [59.4% to 67.3%], [57.1%], [8], [Native], [Left], [0], [100.0%], [100.0% to 100.0%], [100.0%], [12], [Native], [Right], [0], [100.0%], [100.0% to 100.0%], [100.0%], [21], [Mixed], [Left], [0], [79.5%], [72.4% to 86.6%], [—], [23], [Mixed], [Right], [0], [61.4%], [52.8% to 70.1%], [—], [25], [Mixed], [Right], [0], [96.1%], [92.1% to 99.2%], [—], [26], [Mixed], [Right], [0], [78.0%], [70.1% to 85.0%], [—], [29], [Mixed], [Right], [0], [100.0%], [100.0% to 100.0%], [—])
]

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [ID], [Untied accuracy], [Mean signed gap], [Low 95%], [High 95%], [0], [0.0%], [-0.8311], [-1.0323], [-0.6443], [7], [100.0%], [+0.4465], [+0.2797], [+0.6334], [8], [100.0%], [+1.6485], [+1.5161], [+1.7875], [12], [100.0%], [+1.6412], [+1.4744], [+1.8165], [21], [79.5%], [+0.7060], [+0.5351], [+0.8827], [23], [61.4%], [+0.3398], [+0.2083], [+0.4893], [25], [96.1%], [+0.7414], [+0.6326], [+0.8589], [26], [78.0%], [+0.5765], [+0.3565], [+0.8836], [29], [100.0%], [+1.4006], [+1.2336], [+1.5807])
]

The signed gap subtracts the standardized response on the other pass from the one on the predicted side. The ordering test is descriptive. These statements represent a selected subset of the explanations. Neither a positive nor a negative result settles the blind reading question.

== MountainCar PPO

The released PPO controller has widths 2 → 64 → 64 → 1 from input to motor. The archive records 20,000 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a6 reference comparison covered 10,297 decisions, 1,318,016 hidden values and 10,297 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Phase or arm], [Starts], [Arrivals], [Steps], [Return], [Falls], [Cap], [pilot], [32], [32/32], [321.8], [93.88], [0], [0], [zero], [32], [0/32], [999.0], [0.00], [0], [32], [random], [32], [0/32], [999.0], [-33.17], [0], [32], [discovery], [256], [256/256], [302.8], [93.93], [0], [0], [validation], [128], [128/128], [297.3], [94.13], [0], [0], [test], [256], [256/256], [300.4], [93.90], [0], [0])
]

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use arrival fractions. The original minus control estimates with paired 95% intervals are +1 (+1 to +1) for zero and +1 (+1 to +1) for random.

Supplementary marginal 95% Clopper–Pearson intervals for arrival on independent resets are actor 89.11% to 100.00%, zero 0.00% to 10.89%, random 0.00% to 10.89%. These quantify each rate separately. Identical paired outcomes can give an empirical bootstrap interval of zero width even with uncertain future success.

The offline trajectory audit covered 266,710 commands across the following phases (pilot, controls, discovery, validation, test). It checked arrivals, stops, speed, return totals and the sampling indices from the archives. An independent calculation also reproduced each recorded position, velocity, target crossing and effort cost.

In the intact pilot, 3.01% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 0.

Discovery yielded 128 varying and 0 constant responses. All retain individual records.

The primary transfer comparison uses 32 rotations and 256 new starts. The other rules use 4 rotations. Positive gaps favor the native responses. Intervals use crossed resampling of starts and rotation banks.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Predictor], [Native], [Rotated], [Gap], [Low 95%], [High 95%], [Depth 3], [0.84348], [0.85143], [-0.00794], [-0.01013], [-0.00586], [Depth 2], [0.72200], [0.73342], [-0.01143], [-0.01488], [-0.00822], [Depth 4], [0.91521], [0.91988], [-0.00467], [-0.00640], [-0.00313], [Linear], [0.88956], [0.88956], [0.00000], [-0.00000], [0.00000], [Formula], [0.89217], [0.89986], [-0.00769], [-0.01088], [-0.00456], [Mean], [0.00000], [-0.00000], [0.00000], [-0.00000], [0.00000])
]

Qwen provided 256 descriptions with all required fields in 256 requests, including the control panel. 10 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 52.3% for a known rule, 47.7% for its reversal and 53.9% without a description.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Basis], [Assigned], [Shuffled], [Gain], [Low 95%], [High 95%], [Untied], [Native], [51.73%], [51.09%], [0.65%], [-0.71%], [1.93%], [51.73%], [Rotated], [52.64%], [50.78%], [1.86%], [0.29%], [3.52%], [52.64%])
]

The native description advantage is inconclusive. Gemma produced 124 distinct sequences over 128 native targets. Untied accuracy excludes exact activation ties.

Matching covered 128 of 128 scheduled test starts. The estimates below condition on a match. Both directions count equally within each start.

Commands were identical on 0.0% of matches. Those projections count as zero. Each registered comparison uses the same recipients.

Layer 0, unit 11 was selected in discovery. Mean projected command change was +0.095304 (+0.088689 to +0.10214). Its advantage over same-layer peers was +0.085287 (+0.079478 to +0.091304), and over equal-length random directions +0.093718 (+0.087178 to +0.10038). The rule's sign accuracy gain over shuffling was +0.47684 (+0.47285 to +0.4809). Intervals are pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Projection], [Motor MAE], [Steps], [Hit], [Fell], [original], [0.0000], [0.0000], [150.0156], [1.0000], [0.0000], [peers], [0.0100], [0.0241], [150.0449], [1.0000], [0.0000], [swap], [0.0953], [0.0953], [150.8672], [1.0000], [0.0000], [random], [0.0016], [0.0321], [149.9961], [1.0000], [0.0000], [mean], [0.0462], [0.0490], [149.9805], [1.0000], [0.0000], [zero], [0.0460], [0.0502], [149.9922], [1.0000], [0.0000], [held mean], [0.0462], [0.0490], [175.7539], [1.0000], [0.0000], [held zero], [0.0460], [0.0502], [176.2305], [1.0000], [0.0000])
]

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Time is in decisions. Road height follows the rendering equation at the car’s horizontal position.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Early change], [Donor swap], [Random direction], [Mean x speed], [+2.8148e-06 (+9.6634e-07 to +4.7402e-06)], [-3.5313e-07 (-3.391e-06 to +2.6737e-06)], [Position], [+1.4074e-05 (+4.8317e-06 to +2.3701e-05)], [-1.7656e-06 (-1.6955e-05 to +1.3369e-05)], [Velocity], [+2.2999e-06 (+1.4309e-07 to +4.495e-06)], [-3.8135e-07 (-3.3889e-06 to +2.6157e-06)], [Road height], [-0.00027736 (-0.00032199 to -0.00023434)], [-4.3588e-06 (-1.6505e-05 to +7.3788e-06)])
]

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +0.85156 (-0.10938 to +2.3867), held zero +26.215 (+20.758 to +31.781), held mean +25.738 (+20.379 to +31.219). The fraction with any activation outside that layer’s discovery ranges was 0.39% for a swap and 60.99% for a matched random perturbation.

Layer 1, unit 19 was selected in discovery. Mean projected command change was +0.065314 (+0.060167 to +0.070699). Its advantage over same-layer peers was +0.042719 (+0.039212 to +0.046371), and over equal-length random directions +0.066886 (+0.06146 to +0.0726). The rule's sign accuracy gain over shuffling was +0.55254 (+0.55035 to +0.55477). Intervals are pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Projection], [Motor MAE], [Steps], [Hit], [Fell], [original], [0.0000], [0.0000], [150.0156], [1.0000], [0.0000], [peers], [0.0226], [0.0260], [149.9907], [1.0000], [0.0000], [swap], [0.0653], [0.0653], [149.9688], [1.0000], [0.0000], [random], [-0.0016], [0.0266], [150.0171], [1.0000], [0.0000], [mean], [0.0322], [0.0386], [149.9922], [1.0000], [0.0000], [zero], [0.0322], [0.0402], [149.9844], [1.0000], [0.0000], [held mean], [0.0322], [0.0386], [166.0977], [1.0000], [0.0000], [held zero], [0.0322], [0.0402], [166.2344], [1.0000], [0.0000])
]

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Time is in decisions. Road height follows the rendering equation at the car’s horizontal position.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Early change], [Donor swap], [Random direction], [Mean x speed], [+3.0151e-07 (-3.3459e-07 to +1.0784e-06)], [-1.5093e-06 (-3.6475e-06 to +6.7478e-07)], [Position], [+1.5076e-06 (-1.673e-06 to +5.3921e-06)], [-7.5463e-06 (-1.8238e-05 to +3.3739e-06)], [Velocity], [-1.8485e-08 (-8.9671e-07 to +9.5047e-07)], [-1.4734e-06 (-3.6036e-06 to +6.9681e-07)], [Road height], [-0.00019768 (-0.00023221 to -0.00016537)], [+7.6076e-06 (-1.3225e-06 to +1.6676e-05)])
]

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap -0.046875 (-0.11719 to +0.019531), held zero +16.219 (+11.504 to +21.145), held mean +16.082 (+11.348 to +21.039). The fraction with any activation outside that layer’s discovery ranges was 1.56% for a swap and 67.48% for a matched random perturbation.

Exploratory direction check on 128 opposite passes. After seeing some examples and before opening the test, a fixed grammar selected complete velocity predictions in the first rule field. The selection covered 37 of 256 targets. The table gives the predicted side, fraction correct with half credit for ties, uncorrected 95% reset intervals and the tree’s ordering accuracy for native targets. Mixed targets use the writer’s original rotated panel. The IDs are from the complete writer list. This checks only one ordering in selected statements.

#block(breakable: true)[
#set text(size: 8.5pt)
#table(columns: (0.6fr, 1fr, 1fr, 0.7fr, 1fr, 2fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, table.header([ID], [Panel], [Larger], [Ties], [Correct], [95% interval], [Tree]), [1], [Native], [Right], [0], [100.0%], [100.0% to 100.0%], [100.0%], [7], [Native], [Left], [0], [100.0%], [100.0% to 100.0%], [99.2%], [11], [Native], [Left], [0], [100.0%], [100.0% to 100.0%], [100.0%], [19], [Native], [Left], [0], [100.0%], [100.0% to 100.0%], [94.9%], [27], [Native], [Right], [0], [100.0%], [100.0% to 100.0%], [100.0%], [33], [Native], [Right], [0], [100.0%], [100.0% to 100.0%], [100.0%], [36], [Native], [Right], [0], [100.0%], [100.0% to 100.0%], [81.6%], [45], [Native], [Right], [0], [100.0%], [100.0% to 100.0%], [96.9%], [46], [Native], [Left], [0], [100.0%], [100.0% to 100.0%], [94.9%], [49], [Native], [Right], [0], [100.0%], [100.0% to 100.0%], [76.2%], [56], [Native], [Left], [0], [100.0%], [100.0% to 100.0%], [92.6%], [70], [Native], [Left], [0], [100.0%], [100.0% to 100.0%], [100.0%], [76], [Native], [Left], [0], [99.2%], [97.7% to 100.0%], [67.6%], [84], [Native], [Left], [0], [100.0%], [100.0% to 100.0%], [77.3%], [89], [Native], [Right], [0], [12.5%], [7.0% to 18.8%], [60.5%], [122], [Native], [Right], [0], [0.0%], [0.0% to 0.0%], [99.6%], [134], [Mixed], [Right], [0], [100.0%], [100.0% to 100.0%], [—], [137], [Mixed], [Right], [0], [100.0%], [100.0% to 100.0%], [—], [144], [Mixed], [Left], [0], [0.0%], [0.0% to 0.0%], [—], [147], [Mixed], [Right], [0], [100.0%], [100.0% to 100.0%], [—], [151], [Mixed], [Left], [0], [100.0%], [100.0% to 100.0%], [—], [154], [Mixed], [Right], [0], [100.0%], [100.0% to 100.0%], [—], [156], [Mixed], [Right], [0], [100.0%], [100.0% to 100.0%], [—], [163], [Mixed], [Left], [0], [100.0%], [100.0% to 100.0%], [—], [167], [Mixed], [Left], [0], [100.0%], [100.0% to 100.0%], [—], [168], [Mixed], [Left], [0], [84.4%], [77.3% to 90.6%], [—], [188], [Mixed], [Left], [0], [100.0%], [100.0% to 100.0%], [—], [202], [Mixed], [Right], [0], [96.9%], [93.8% to 99.2%], [—], [208], [Mixed], [Left], [0], [100.0%], [100.0% to 100.0%], [—], [209], [Mixed], [Right], [0], [10.2%], [5.5% to 15.6%], [—], [214], [Mixed], [Right], [0], [58.6%], [50.0% to 67.2%], [—], [219], [Mixed], [Left], [0], [95.3%], [91.4% to 98.4%], [—], [225], [Mixed], [Left], [0], [96.9%], [93.8% to 99.2%], [—], [236], [Mixed], [Left], [0], [99.2%], [97.7% to 100.0%], [—], [240], [Mixed], [Left], [0], [100.0%], [100.0% to 100.0%], [—], [245], [Mixed], [Left], [0], [100.0%], [100.0% to 100.0%], [—], [246], [Mixed], [Right], [0], [31.2%], [23.4% to 39.8%], [—])
]

#block(breakable: true)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, table.header([ID], [Untied accuracy], [Mean signed gap], [Low 95%], [High 95%]), [1], [100.0%], [+1.6463], [+1.5027], [+1.7960], [7], [100.0%], [+1.4380], [+1.2921], [+1.5868], [11], [100.0%], [+1.6788], [+1.5589], [+1.8028], [19], [100.0%], [+1.5915], [+1.4803], [+1.7047], [27], [100.0%], [+1.4007], [+1.2653], [+1.5415], [33], [100.0%], [+1.7142], [+1.6009], [+1.8293], [36], [100.0%], [+0.8819], [+0.8002], [+0.9676], [45], [100.0%], [+0.9758], [+0.8682], [+1.0894], [46], [100.0%], [+1.0181], [+0.9046], [+1.1402], [49], [100.0%], [+1.3062], [+1.1717], [+1.4455], [56], [100.0%], [+1.2011], [+1.0995], [+1.3030], [70], [100.0%], [+1.6476], [+1.4998], [+1.7994], [76], [99.2%], [+0.5247], [+0.4500], [+0.6064], [84], [100.0%], [+1.4395], [+1.3108], [+1.5724], [89], [12.5%], [-0.7225], [-0.8527], [-0.5954], [122], [0.0%], [-1.3902], [-1.5017], [-1.2822], [134], [100.0%], [+0.6760], [+0.6081], [+0.7496], [137], [100.0%], [+2.1010], [+1.9261], [+2.2806], [144], [0.0%], [-1.1990], [-1.2953], [-1.1022], [147], [100.0%], [+1.0616], [+0.9887], [+1.1377], [151], [100.0%], [+0.9801], [+0.8900], [+1.0734], [154], [100.0%], [+1.2411], [+1.1281], [+1.3587], [156], [100.0%], [+2.7408], [+2.5011], [+2.9864], [163], [100.0%], [+0.6257], [+0.5838], [+0.6685], [167], [100.0%], [+1.3016], [+1.1899], [+1.4174], [168], [84.4%], [+0.3234], [+0.2581], [+0.3939], [188], [100.0%], [+1.1859], [+1.0527], [+1.3276], [202], [96.9%], [+1.2989], [+1.1761], [+1.4218], [208], [100.0%], [+1.5563], [+1.4195], [+1.6978], [209], [10.2%], [-0.3360], [-0.3898], [-0.2820], [214], [58.6%], [+0.0710], [+0.0329], [+0.1115], [219], [95.3%], [+1.2003], [+1.0653], [+1.3339], [225], [96.9%], [+1.1397], [+1.0270], [+1.2499], [236], [99.2%], [+0.9226], [+0.8029], [+1.0492], [240], [100.0%], [+2.9922], [+2.7527], [+3.2370], [245], [100.0%], [+1.6826], [+1.5880], [+1.7788], [246], [31.2%], [-0.0290], [-0.0940], [+0.0390])
]

The signed gap subtracts the standardized response on the other pass from the one on the predicted side. The ordering test is descriptive. These statements represent a selected subset of the explanations. Neither a positive nor a negative result settles the blind reading question.

== PointMass

The released DDPG controller has widths 4 → 300 → 200 → 2 from input to motor. The archive records 1,000,000 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.7.0 reference comparison covered 32,000 decisions, 16,000,000 hidden values and 64,000 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Phase or arm], [Starts], [Arrivals], [Steps], [Return], [Falls], [Cap], [pilot], [32], [32/32], [1000.0], [886.47], [0], [32], [zero], [32], [0/32], [1000.0], [18.59], [0], [32], [random], [32], [1/32], [1000.0], [21.29], [0], [32], [discovery], [256], [256/256], [1000.0], [879.47], [0], [256], [validation], [128], [128/128], [1000.0], [882.24], [0], [128], [test], [256], [256/256], [1000.0], [886.09], [0], [256])
]

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Phase or arm], [Arrivals], [First entry], [Occupancy], [Closest], [Crossed], [pilot], [32/32], [131.5], [88.1%], [0.00196], [62.5%], [zero], [0/32], [—], [0.0%], [0.22169], [0.0%], [random], [1/32], [129.0], [1.7%], [0.19700], [3.1%], [discovery], [256/256], [127.5], [87.4%], [0.00263], [75.4%], [validation], [128/128], [131.0], [87.6%], [0.00298], [76.6%], [test], [256/256], [119.5], [88.0%], [0.00280], [69.5%])
]

First entry is the median decision among trips that reached the target, including entries at reset. Occupancy averages each trip's fraction of post-command states inside the target. Closest averages minimum distance to the center, including reset. Crossed is the fraction entering the opposite half-plane relative to the starting radius. A lateral detour can cross that plane without ever entering the target.

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use arrival fractions. The original minus control estimates with paired 95% intervals are +1 (+1 to +1) for zero and +0.96875 (+0.90625 to +1) for random.

Supplementary marginal 95% Clopper–Pearson intervals for arrival on independent resets are actor 89.11% to 100.00%, zero 0.00% to 10.89%, random 0.08% to 16.22%. These quantify each rate separately. Identical paired outcomes can give an empirical bootstrap interval of zero width even with uncertain future success.

The offline trajectory audit covered 736,000 commands across the following phases (pilot, controls, discovery, validation, test). It checked arrivals, stops, speed, return totals and the sampling indices from the archives. The recorded physical states also reproduce the observations, proximity, control penalty and reward at each step. Arrival includes reset. Occupancy counts only states after commands, so a brief crossing need not imply staying inside.

In the intact pilot, 3.51% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 8.89e-08.

Discovery yielded 279 varying and 221 constant responses. All retain individual records.

The primary transfer comparison uses 32 rotations and 256 new starts. The other rules use 4 rotations. Positive gaps favor the native responses. Intervals use crossed resampling of starts and rotation banks.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Predictor], [Native], [Rotated], [Gap], [Low 95%], [High 95%], [Depth 3], [0.72180], [0.71802], [0.00378], [-0.00082], [0.00846], [Depth 2], [0.67077], [0.63746], [0.03331], [0.02635], [0.04106], [Depth 4], [0.74004], [0.74828], [-0.00823], [-0.01259], [-0.00345], [Linear], [0.63996], [0.63996], [0.00000], [-0.00000], [0.00000], [Formula], [0.71585], [0.74170], [-0.02584], [-0.03461], [-0.01717], [Mean], [0.00000], [0.00000], [-0.00000], [-0.00000], [0.00000])
]

Qwen provided 1000 descriptions with all required fields in 1000 requests, including the control panel. 66 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 60.9% for a known rule, 49.2% for its reversal and 51.6% without a description.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Basis], [Assigned], [Shuffled], [Gain], [Low 95%], [High 95%], [Untied], [Native], [50.30%], [50.05%], [0.25%], [0.02%], [0.52%], [50.78%], [Rotated], [50.29%], [50.05%], [0.24%], [-0.03%], [0.53%], [50.52%])
]

The native description advantage is inconclusive. Gemma produced 155 distinct sequences over 500 native targets. Untied accuracy excludes exact activation ties.

At the precision shown to the reader, 9 of 32 pairs had equal numeric inputs. In 3 of those pairs, even the printed field values were identical. Those identical inputs carried 1,266 unequal response labels across the native and rotated targets. The other numeric ties differed only in the signs of rounded zeros. The registered score includes all pairs.

A post hoc check kept the 23 numerically distinct pairs and the original reassignments. Native accuracy was 49.948% versus 49.854% after reassignment. The reader still failed its separate known-answer check. This subset cannot establish explanation quality.

Matching covered 128 of 128 scheduled test starts. The estimates below condition on a match. Both directions count equally within each start.

Commands were identical on 0.0% of matches. Those projections count as zero. Each registered comparison uses the same recipients.

Layer 0, unit 7 was selected in discovery. Mean projected command change was +0.010035 (-0.0080234 to +0.027528). Its advantage over same-layer peers was +0.013476 (-0.0043243 to +0.030837), and over equal-length random directions +0.0085724 (-0.0097616 to +0.02634). The rule's sign accuracy gain over shuffling was +0.00085938 (+0 to +0.0017578). Intervals are pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Projection], [Motor MAE], [Steps], [Hit], [Fell], [original], [0.0000], [0.0000], [797.4883], [1.0000], [0.0000], [peers], [-0.0034], [0.0052], [797.4883], [1.0000], [0.0000], [swap], [0.0100], [0.0420], [797.4883], [1.0000], [0.0000], [random], [0.0015], [0.0210], [797.4883], [1.0000], [0.0000], [mean], [0.0051], [0.0361], [797.4883], [1.0000], [0.0000], [zero], [0.0308], [0.5003], [797.4883], [1.0000], [0.0000], [held mean], [0.0051], [0.0361], [797.4883], [1.0000], [0.0000], [held zero], [0.0308], [0.5003], [797.4883], [1.0000], [0.0000])
]

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Positive radial speed means moving away from the target. At its exact center the radial term is set to zero.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Early change], [Donor swap], [Random direction], [Mean x speed], [-6.0282e-06 (-1.2861e-05 to +4.9893e-07)], [-2.8458e-06 (-1.6003e-05 to +9.9009e-06)], [Target distance], [-7.0912e-06 (-1.1834e-05 to -2.7156e-06)], [+2.581e-08 (-9.3201e-07 to +9.8224e-07)], [Outward speed], [-6.8547e-06 (-3.9274e-05 to +2.4223e-05)], [-3.9753e-06 (-1.4271e-05 to +5.6311e-06)])
]

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Occupancy], [Closest], [Crossed], [original], [100.00%], [0.006072], [4.69%], [peers], [100.00%], [0.006071], [4.69%], [swap], [100.00%], [0.006067], [4.69%], [random], [100.00%], [0.006071], [4.69%], [mean], [100.00%], [0.006064], [4.69%], [zero], [100.00%], [0.006090], [4.69%], [held mean], [100.00%], [0.005653], [6.25%], [held zero], [1.81%], [0.006575], [12.11%])
]

The simulator runs to a fixed horizon. The remaining step count is therefore fixed by the chosen visit. Here occupancy, closest distance and crossing use only post-edit states. Crossing uses the radius at the visit. Paired occupancy changes relative to the original, in fractions of the remaining trip, were swap +0 (+0 to +0), held zero -0.98188 (-0.98219 to -0.98158), held mean +0 (+0 to +0).

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +0 (+0 to +0), held zero +0 (+0 to +0), held mean +0 (+0 to +0). The fraction with any activation outside that layer’s discovery ranges was 0.00% for a swap and 100.00% for a matched random perturbation.

Layer 1, unit 132 was selected in discovery. Mean projected command change was +0.02904 (+0.016944 to +0.041658). Its advantage over same-layer peers was +0.023235 (+0.010298 to +0.03633), and over equal-length random directions +0.028378 (+0.01621 to +0.041202). The rule's sign accuracy gain over shuffling was +0.00070313 (+0.00019531 to +0.00125). Intervals are pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Projection], [Motor MAE], [Steps], [Hit], [Fell], [original], [0.0000], [0.0000], [797.4883], [1.0000], [0.0000], [peers], [0.0058], [0.0315], [797.4883], [1.0000], [0.0000], [swap], [0.0290], [0.0373], [797.4883], [1.0000], [0.0000], [random], [0.0007], [0.0396], [797.4883], [1.0000], [0.0000], [mean], [0.0146], [0.0874], [797.4883], [1.0000], [0.0000], [zero], [0.0168], [0.1575], [797.4883], [1.0000], [0.0000], [held mean], [0.0146], [0.0874], [797.4883], [1.0000], [0.0000], [held zero], [0.0168], [0.1575], [797.4883], [1.0000], [0.0000])
]

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Positive radial speed means moving away from the target. At its exact center the radial term is set to zero.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Early change], [Donor swap], [Random direction], [Mean x speed], [+3.2627e-07 (-3.5173e-06 to +3.2408e-06)], [-8.1588e-06 (-2.507e-05 to +9.1785e-06)], [Target distance], [-5.9655e-06 (-9.5074e-06 to -2.7742e-06)], [-2.4469e-07 (-1.886e-06 to +1.4801e-06)], [Outward speed], [-6.3101e-05 (-9.9557e-05 to -3.1495e-05)], [-6.4245e-07 (-1.5084e-05 to +1.4103e-05)])
]

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Occupancy], [Closest], [Crossed], [original], [100.00%], [0.006072], [4.69%], [peers], [100.00%], [0.006073], [4.69%], [swap], [100.00%], [0.006065], [4.69%], [random], [100.00%], [0.006070], [4.69%], [mean], [100.00%], [0.006063], [4.69%], [zero], [100.00%], [0.006059], [4.69%], [held mean], [100.00%], [0.005937], [3.52%], [held zero], [100.00%], [0.006349], [11.72%])
]

The simulator runs to a fixed horizon. The remaining step count is therefore fixed by the chosen visit. Here occupancy, closest distance and crossing use only post-edit states. Crossing uses the radius at the visit. Paired occupancy changes relative to the original, in fractions of the remaining trip, were swap +0 (+0 to +0), held zero +0 (+0 to +0), held mean +0 (+0 to +0).

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +0 (+0 to +0), held zero +0 (+0 to +0), held mean +0 (+0 to +0). The fraction with any activation outside that layer’s discovery ranges was 0.00% for a swap and 100.00% for a matched random perturbation.

== Swimmer

The released PPO controller has widths 9 → 64 → 64 → 2 from input to motor. The archive records 1,001,472 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a8 reference comparison covered 32,000 decisions, 4,096,000 hidden values and 64,000 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Phase or arm], [Starts], [Speed], [Steps], [Return], [Falls], [Cap], [pilot], [32], [0.2698], [1000.0], [269.64], [0], [32], [zero], [32], [-0.0022], [1000.0], [-2.22], [0], [32], [random], [32], [-0.0027], [1000.0], [-2.81], [0], [32], [discovery], [256], [0.2693], [1000.0], [269.18], [0], [256], [validation], [128], [0.2688], [1000.0], [268.65], [0], [128], [test], [256], [0.2691], [1000.0], [268.97], [0], [256])
]

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use forward speed. The original minus control estimates with paired 95% intervals are +0.272 (+0.26585 to +0.27785) for zero and +0.27252 (+0.26783 to +0.27709) for random.

The offline trajectory audit covered 736,000 commands across the following phases (pilot, controls, discovery, validation, test). It checked arrivals, stops, speed, return totals and the sampling indices from the archives.

In the intact pilot, 48.33% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 0.

Discovery yielded 128 varying and 0 constant responses. All retain individual records.

The primary transfer comparison uses 32 rotations and 256 new starts. The other rules use 4 rotations. Positive gaps favor the native responses. Intervals use crossed resampling of starts and rotation banks.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Predictor], [Native], [Rotated], [Gap], [Low 95%], [High 95%], [Depth 3], [0.94850], [0.93559], [0.01291], [0.01226], [0.01358], [Depth 2], [0.88953], [0.86538], [0.02415], [0.02160], [0.02852], [Depth 4], [0.97277], [0.96679], [0.00599], [0.00489], [0.00755], [Linear], [0.95393], [0.95393], [0.00000], [-0.00000], [0.00000], [Formula], [0.85916], [0.85083], [0.00832], [0.00231], [0.01341], [Mean], [0.00000], [-0.00000], [0.00000], [-0.00000], [0.00000])
]

Qwen provided 256 descriptions with all required fields in 256 requests, including the control panel. 114 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 63.3% for a known rule, 57.0% for its reversal and 62.5% without a description.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Basis], [Assigned], [Shuffled], [Gain], [Low 95%], [High 95%], [Untied], [Native], [50.31%], [49.68%], [0.62%], [-0.24%], [1.54%], [50.31%], [Rotated], [50.17%], [49.48%], [0.69%], [0.17%], [1.30%], [50.17%])
]

The native description advantage is inconclusive. Gemma produced 63 distinct sequences over 128 native targets. Untied accuracy excludes exact activation ties.

Matching covered 128 of 128 scheduled test starts. The estimates below condition on a match. Both directions count equally within each start.

Commands were identical on 0.0% of matches. Those projections count as zero. Each registered comparison uses the same recipients.

Layer 0, unit 48 was selected in discovery. Mean projected command change was +0.16222 (+0.14233 to +0.18205). Its advantage over same-layer peers was +0.12755 (+0.11073 to +0.14423), and over equal-length random directions +0.15509 (+0.13574 to +0.17457). The rule's sign accuracy gain over shuffling was +0.22793 (+0.19129 to +0.26527). Intervals are pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Projection], [Motor MAE], [Steps], [Speed], [Fell], [original], [0.0000], [0.0000], [491.7500], [0.2143], [0.0000], [peers], [0.0347], [0.0429], [491.7500], [0.2133], [0.0000], [swap], [0.1622], [0.1256], [491.7500], [0.2125], [0.0000], [random], [0.0071], [0.0528], [491.7500], [0.2134], [0.0000], [mean], [0.0394], [0.0723], [491.7500], [0.2135], [0.0000], [zero], [0.0395], [0.0731], [491.7500], [0.2139], [0.0000], [held mean], [0.0394], [0.0723], [491.7500], [0.2226], [0.0000], [held zero], [0.0395], [0.0731], [491.7500], [0.2227], [0.0000])
]

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. The two differences use the first internal joint minus the second, in radians and radians per second. A single time point cannot establish a change in stroke timing.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Early change], [Donor swap], [Random direction], [Mean x speed], [+0.048182 (+0.034296 to +0.062205)], [+0.0020546 (-0.0014111 to +0.0056097)], [Joint angle difference], [+0.0386 (+0.026718 to +0.050715)], [+0.0022834 (-0.00071541 to +0.00535)], [Joint rate difference], [+0.16683 (+0.10005 to +0.24479)], [+0.023707 (+0.0041326 to +0.044838)])
]

For the full remaining trip, paired changes in mean x speed from the original were swap -0.001767 (-0.0037055 to +0.00017059), held zero +0.0084825 (+0.006553 to +0.010424), held mean +0.008302 (+0.0063278 to +0.010259).

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +0 (+0 to +0), held zero +0 (+0 to +0), held mean +0 (+0 to +0). The fraction with any activation outside that layer’s discovery ranges was 0.39% for a swap and 22.27% for a matched random perturbation.

Layer 1, unit 46 was selected in discovery. Mean projected command change was +0.18426 (+0.16211 to +0.20597). Its advantage over same-layer peers was +0.13622 (+0.11916 to +0.15312), and over equal-length random directions +0.17455 (+0.15408 to +0.19456). The rule's sign accuracy gain over shuffling was +0.25695 (+0.20941 to +0.30543). Intervals are pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Projection], [Motor MAE], [Steps], [Speed], [Fell], [original], [0.0000], [0.0000], [491.7500], [0.2143], [0.0000], [peers], [0.0480], [0.0598], [491.7500], [0.2135], [0.0000], [swap], [0.1843], [0.1390], [491.7500], [0.2136], [0.0000], [random], [0.0097], [0.0806], [491.7500], [0.2131], [0.0000], [mean], [0.0786], [0.1027], [491.7500], [0.2145], [0.0000], [zero], [0.0792], [0.1037], [491.7500], [0.2134], [0.0000], [held mean], [0.0786], [0.1027], [491.7500], [0.2139], [0.0000], [held zero], [0.0792], [0.1037], [491.7500], [0.2143], [0.0000])
]

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. The two differences use the first internal joint minus the second, in radians and radians per second. A single time point cannot establish a change in stroke timing.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Early change], [Donor swap], [Random direction], [Mean x speed], [+0.062252 (+0.047057 to +0.078107)], [+0.0019928 (-0.0031299 to +0.0071231)], [Joint angle difference], [+0.049312 (+0.036144 to +0.062856)], [+0.0040445 (-0.00036564 to +0.0084629)], [Joint rate difference], [+0.23835 (+0.15539 to +0.33421)], [+0.031224 (+0.0004814 to +0.062225)])
]

For the full remaining trip, paired changes in mean x speed from the original were swap -0.00062953 (-0.0023093 to +0.0010896), held zero +4.8352e-05 (-0.0020077 to +0.0020015), held mean -0.00040729 (-0.002368 to +0.0014818).

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +0 (+0 to +0), held zero +0 (+0 to +0), held mean +0 (+0 to +0). The fraction with any activation outside that layer’s discovery ranges was 0.39% for a swap and 96.78% for a matched random perturbation.

== Hopper

The released PPO controller has widths 11 → 256 → 256 → 3 from input to motor. The archive records 1,000,448 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a8 reference comparison covered 32,000 decisions, 16,384,000 hidden values and 96,000 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Phase or arm], [Starts], [Speed], [Steps], [Return], [Falls], [Cap], [pilot], [32], [1.4098], [1000.0], [2409.29], [0], [32], [zero], [32], [-0.0425], [145.7], [139.84], [32], [0], [random], [32], [-0.2057], [21.5], [17.23], [32], [0], [discovery], [256], [1.4111], [1000.0], [2410.57], [0], [256], [validation], [128], [1.4095], [1000.0], [2409.06], [0], [128], [test], [256], [1.4107], [1000.0], [2410.21], [0], [256])
]

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use forward speed. The original minus control estimates with paired 95% intervals are +1.4523 (+1.436 to +1.4666) for zero and +1.6155 (+1.5481 to +1.6846) for random.

The offline trajectory audit covered 677,349 commands across the following phases (pilot, controls, discovery, validation, test). It checked arrivals, stops, speed, return totals and the sampling indices from the archives.

In the intact pilot, 4.56% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 0.

Discovery yielded 412 varying and 100 constant responses. All retain individual records.

The primary transfer comparison uses 32 rotations and 256 new starts. The other rules use 4 rotations. Positive gaps favor the native responses. Intervals use crossed resampling of starts and rotation banks.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Predictor], [Native], [Rotated], [Gap], [Low 95%], [High 95%], [Depth 3], [0.87474], [0.79553], [0.07922], [0.07787], [0.08055], [Depth 2], [0.77122], [0.67065], [0.10057], [0.09723], [0.10329], [Depth 4], [0.92265], [0.87011], [0.05253], [0.05130], [0.05374], [Linear], [0.82684], [0.82684], [0.00000], [-0.00000], [0.00000], [Formula], [0.66764], [0.66157], [0.00607], [0.00254], [0.00944], [Mean], [0.00000], [-0.00000], [0.00000], [0.00000], [0.00000])
]

Qwen provided 1024 descriptions with all required fields in 1024 requests, including the control panel. 394 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 49.2% for a known rule, 44.5% for its reversal and 50.8% without a description.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Basis], [Assigned], [Shuffled], [Gain], [Low 95%], [High 95%], [Untied], [Native], [50.33%], [50.23%], [0.11%], [-0.28%], [0.56%], [50.64%], [Rotated], [49.93%], [50.00%], [-0.06%], [-0.52%], [0.42%], [49.92%])
]

The native description advantage is inconclusive. Gemma produced 132 distinct sequences over 512 native targets. Untied accuracy excludes exact activation ties.

Matching covered 128 of 128 scheduled test starts. The estimates below condition on a match. Both directions count equally within each start.

Commands were identical on 0.0% of matches. Those projections count as zero. Each registered comparison uses the same recipients.

Layer 0, unit 77 was selected in discovery. Mean projected command change was +0.048282 (+0.04319 to +0.053313). Its advantage over same-layer peers was +0.037257 (+0.03284 to +0.041584), and over equal-length random directions +0.050827 (+0.04474 to +0.056885). The rule's sign accuracy gain over shuffling was +0.28395 (+0.2457 to +0.31859). Intervals are pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Projection], [Motor MAE], [Steps], [Speed], [Fell], [original], [0.0000], [0.0000], [281.3789], [1.5945], [0.0000], [peers], [0.0110], [0.0235], [281.3789], [1.5942], [0.0000], [swap], [0.0483], [0.0346], [281.3789], [1.5942], [0.0000], [random], [-0.0025], [0.0445], [281.3789], [1.5944], [0.0000], [mean], [0.0242], [0.0272], [281.3789], [1.5948], [0.0000], [zero], [0.0251], [0.0388], [281.3789], [1.5955], [0.0000], [held mean], [0.0242], [0.0272], [281.3789], [1.6192], [0.0000], [held zero], [0.0251], [0.0388], [281.3789], [1.6513], [0.0000])
]

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Torso tilt is in radians. The vertical speed comes from the clipped policy observation. This snapshot alone cannot distinguish takeoff from landing.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Early change], [Donor swap], [Random direction], [Mean x speed], [-0.00022596 (-0.00042994 to -9.902e-06)], [-0.0003957 (-0.0006718 to -0.00012397)], [Height], [+3.6887e-06 (-1.033e-05 to +1.6881e-05)], [+2.7394e-05 (+3.321e-06 to +5.098e-05)], [Observed vertical speed], [+0.0006023 (+6.7816e-06 to +0.0011674)], [+0.0011528 (+0.00022505 to +0.0020651)], [Torso tilt], [-0.00012687 (-0.00017435 to -7.6242e-05)], [-9.1448e-05 (-0.00015318 to -3.1322e-05)])
]

For the full remaining trip, paired changes in mean x speed from the original were swap -0.00029248 (-0.00094747 to +0.00036109), held zero +0.056788 (+0.052797 to +0.060897), held mean +0.024734 (+0.022827 to +0.026747).

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +0 (+0 to +0), held zero +0 (+0 to +0), held mean +0 (+0 to +0). A short trip can also reflect an early fall. The fraction with any activation outside that layer’s discovery ranges was 1.56% for a swap and 90.62% for a matched random perturbation.

Layer 1, unit 233 was selected in discovery. Mean projected command change was +0.077881 (+0.07047 to +0.085025). Its advantage over same-layer peers was +0.071307 (+0.0639 to +0.078388), and over equal-length random directions +0.077989 (+0.070337 to +0.085437). The rule's sign accuracy gain over shuffling was +0.43164 (+0.40804 to +0.45203). Intervals are pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Projection], [Motor MAE], [Steps], [Speed], [Fell], [original], [0.0000], [0.0000], [281.3789], [1.5945], [0.0000], [peers], [0.0066], [0.0242], [281.3789], [1.5950], [0.0000], [swap], [0.0779], [0.0546], [281.3789], [1.5948], [0.0000], [random], [-0.0001], [0.0414], [281.3789], [1.5945], [0.0000], [mean], [0.0381], [0.0303], [281.3789], [1.5945], [0.0000], [zero], [0.0372], [0.0342], [281.3789], [1.5953], [0.0000], [held mean], [0.0381], [0.0303], [281.3789], [1.6389], [0.0000], [held zero], [0.0372], [0.0342], [281.3789], [1.6668], [0.0000])
]

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Torso tilt is in radians. The vertical speed comes from the clipped policy observation. This snapshot alone cannot distinguish takeoff from landing.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Early change], [Donor swap], [Random direction], [Mean x speed], [+0.00092526 (+0.00060003 to +0.0012897)], [-0.00027768 (-0.00047499 to -9.0624e-05)], [Height], [-3.3329e-05 (-5.4719e-05 to -1.3183e-05)], [+1.9517e-05 (+2.5192e-06 to +3.6475e-05)], [Observed vertical speed], [-0.001433 (-0.0024149 to -0.00052734)], [+0.00094337 (+0.00032128 to +0.0016011)], [Torso tilt], [+0.00025894 (+0.00018615 to +0.00034107)], [-5.2658e-05 (-0.00010386 to -6.0985e-06)])
]

For the full remaining trip, paired changes in mean x speed from the original were swap +0.0003089 (-0.00052993 to +0.0012444), held zero +0.07232 (+0.067293 to +0.077625), held mean +0.044359 (+0.041102 to +0.047752).

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +0 (+0 to +0), held zero +0 (+0 to +0), held mean +0 (+0 to +0). A short trip can also reflect an early fall. The fraction with any activation outside that layer’s discovery ranges was 1.95% for a swap and 93.75% for a matched random perturbation.

== BipedalWalker

The released PPO controller has widths 24 → 64 → 64 → 4 from input to motor. The archive records 5,046,272 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a8 reference comparison covered 38,942 decisions, 4,984,576 hidden values and 155,768 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Phase or arm], [Starts], [Arrivals], [Steps], [Return], [Falls], [Cap], [pilot], [32], [32/32], [1216.9], [287.45], [0], [0], [zero], [32], [0/32], [118.6], [-91.95], [32], [0], [random], [32], [0/32], [599.2], [-97.96], [21], [11], [discovery], [256], [255/256], [1207.6], [287.12], [1], [0], [validation], [128], [127/128], [1208.9], [285.53], [1], [0], [test], [256], [255/256], [1208.4], [287.57], [1], [0])
]

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use arrival fractions. The original minus control estimates with paired 95% intervals are +1 (+1 to +1) for zero and +1 (+1 to +1) for random.

Supplementary marginal 95% Clopper–Pearson intervals for arrival on independent resets are actor 89.11% to 100.00%, zero 0.00% to 10.89%, random 0.00% to 10.89%. These quantify each rate separately. Identical paired outcomes can give an empirical bootstrap interval of zero width even with uncertain future success.

The offline trajectory audit covered 835,134 commands across the following phases (pilot, controls, discovery, validation, test). It checked arrivals, stops, speed, return totals and the sampling indices from the archives.

In the intact pilot, 21.82% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 0.

Discovery yielded 128 varying and 0 constant responses. All retain individual records.

The primary transfer comparison uses 32 rotations and 256 new starts. The other rules use 4 rotations. Positive gaps favor the native responses. Intervals use crossed resampling of starts and rotation banks.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Predictor], [Native], [Rotated], [Gap], [Low 95%], [High 95%], [Depth 3], [0.69286], [0.63618], [0.05669], [0.05525], [0.05812], [Depth 2], [0.59158], [0.53232], [0.05926], [0.05591], [0.06213], [Depth 4], [0.75163], [0.70378], [0.04785], [0.04570], [0.04980], [Linear], [0.80575], [0.80575], [-0.00000], [-0.00000], [0.00000], [Formula], [0.60297], [0.57370], [0.02927], [0.02359], [0.03439], [Mean], [0.00000], [-0.00000], [0.00000], [-0.00000], [0.00000])
]

Qwen provided 256 descriptions with all required fields in 256 requests, including the control panel. 76 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 52.3% for a known rule, 50.8% for its reversal and 53.1% without a description.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Basis], [Assigned], [Shuffled], [Gain], [Low 95%], [High 95%], [Untied], [Native], [51.06%], [51.27%], [-0.21%], [-0.71%], [0.10%], [51.06%], [Rotated], [50.46%], [50.28%], [0.18%], [-0.05%], [0.51%], [50.46%])
]

The native description advantage is inconclusive. Gemma produced 9 distinct sequences over 128 native targets. Untied accuracy excludes exact activation ties.

Matching covered 128 of 128 scheduled test starts. The estimates below condition on a match. Both directions count equally within each start.

Commands were identical on 0.0% of matches. Those projections count as zero. Each registered comparison uses the same recipients.

Layer 0, unit 7 was selected in discovery. Mean projected command change was +0.094815 (+0.07283 to +0.11627). Its advantage over same-layer peers was +0.085134 (+0.064165 to +0.10566), and over equal-length random directions +0.08263 (+0.061871 to +0.10329). The rule's sign accuracy gain over shuffling was +0.1857 (+0.11246 to +0.25704). Intervals are pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Projection], [Motor MAE], [Steps], [Hit], [Fell], [original], [0.0000], [0.0000], [1142.3203], [0.9922], [0.0078], [peers], [0.0097], [0.0955], [1148.6919], [0.9976], [0.0024], [swap], [0.0948], [0.1279], [1149.0195], [0.9922], [0.0078], [random], [0.0122], [0.0693], [1147.0547], [0.9937], [0.0063], [mean], [0.0391], [0.0868], [1141.2344], [0.9844], [0.0156], [zero], [0.0344], [0.0917], [1151.0234], [0.9922], [0.0078], [held mean], [0.0391], [0.0868], [1169.3242], [0.9453], [0.0547], [held zero], [0.0344], [0.0917], [1203.7031], [0.9805], [0.0195])
]

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Contact changes are differences in fractions. Offsets measure lower-leg body positions relative to the hull along x. They do not measure where the foot touched the ground. Matching uses the early gait only.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Early change], [Donor swap], [Random direction], [Mean x speed], [+0.0031599 (+0.00014943 to +0.0061913)], [+0.00065337 (-0.0013231 to +0.00273)], [Leg 1 contact], [+0.0039062 (-0.011719 to +0.023438)], [+0 (-0.0087891 to +0.0083008)], [Leg 2 contact], [+0 (-0.015625 to +0.015625)], [+0.0014648 (-0.0078125 to +0.010742)], [Leg 1 offset], [-0.0021142 (-0.0045375 to +0.00019715)], [-0.00042003 (-0.0014672 to +0.00060887)], [Leg 2 offset], [+0.0024851 (-0.0016967 to +0.0071988)], [+0.0012458 (-9.6253e-05 to +0.0027221)])
]

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +6.6992 (-2.1806 to +16.336), held zero +61.383 (+48.09 to +74.161), held mean +27.004 (+9.2612 to +42.274). A short trip can also reflect an early fall. The fraction with any activation outside that layer’s discovery ranges was 2.73% for a swap and 97.80% for a matched random perturbation.

Layer 1, unit 0 was selected in discovery. Mean projected command change was +0.28026 (+0.24239 to +0.31875). Its advantage over same-layer peers was +0.2181 (+0.18331 to +0.25388), and over equal-length random directions +0.26666 (+0.23042 to +0.30356). The rule's sign accuracy gain over shuffling was +0.37762 (+0.33328 to +0.41809). Intervals are pointwise paired 95% intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Projection], [Motor MAE], [Steps], [Hit], [Fell], [original], [0.0000], [0.0000], [1142.3203], [0.9922], [0.0078], [peers], [0.0622], [0.0857], [1147.0146], [0.9917], [0.0083], [swap], [0.2803], [0.2186], [1147.1289], [0.9961], [0.0039], [random], [0.0136], [0.0984], [1148.4648], [0.9922], [0.0078], [mean], [0.1140], [0.1420], [1145.0039], [0.9883], [0.0117], [zero], [0.1215], [0.1451], [1145.9883], [0.9883], [0.0117], [held mean], [0.1140], [0.1420], [1207.7930], [0.9844], [0.0156], [held zero], [0.1215], [0.1451], [1217.7539], [0.9766], [0.0234])
]

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Contact changes are differences in fractions. Offsets measure lower-leg body positions relative to the hull along x. They do not measure where the foot touched the ground. Matching uses the early gait only.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Early change], [Donor swap], [Random direction], [Mean x speed], [-0.0011544 (-0.0053884 to +0.0031221)], [-0.0013305 (-0.0031851 to +0.00051903)], [Leg 1 contact], [-0.011719 (-0.03125 to +0.0078125)], [-0.00048828 (-0.013184 to +0.01123)], [Leg 2 contact], [+0.0078125 (-0.011719 to +0.03125)], [+0.0014648 (-0.01123 to +0.013684)], [Leg 1 offset], [-0.013467 (-0.018149 to -0.0092816)], [-0.0013787 (-0.0030616 to +0.00015776)], [Leg 2 offset], [+0.012688 (+0.0083085 to +0.01782)], [+0.0040768 (+0.0018982 to +0.0064667)])
]

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +4.8086 (-5.3829 to +14.492), held zero +75.434 (+55.394 to +92.785), held mean +65.473 (+49.023 to +80.313). A short trip can also reflect an early fall. The fraction with any activation outside that layer’s discovery ranges was 0.00% for a swap and 98.58% for a matched random perturbation.

#pagebreak()
= Replacing the shallow MountainCar controller

On fresh starts the frozen replacement fit-03 passed the planned test. It uses rules for units 4, 8 and 11. It stores 26 numerical values compared with 65 in the original network. It reached the flag on 256 of 256 starts, compared with 256 for the original. The average difference in commands was 2.91% of the full motor range. Silencing unit 8 added an average of 284.7 decisions until arrival or the time limit in the replacement and 35.0 in the original. Under suppression, the replacement timed out on 8 of 510 visits and the original on 0 of 510. The test required the same direction of change. The magnitude differed substantially.

Use the observed position x and signed velocity v. Rule 4 is a depth-3 tree. It first asks whether x is at most 0.06340. Its 7 splits lead to 8 constant leaves. Rule 8 takes the positive part of 0.10045 -5.85750 v +14.12524 abs(v − 0.03957). Rule 11 takes the positive part of -0.13794 -1.21616 x +11.85138 v. Negative values become zero. With these outputs, the raw command is 0.28632 +0.70219 rule4 -0.81319 rule8 +0.44846 rule11. The hyperbolic tangent limits the push to the motor range. Coefficients here are rounded. As the car moves faster to the left, the velocity rule gives a larger response. Through its negative weight this pushes the command to the left, all else equal.

The two-rule version reached the flag on 128 of 128 validation starts. Its command error was 7.56%, and it had no aligned unit 8. The selected reconstruction has 3 wired responses, 7 tree splits and 4 weighted expression terms. It has 0 original coefficients and 26 fitted scalars. The original normalization needs 6 extra values, excluded from the size criterion. Compactness here counts numbers. It does not measure execution time or cognitive difficulty. Preserving the signs of two particular changes does not establish that the internal calculations are interchangeable.

#figure(image("../docs/ars-circuit.svg",width:100%),caption:[Validation only. Teal replaces the least influential hidden functions first, keeping the original readout. Purple reconstructs with the most influential rules first and refits the readout. The horizontal axis counts substituted units for teal and retained rules for purple. Dashed lines mark acceptance thresholds. The outlined dot marks the frozen version. The last four panels use one-sided confidence limits, not averages.])

== Fresh starts after the choice was frozen

10 controllers on 256 starts. The physical replay independently checked 13,784 sequences containing 4,256,154 motor commands. The original and the selected version had 0 gains and 0 losses in paired arrivals. The conservative lower bound was -1.43 percentage points. The upper limit for command error was 2.957%. These must be above −5 percentage points and below 5% of the motor range, respectively. All limits are one-sided at 95%.

The nearest eligible opposite directions were available in 255 starts. A swap copies the other response once. Its projection measures the change toward the original donor command. A hold sets the same response to zero from that decision to the end of the trip. Delay counts the added decisions until arrival or the original time limit. Both effects need positive lower limits in both versions.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Version], [Swap lower], [Delay lower], [Visits], [Arrived], [Held arrival], [original], [0.1974], [31.43], [510], [510], [510], [fit-03], [0.5068], [264.80], [510], [510], [502])
]

Arrived and Held arrival count suffixes, including both visits from a matched trip. Visits from a trip remain together in every resample. Paired mean changes below are replacement minus original, with two-sided 95% percentile intervals over starts.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Quantity], [Paired change], [Steps], [-10.629 (-17.254 to -4.449)], [Return], [-0.109 (-0.218 to -0.002)], [Swap], [+0.325 (+0.306 to +0.344)], [Delay], [+249.629 (+228.842 to +270.722)])
]

Changing the incoming velocity or position term of unit 8 leaves all other neurons intact. The largest arithmetic discrepancy was 3.39e-07. The mean sum of absolute changes in all outgoing terms was 1.0226, compared with an absolute net change of 0.7697. Opposing terms can cancel. Across pairs of neurons the largest absolute departure from additivity was 2.38e-07 before and 0.2269 after the motor bound. The latter can arise from saturation alone.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Changed term], [Projection], [Matched mean], [Excess], [Position], [+0.000000], [+0.000009], [-0.000 (-0.000 to +0.000)], [Velocity], [+0.205965], [+0.059305], [+0.147 (+0.139 to +0.155)], [Whole unit], [+0.205966], [+0.028468], [+0.177 (+0.168 to +0.187)])
]

Controls use four fixed peers close in absolute weight on the corresponding edge. The pairs have similar positions by design and opposite velocities. This limits what the position comparison can tell us about the rest of the state space.

Hits count full trips. Steps include the horizon for misses. Error averages absolute differences on the same original observations, divided by the full action range. Swap and Delay give means, while Failed uses bounds, with clear meaning every condition was met.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Version], [Scalars], [Hits], [Steps], [Error], [Swap], [Delay], [Failed], [original], [65], [256], [236.8], [0.000%], [+0.206], [+35.0], [reference], [fit-03], [26], [256], [226.2], [2.912%], [+0.531], [+284.7], [clear], [partial-01], [69], [256], [236.8], [0.000%], [+0.206], [+35.0], [size], [partial-16], [144], [256], [231.7], [2.491%], [+0.201], [+29.8], [size], [fit-16], [144], [256], [225.4], [1.157%], [+0.191], [+29.3], [size], [random], [41], [136], [712.9], [14.476%], [+0.000], [+0.0], [success, error, projection, delay], [shuffled], [26], [256], [205.9], [7.268%], [+0.501], [+142.4], [error], [means], [7], [0], [999.0], [15.907%], [+0.000], [-117.8], [success, error, projection, delay], [constant], [1], [0], [999.0], [15.613%], [+0.000], [+0.0], [success, error, projection, delay], [direct], [25], [173], [457.0], [3.822%], [+0.000], [+0.0], [success, projection, delay])
]

Only the frozen choice tests the hypothesis. Random refits a new head on a fixed random set of the same width. Shuffled permutes the chosen outputs before the head. Means replaces the aligned rules by discovery means. Constant uses the average command. Direct uses an action tree with the same ceiling on stored numbers. Missing aligned paths have zero effect by design.

Small initial velocity changes are separate from acceptance. Each row gives the chosen controller and original on the same positions, then differences in steps and return.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Initial velocity], [Original hit], [Chosen hit], [Steps], [Return], [−0.002], [100.0%], [100.0%], [-9.957 (-13.137 to -7.039)], [-0.073 (-0.169 to +0.022)], [+0.002], [100.0%], [100.0%], [-15.219 (-19.242 to -11.336)], [+0.145 (+0.017 to +0.269)])
]

The direct tree reproduces the reference commands with 3.82% mean error on the original trips but arrives in only 173 of 256 resets when it drives. Shuffling the selected outputs gives 256 arrivals despite 7.27% error. The random choice gives 136 arrivals and uses 41 scalars, compared with 26 in the frozen reconstruction. It matches the number of rules. The two sets of rules need different numbers of constants. One draw cannot characterize all random assignments.

The chosen controller averaged 10.6 fewer decisions to arrival but its return was 0.109 lower. The environment charges for squared motor commands. Faster arrival need not mean a higher return. These are descriptive comparisons after selection. The engineering pass allows the replacement to amplify the intervention and therefore cannot establish a matching mechanism.

#figure(image("../docs/ars-suppression.png",width:94%),caption:[Reserved start 170, visit 2, at decision 116 after the restart. The top row is the original controller. The bottom row is its replacement. The right column suppresses the aligned response. Only the edited replacement has yet to reach the flag.])

On its first swing the lower-right car gets farthest to the right. It turns back at position -0.092, compared with -0.165 for purple. On the return it only gets back to -0.747, while purple reaches -1.175. The lower-right car reverses direction 8 times before finishing. Each other car reverses 2 times. These counts describe the filmed visit.

The example was chosen by the median difference in delay across 510 visits. The delay was greater for the smaller controller on 396 visits, equal on 74 and smaller on 40. Both the first and the second visit contribute to a single paired start. The overall estimate averages these paired starts.

== Validation estimates

35 controllers on 128 starts. The physical replay independently checked 22,400 sequences containing 3,781,949 motor commands. The original and the selected version had 0 gains and 0 losses in paired arrivals. The conservative lower bound was -2.84 percentage points. The upper limit for command error was 2.923%. These must be above −5 percentage points and below 5% of the motor range, respectively. All limits are one-sided at 95%.

The nearest eligible opposite directions were available in 128 starts. A swap copies the other response once. Its projection measures the change toward the original donor command. A hold sets the same response to zero from that decision to the end of the trip. Delay counts the added decisions until arrival or the original time limit. Both effects need positive lower limits in both versions.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Version], [Swap lower], [Delay lower], [Visits], [Arrived], [Held arrival], [original], [0.1778], [35.91], [256], [256], [256], [fit-03], [0.4452], [282.97], [256], [256], [249])
]

Arrived and Held arrival count suffixes, including both visits from a matched trip. Visits from a trip remain together in every resample. Paired mean changes below are replacement minus original, with two-sided 95% percentile intervals over starts.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Quantity], [Paired change], [Steps], [-14.227 (-24.672 to -3.727)], [Return], [-0.040 (-0.163 to +0.086)], [Swap], [+0.286 (+0.263 to +0.310)], [Delay], [+271.082 (+240.488 to +300.751)])
]

Changing the incoming velocity or position term of unit 8 leaves all other neurons intact. The largest arithmetic discrepancy was 2.94e-07. The mean sum of absolute changes in all outgoing terms was 0.8533, compared with an absolute net change of 0.6597. Opposing terms can cancel. Across pairs of neurons the largest absolute departure from additivity was 2.38e-07 before and 0.1482 after the motor bound. The latter can arise from saturation alone.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Changed term], [Projection], [Matched mean], [Excess], [Position], [+0.000002], [-0.000007], [+0.000 (-0.000 to +0.000)], [Velocity], [+0.189116], [+0.051285], [+0.138 (+0.127 to +0.149)], [Whole unit], [+0.189118], [+0.026936], [+0.162 (+0.150 to +0.175)])
]

Controls use four fixed peers close in absolute weight on the corresponding edge. The pairs have similar positions by design and opposite velocities. This limits what the position comparison can tell us about the rest of the state space.

Hits count full trips. Steps include the horizon for misses. Error averages absolute differences on the same original observations, divided by the full action range. Swap and Delay give means, while Failed uses bounds, with clear meaning every condition was met.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Version], [Scalars], [Hits], [Steps], [Error], [Swap], [Delay], [Failed], [partial-01], [69], [128], [249.9], [0.000%], [+0.189], [+41.3], [size], [partial-02], [81], [128], [249.9], [0.013%], [+0.189], [+41.3], [size], [partial-03], [82], [128], [249.9], [0.013%], [+0.189], [+41.3], [size], [partial-04], [82], [128], [250.6], [0.020%], [+0.189], [+41.3], [size], [partial-05], [82], [128], [254.3], [0.126%], [+0.189], [+41.5], [size], [partial-06], [81], [128], [256.0], [0.154%], [+0.190], [+41.3], [size], [partial-07], [93], [128], [255.7], [0.368%], [+0.189], [+40.6], [size], [partial-08], [105], [128], [255.4], [0.430%], [+0.189], [+40.1], [size], [partial-09], [117], [128], [253.4], [0.510%], [+0.189], [+39.8], [size], [partial-10], [129], [128], [254.6], [0.906%], [+0.188], [+38.9], [size], [partial-11], [130], [128], [255.5], [1.077%], [+0.190], [+39.6], [size], [partial-12], [131], [128], [252.3], [1.056%], [+0.190], [+40.3], [size], [partial-13], [131], [128], [237.0], [1.766%], [+0.191], [+38.0], [size], [partial-14], [132], [128], [241.4], [1.692%], [+0.184], [+37.0], [size], [partial-15], [144], [128], [237.8], [1.951%], [+0.183], [+35.4], [size], [partial-16], [144], [128], [241.9], [2.482%], [+0.184], [+35.5], [size])
]

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Version], [Scalars], [Hits], [Steps], [Error], [Swap], [Delay], [Failed], [fit-01], [5], [104], [808.7], [13.559%], [+0.000], [+0.0], [success, error, projection, delay], [fit-02], [21], [128], [395.1], [7.558%], [+0.000], [+0.0], [error, projection, delay], [fit-03], [26], [128], [235.6], [2.861%], [+0.475], [+312.4], [clear], [fit-04], [30], [128], [236.8], [1.839%], [+0.334], [+89.8], [clear], [fit-05], [35], [128], [235.6], [1.830%], [+0.386], [+133.4], [clear], [fit-06], [40], [128], [235.7], [1.860%], [+0.223], [+42.8], [clear], [fit-07], [56], [128], [234.2], [1.670%], [+0.253], [+49.6], [clear], [fit-08], [72], [128], [234.3], [1.666%], [+0.252], [+49.0], [size], [fit-09], [88], [128], [231.8], [1.662%], [+0.251], [+46.0], [size], [fit-10], [104], [128], [233.2], [1.586%], [+0.257], [+52.2], [size], [fit-11], [107], [128], [237.6], [1.257%], [+0.172], [+32.0], [size], [fit-12], [111], [128], [235.5], [1.196%], [+0.176], [+34.2], [size], [fit-13], [115], [128], [236.1], [1.188%], [+0.165], [+32.5], [size], [fit-14], [120], [128], [236.7], [1.186%], [+0.166], [+32.4], [size], [fit-15], [136], [128], [240.8], [1.116%], [+0.175], [+36.8], [size], [fit-16], [144], [128], [240.8], [1.116%], [+0.175], [+36.9], [size])
]

The extra diagnostic edits were ineligible for selection. Nominated substitutes unit 8 alone. Top-two substitutes the two highest-ranked responses together.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Version], [Scalars], [Hits], [Steps], [Error], [Swap], [Delay], [Failed], [original], [65], [128], [249.9], [0.000%], [+0.189], [+41.3], [reference], [nominated], [66], [128], [253.4], [0.186%], [+0.182], [+40.2], [diagnostic], [top-two], [77], [128], [257.4], [1.286%], [+0.190], [+40.1], [diagnostic])
]

== Predicting hidden responses before closing the feedback loop

Each row compares mean squared errors on the validation sample. Tree and Formula show the best error within that family. The shortest rule within the registered tolerance supplies the selected error. This rule can have a larger error than the best predictor. The exact original computation reproduced all response values, including the two motor targets. The bounded and raw motor rules are diagnostics. They do not enter the replacement readout.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Target], [Selected], [Mean], [Linear], [Tree], [Formula], [Error], [Scalars], [U0], [symbolic], [0.222], [0.102], [0.013], [0.0146], [0.0146], [4], [U1], [tree], [0.075], [0.0282], [0.0117], [0.0134], [0.0117], [15], [U2], [symbolic], [0.0109], [0.00557], [8.45e-05], [3.42e-06], [3.42e-06], [4], [U3], [symbolic], [0.29], [0.000163], [0.0109], [0.000163], [0.002], [2], [U4], [tree], [0.109], [0.0334], [0.00888], [0.0165], [0.00888], [15], [U5], [tree], [0.188], [0.0622], [0.0509], [0.0582], [0.0509], [15], [U6], [tree], [0.228], [0.117], [0.0126], [0.0199], [0.0126], [15], [U7], [tree], [0.0951], [0.0501], [0.0314], [0.0472], [0.0314], [15], [U8], [symbolic], [0.147], [0.0044], [0.00429], [0.000353], [0.000353], [4], [U9], [tree], [0.00382], [0.00227], [0.000445], [0.00119], [0.000445], [15], [U10], [symbolic], [0.359], [0.0443], [0.0288], [0.0252], [0.0271], [3], [U11], [affine], [0.157], [0.00632], [0.0367], [0.00632], [0.00632], [3], [U12], [symbolic], [0.412], [0.0229], [0.0196], [0.00955], [0.00955], [4], [U13], [tree], [9.42e-08], [9.28e-08], [6.75e-09], [9.21e-08], [8.21e-09], [7], [U14], [affine], [0.0189], [7.75e-06], [0.00148], [7.75e-06], [7.75e-06], [3], [U15], [affine], [0.0869], [0.00493], [0.0314], [0.00493], [0.00493], [3], [Raw], [symbolic], [0.21], [0.0291], [0.0269], [0.00929], [0.00929], [4], [Motor], [symbolic], [0.142], [0.0207], [0.0195], [0.00748], [0.00748], [4])
]

#pagebreak()
= Sustained MountainCar comparisons

The ARS controller already showed slower arrivals when unit 8 was kept at zero. Replaying both directions on 127 matched starts reproduced the original and suppressed runs at all previously recorded checkpoints. Independent dynamics checks covered 69,142 commands. The mean delay was 41.31 decisions. The median over individual recipients was 12.0. The large difference between these summaries indicates that the effect varied substantially.

The additional exploratory study compared continuous suppression with zeroing 8 previously matched neurons in turn and changing the layer along fixed random directions. Each random change replays the signed size of the full suppression at that decision, then stops at the end of that tape. Control draws were averaged within recipient and the two recipients within start.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Steps], [Arrival], [Outside], [Delay], [Low], [High], [Held zero], [156.76], [100.0%], [0.5%], [—], [—], [—], [Original], [115.45], [100.0%], [0.1%], [+41.31], [+34.35], [+48.19], [Other neurons], [127.75], [100.0%], [0.2%], [+29.01], [+23.25], [+34.81], [Random directions], [124.69], [100.0%], [72.7%], [+32.07], [+26.45], [+37.68])
]

After averaging the two visits for each start, the respective median delays and fractions of starts with positive delay were +38.00 and 84.3% against the original, +15.31 and 79.5% against other units, +25.94 and 78.0% against random directions.

Delay subtracts each arm’s remaining decisions from those under suppression. Low and high give paired 95% limits. Outside counts steps with at least one hidden coordinate beyond its discovery range. All arms reached the flag. These comparisons are conditional on finding paired visits.

#figure(image("../docs/car-ars.png",width:92%),caption:[Start 5, recipient 0. This example is closest to the median delay across all recipients. The extra 12 decisions illustrate a single trip. #link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/car-ars.mp4")[Film]])

#pagebreak()
= Changing the direction of PointMass motion

The trained controller tries to stay near the origin. A large displacement can show causal influence while harming task performance. We let the controller run for 250 decisions and hold one rectified output at its sampled discovery maximum for 80 decisions. The screen stops there. Replication includes 120 further decisions without the intervention. Each decision spans 0.02 simulated seconds. On 2 new pilot starts, restoration and reinsertion at both layers matched the original states and actions exactly across 1,600 commands including the unmodified arms.

The screen examined 500 units on 16 further starts. We ranked nonconstant units by the length of the average shift from the unedited position minus the root mean square distance to that average. The next direction must be at least a right angle from the first. The table gives screen means and the frozen direction of projection. Selection can inflate both effect sizes and separation.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Unit], [Held value], [Shift x], [Shift y], [Axis x], [Axis y], [Score], [L1 U142], [6.4223], [+0.13040], [+0.12990], [+0.70845], [+0.70576], [+0.18243], [L1 U18], [12.2385], [+0.01549], [-0.09882], [+0.15490], [-0.98793], [+0.09935])
]

The joint directional test passed on 128 further paired starts. Project both shifts onto their respective frozen axes. Compare the angle between the two average displacement vectors. Each lower bound must exceed its cutoff. The one-sided tail is 0.05 divided by the number of tests. We resample whole resets together for all contrasts in 10,000 draws. The two-sided 95% intervals are descriptive.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Contrast], [Mean], [95% low], [95% high], [Lower bound], [Cutoff], [Passed], [L1 U142 original], [0.18445], [0.18421], [0.18472], [0.18415], [0.01500], [Yes], [L1 U142 peers], [0.14360], [0.14337], [0.14386], [0.14332], [0.00000], [Yes], [L1 U142 random], [0.17254], [0.16870], [0.17635], [0.16781], [0.00000], [Yes], [L1 U18 original], [0.09990], [0.09984], [0.09996], [0.09983], [0.01500], [Yes], [L1 U18 peers], [0.14119], [0.14116], [0.14121], [0.14115], [0.00000], [Yes], [L1 U18 random], [0.10288], [0.09913], [0.10667], [0.09812], [0.00000], [Yes], [Separation (deg)], [126.38921], [126.23172], [126.56758], [126.19967], [60.00000], [Yes])
]

At the start of the hold 100.0% were within the target radius. Release and recovery give the percentage inside at those two instants. Distances are mean unsigned offsets from matched unedited positions. Outside counts the fraction of decisions during the hold with any hidden coordinate beyond its discovery range. Each control pools eight draws per start. The largest error in edit length was 1.7e-07.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Release], [Recovery], [Offset], [Residual], [Outside], [Original], [100.0%], [100.0%], [0.00000], [0.00000], [0.0%], [L1 U142 hold], [0.0%], [100.0%], [0.18446], [0.01015], [4.6%], [L1 U142 peers], [0.0%], [100.0%], [0.10155], [0.00328], [0.0%], [L1 U142 random], [0.3%], [98.8%], [0.07303], [0.00247], [100.0%], [L1 U18 hold], [0.0%], [100.0%], [0.09991], [0.00354], [0.0%], [L1 U18 peers], [0.0%], [100.0%], [0.11189], [0.00496], [0.3%], [L1 U18 random], [0.0%], [93.4%], [0.09872], [0.00571], [100.0%])
]

These estimates condition on one controller and on the states reached after the initial approach. Convergence toward a similar state can make different resets yield very similar responses. The test does not establish a direction code used spontaneously, or transfer to a different target.

#figure(image("../docs/point-directions.png",width:96%), caption: [Start 087, at release. The original path is teal, the first matched random direction purple and the selected unit orange. Gold outlines the goal. The scale is shared. Most control interventions also took the mass out of the goal. The joint result concerns the different predicted directions. #link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/point-directions.mp4")[Movie] · #link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/point-hold/replicate/087.npz")[Poses]])

== Hopper from reset to the end of the trip

We compared 38 branches on each of 64 fresh starts, recording 2,390,808 decisions. Speed is net forward distance divided by the scheduled 8.00 seconds. Distance stops accumulating after a fall. Peer controls suppress a different matched neuron for the full trip. Dense controls draw a direction per body and keep it fixed, matching the magnitude of the candidate's suppression at the current state.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Arm], [Speed], [Return], [Falls], [RMS edit], [Negative], [Original], [1.4096], [2409.1], [0/64], [0.000], [0.0%], [Sham], [1.4096], [2409.1], [0/64], [0.000], [0.0%], [Grid only], [1.4096], [2409.1], [0/64], [0.000], [0.0%], [Burst unit], [1.4104], [2409.9], [0/64], [0.018], [0.0%], [L0 U77], [1.4744], [2473.9], [0/64], [0.869], [0.0%], [Peers L0], [1.3925], [2392.1], [0/512], [0.734], [0.0%], [Dense L0], [1.3327], [2282.3], [45/512], [0.888], [56.7%], [L1 U233], [1.5075], [2507.0], [0/64], [0.686], [0.0%], [Peers L1], [1.4112], [2380.2], [25/512], [0.564], [0.0%], [Dense L1], [1.4009], [2400.4], [0/512], [0.669], [53.0%])
]

RMS edit is the root mean square hidden displacement over actual decisions. Negative is the fraction with a negative response after the edit, which cannot occur naturally after rectification. Pooled control counts are descriptive. Resampling gives each start equal weight.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Contrast], [Mean], [Low], [High], [Lower], [Margin], [L0 vs original], [+0.0648], [+0.0625], [+0.0671], [+0.0619], [0.03], [L0 vs peers], [+0.0818], [+0.0809], [+0.0828], [+0.0806], [0.00], [L0 vs dense], [+0.1417], [+0.1149], [+0.1689], [+0.1093], [0.00], [L1 vs original], [+0.0979], [+0.0955], [+0.1002], [+0.0951], [0.03], [L1 vs peers], [+0.0963], [+0.0817], [+0.1117], [+0.0784], [0.00], [L1 vs dense], [+0.1067], [+0.0991], [+0.1140], [+0.0974], [0.00])
]

Low and high give the paired 95% interval. Lower is the simultaneous one-sided limit with Bonferroni correction across the six comparisons. Each limit must exceed its margin. L0 U77 passed all three speed comparisons without a new fall. L1 U233 passed all three speed comparisons without a new fall.

Changes in mean speed relative to intact were L0 U77 +4.6% and L1 U233 +6.9%. The tests compare against control averages. Individual controls also improved speed. Suppressing any one of L0 U42, L1 U169, L1 U198 beat the selected neuron in the same layer on every start.

This breakdown was added after examining the registered comparisons. Faster counts the starts on which the individual control beat its layer's candidate. Falls reduce the distance estimate.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Control], [Speed], [Faster], [Falls], [L0 U134], [1.4044], [0], [0], [L0 U44], [1.3571], [0], [0], [L0 U42], [1.5986], [64], [0], [L0 U26], [1.2739], [0], [0], [L0 U113], [1.3947], [0], [0], [L0 U65], [1.4123], [0], [0], [L0 U61], [1.3882], [0], [0], [L0 U213], [1.3108], [0], [0], [L1 U191], [1.4090], [0], [0], [L1 U67], [1.4431], [0], [0], [L1 U169], [1.5328], [64], [0], [L1 U198], [1.5779], [64], [0], [L1 U104], [1.3942], [0], [0], [L1 U232], [1.0192], [1], [25], [L1 U234], [1.4750], [0], [0], [L1 U69], [1.4389], [0], [0])
]

Silencing L1 U172 throughout the trip changed a bounded motor command on 64 of 64 starts. Silencing it only at the scheduled sampling times changed a command on 0 of 64. The secondary prediction passed. These counts concern command differences, regardless of whether movement improved.

First differences occurred between decision indices 6 and 7. Full suppression of the burst increased speed on 32 of 64 starts.

Read from the top down. Teal uses the original policy. Purple adds a change in a fixed random direction. Orange holds L1 U233 at zero from the first decision. Each row has the same starting body, scale and clock. Follow the white torso markers against the vertical lines. By 8.00 seconds, teal had travelled 11.30 units, purple 11.30 and orange 12.08. All three finished upright. This is start 047, closest to the median change for this neuron. The bottom numbers compare speed across all 64 starts. Purple shows just one of the random controls.

#figure(image("../docs/hopper-speed.png",width:92%),caption:[Hopper at the end of the illustrated trial. #link("https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/hopper-speed.mp4")[Replay]])

Independent replay of the distance calculation from reward and control costs agreed within 1.97e-11 units. All sham trajectories matched. The inference concerns one fixed policy and reset law.

The collection workers averaged 23.2% of CPU capacity and 4.7% of system memory. The physics runs used the CPU. Machine GPU usage includes concurrent workloads.

== Did Qwen name useful observations?

We kept only literal observation names in each rule. For example, a rule mentioning velocity gives the predictor that field. Discovery data supply the sign of its association with the response. The predictor then ranks two new observations. We average over named fields. Missing names, zero signs and ties receive half credit. This tests variable selection. It cannot establish that the written sign is correct or that Gemma understands the rule.

Named counts targets with a literal field. Assigned is the mean accuracy using each target’s own list. Shuffled is the exact expectation after reassigning lists within a layer and basis. Uniform uses all fields equally. Only varying responses were mixed. Discovery-constant targets remain in both denominators as unrotated placeholders. Half credit corresponds to 50%. Gains are in percentage points with paired 95% bootstrap intervals.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Basis], [Named], [Assigned], [Shuffled], [Uniform], [Gain (pp)], [Ant native], [711/1024], [51.99%], [51.73%], [51.69%], [+0.26 (+0.10 to +0.43)], [Ant rotated], [810/1024], [52.92%], [52.93%], [52.43%], [−0.01 (−0.35 to +0.33)], [Car ARS native], [16/16], [68.16%], [64.90%], [64.65%], [+3.26 (+1.78 to +4.80)], [Car ARS rotated], [16/16], [71.29%], [68.19%], [66.60%], [+3.10 (+1.54 to +4.57)], [Car PPO native], [128/128], [77.36%], [75.02%], [73.12%], [+2.34 (+1.64 to +3.07)], [Car PPO rotated], [128/128], [74.82%], [72.90%], [71.70%], [+1.92 (+1.36 to +2.47)], [PointMass native], [163/500], [50.80%], [50.52%], [52.27%], [+0.28 (+0.12 to +0.43)], [PointMass rotated], [197/500], [51.67%], [50.81%], [52.65%], [+0.86 (+0.56 to +1.15)], [Swimmer native], [128/128], [65.58%], [66.02%], [67.02%], [−0.44 (−0.89 to +0.01)], [Swimmer rotated], [122/128], [65.76%], [65.33%], [65.70%], [+0.43 (−0.11 to +0.99)], [Hopper native], [484/512], [60.17%], [59.28%], [58.22%], [+0.89 (+0.56 to +1.22)], [Hopper rotated], [493/512], [59.79%], [59.48%], [58.70%], [+0.31 (−0.00 to +0.61)], [Walker native], [90/128], [55.04%], [54.94%], [60.40%], [+0.09 (−0.29 to +0.48)], [Walker rotated], [95/128], [55.35%], [55.37%], [58.78%], [−0.03 (−0.66 to +0.58)])
]

On Swimmer, prediction accuracy was 65.58% with the observations named for each neuron and 66.02% with shuffled lists. The difference was −0.44 percentage points (95% interval −0.89 to +0.01). The point estimate goes against the prediction. The interval includes zero.

Native minus rotated gains in percentage points follow. Ant +0.27 (−0.07 to +0.61). Car ARS +0.16 (−1.67 to +2.08). Car PPO +0.42 (−0.10 to +0.96). PointMass −0.58 (−0.81 to −0.34). Swimmer −0.87 (−1.53 to −0.17). Hopper +0.58 (+0.13 to +1.07). Walker +0.12 (−0.61 to +0.82).

Retrospective checks cover Ant, Car ARS, Car PPO, PointMass. Only the Swimmer native comparison has a designated decision. The other estimates are descriptive. All calibration failures still apply.

#link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/reports/field-protocol.md")[Field comparison protocol and limitations]

== When can sampling miss a response?

99 Ant neurons stayed constant in the discovery sample. 10 changed between sampled frames on those same trips. On new test trips we saw 7 change in the sample and 12 in the full recordings. Across discovery, validation and test, 16 distinct neurons changed from their sampled value.

Start with the neurons whose sampled discovery responses were exactly constant. Count how many ever differed from that value in each recording. The test sample is a subset of the full test. The last column counts distinct units across all three full splits.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Actor], [Constant], [Discovery], [Validation], [Test sample], [Full test], [Any], [Ant], [99], [10], [6], [7], [12], [16], [Car ARS], [0], [0], [0], [0], [0], [0], [Car PPO], [0], [0], [0], [0], [0], [0], [PointMass], [221], [0], [0], [0], [0], [0], [Swimmer], [0], [0], [0], [0], [0], [0], [Hopper], [100], [4], [4], [0], [4], [4], [Walker], [0], [0], [0], [0], [0], [0])
]

Each cell below gives sampled observations / all recorded observations. Trips ending at reset contribute their initial observation. Long trips contribute more to these counts.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Actor], [Discovery], [Validation], [Test], [Ant], [7,470 / 16,616], [3,717 / 9,922], [7,466 / 13,149], [Car ARS], [8,192 / 62,336], [4,096 / 31,983], [8,192 / 61,981], [Car PPO], [8,192 / 77,511], [4,096 / 38,060], [8,192 / 76,906], [PointMass], [8,192 / 256,000], [4,096 / 128,000], [8,192 / 256,000], [Swimmer], [8,192 / 256,000], [4,096 / 128,000], [8,192 / 256,000], [Hopper], [8,192 / 256,000], [4,096 / 128,000], [8,192 / 256,000], [Walker], [8,192 / 309,133], [4,096 / 154,740], [8,192 / 309,351])
]

This retrospective check leaves every original score and exclusion in place. A quiet sample cannot establish inactivity on other inputs. A single departure does not show that the neuron controls movement.

== When did the grid miss activity?

The first two columns count changes from the discovery reference across all frames and neurons, then only between the first two sampled frames on each trip. The remaining columns count neuron and trip pairs. Each pair counts once if any change was detected. Rows with no departures are omitted.

#block(breakable: false)[
#set text(size: 8.5pt)
#table(columns: (1.7fr, 1fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.4pt + rgb("#95aeb1"), fill: (_, y) => if y == 0 {rgb("#e7f3f1")}, [Split], [Changes], [First gap], [Full], [Grid], [Random], [Ant discovery], [35], [6], [14], [0], [3.00], [Ant validation], [4819], [22], [18], [11], [11.55], [Ant test], [62], [0], [26], [19], [15.77], [Hopper discovery], [9024], [4416], [958], [0], [229.81], [Hopper validation], [4502], [2197], [474], [0], [114.65], [Hopper test], [9009], [4413], [955], [0], [229.47])
]

Random is the expected count under uniform sampling without replacement from the interior of each saved trip, keeping both endpoints and the original budget. For M interior frames, d changes and k draws, the probability of missing every change is C(M−d, k) divided by C(M, k) unless an endpoint already shows a change. C counts subsets. The original grid necessarily misses these neurons on discovery by selection. Random timing can miss changes that the grid captured on new trips.

Hopper neuron L1 U172 had a positive response on every one of 640 recorded discovery, validation and test trips. Across all trips, positive responses occurred only within the range of decision indices 6 to 12. The sample went straight from index 0 to 32, so every recorded example sent to Qwen showed zero.

#figure(image("../docs/hopper-activity.svg",width:100%),caption:[Hopper on held-out trips. Each bar counts active trips at one decision. The last column counts later active frames.])

The missed burst is a retrospective example of a sampling limitation. It does not establish a role in takeoff or any other movement.

#figure(image("../docs/goal-response-discovery.png", width: 100%), caption: [Discovery control diagnostic across 32 paired starts. After five decisions the sustained goal change minus the one-action pulse was -0.021141 simulator units (pointwise paired 95% interval -0.036823 to -0.004269). The discovery endpoint was known when this time course was added. The original five-decision test and candidate set are unchanged.])

#figure(image("../docs/goal-response-test.png", width: 100%), caption: [Steering test control diagnostic across 128 paired starts. After five decisions the sustained goal change minus the one-action pulse was -0.019817 simulator units (pointwise paired 95% interval -0.030134 to -0.009308). The discovery endpoint was known when this time course was added. The original five-decision test and candidate set are unchanged.])
