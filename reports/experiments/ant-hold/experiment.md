<!-- run-record -->
# Ant · sustained single-unit interventions

[Protocol](../../ant-clamp-protocol.md) · [Raw records](../../../results/ant-hold/) · [Reproduction](../../../docs/ant-holds.md) · [Review](../../reviews/17-ant-clamp-design.md)

The goal remains fixed. After 4 ordinary decisions, one hidden output is held for 40 decisions, then released for up to 80 more. A success ends the trial. These additional experiments follow the negative five-step target-swap test. They ask whether changing one response for longer produces a visible, repeatable movement.

Identity reinsertion reproduced the original poses, commands and health records in all 4 layers on 2 pilot starts.

## Discovery screen

Across 16 new bodies, 49,152 unit, level and start combinations tested zero, an upper percentile and the largest sampled activation. Repeated values reuse the same deterministic trajectory. The stability criterion held in 81.2% of these combinations. Selection favored a large mean with low variation across starts.

| Outcome | Unit | Level | Value | Mean | SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rightward shift | L0 U217 | maximum | 5.5301 | -1.160 | 0.456 |
| Counterclockwise turn | L3 U34 | maximum | 20.3753 | +75.052 | 44.857 |
| Reduced progress | L1 U3 | maximum | 25.5171 | +6.097 | 0.938 |

Discovery means are signed raw changes. Leftward travel and counterclockwise rotation are positive. Lost progress is positive for slowing along the initial goal axis. Movement is in simulator units and torso rotation is in degrees. Rotation and direction of travel can differ. These estimates were used to select the neurons.

## Fresh starts and matched interventions

Replication used 128 new starts with targets within 15 degrees of the positive horizontal axis. The first table uses signs fixed by discovery. Each directional change must exceed the practical minimum. Each control advantage must exceed zero. Lower bounds use the 0.05/9 quantile of 10,000 paired reset resamples. At least 90% of held trials must remain upright and healthy. Ordinary 95% intervals are pointwise.

| Neuron | Minimum | Effect low | Peer low | Random low | Stable | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 U217 | 0.5 | +0.774 | +1.070 | +0.971 | 95.3% | Pass |
| L3 U34 | 30.0 | +43.474 | +61.355 | +33.160 | 97.7% | Pass |
| L1 U3 | 0.8 | +5.715 | +2.325 | +1.848 | 92.2% | Pass |

## L0 U217 · Rightward shift

Signed effect +0.958 (+0.820 to +1.091). Advantage over matched peers +1.206 (+1.102 to +1.306) and random directions +1.112 (+1.003 to +1.216). The representative start is 35, closest to the median signed change. Each row below shows the three raw changes from the intact controller at release. Arrival is measured through the end of the limited recovery window.

| Intervention | Left | Turn (°) | Lost | Stable | Arrival | Outside |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.000 | +0.000 | +0.000 | 88.3% | 93.8% | — |
| Full | -0.958 | -4.743 | +1.207 | 95.3% | 95.3% | 8.4% |
| Sham | +0.000 | +0.000 | +0.000 | 88.3% | 93.8% | 9.0% |
| Half | -0.558 | -1.621 | +0.473 | 93.0% | 98.4% | 6.7% |
| Pulse | +0.082 | +0.007 | -0.183 | 91.4% | 99.2% | 0.3% |
| Peer | +0.248 | +1.598 | +2.268 | 94.0% | 93.8% | 6.9% |
| Random | +0.154 | +2.469 | +0.891 | 89.5% | 94.3% | 100.0% |

## L3 U34 · Counterclockwise turn

Signed effect +55.539 (+45.748 to +68.341). Advantage over matched peers +68.313 (+63.032 to +73.083) and random directions +40.770 (+35.036 to +46.274). The representative start is 14, closest to the median signed change. Each row below shows the three raw changes from the intact controller at release. Arrival is measured through the end of the limited recovery window.

| Intervention | Left | Turn (°) | Lost | Stable | Arrival | Outside |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.000 | +0.000 | +0.000 | 88.3% | 93.8% | — |
| Full | +0.223 | +55.539 | +4.930 | 97.7% | 89.1% | 2.4% |
| Sham | +0.000 | +0.000 | +0.000 | 88.3% | 93.8% | 5.4% |
| Half | +0.387 | +14.160 | +0.484 | 96.9% | 96.9% | 3.3% |
| Pulse | +0.157 | +4.326 | -0.016 | 90.6% | 98.4% | 0.0% |
| Peer | +0.103 | -12.774 | +1.812 | 85.6% | 91.3% | 8.0% |
| Random | +0.256 | +14.769 | +3.503 | 73.0% | 78.1% | 100.0% |

## L1 U3 · Reduced progress

Signed effect +5.984 (+5.776 to +6.171). Advantage over matched peers +2.489 (+2.363 to +2.616) and random directions +1.988 (+1.877 to +2.097). The representative start is 71, closest to the median signed change. Each row below shows the three raw changes from the intact controller at release. Arrival is measured through the end of the limited recovery window.

| Intervention | Left | Turn (°) | Lost | Stable | Arrival | Outside |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.000 | +0.000 | +0.000 | 88.3% | 93.8% | — |
| Full | +0.171 | +59.722 | +5.984 | 92.2% | 76.6% | 14.4% |
| Sham | +0.000 | +0.000 | +0.000 | 88.3% | 93.8% | 10.7% |
| Half | -0.008 | +34.488 | +5.364 | 99.2% | 90.6% | 1.5% |
| Pulse | +0.117 | -5.126 | +0.231 | 85.9% | 93.0% | 0.1% |
| Peer | +0.082 | +7.182 | +3.495 | 85.3% | 85.5% | 14.6% |
| Random | +0.139 | +17.219 | +3.996 | 83.9% | 83.9% | 100.0% |

Outside is the mean fraction of edited steps where at least one layer coordinate lies beyond its discovery range. A half-strength hold moves the current response halfway to the selected value on each step. A pulse lasts one decision. Random directions use the signed perturbation magnitude recorded in the corresponding full treatment.

Simultaneous changes across several motion measures imply that an edit can have more than one consequence. Holding even a naturally observed value across strides can put the network into a state it rarely visits on its own.
<!-- end-run-record -->
