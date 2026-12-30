<!-- run-record -->
# Replacing the shallow MountainCar controller

[Preregistered comparison](../../ars-circuit-protocol.md) · [Implementation review](../../reviews/37-ars-circuit.md) · [Reproduction](../../../docs/ars-circuit.md) · [Frozen choice](../../../results/ars-circuit/freeze.json) · [All raw evidence](../../../results/ars-circuit/)

The validation choice fit-03 passed on the selection data. Independent assessment is pending. It uses rules for units 4, 8, 11 and 26 numerical values compared with 65 in the original network. It reached the flag on 128 of 128 starts, compared with 128 for the original. The average difference in commands was 2.86% of the full motor range. Silencing unit 8 added 312.4 decisions in the replacement and 41.3 in the original. The test required the same direction of change. The magnitude differed substantially.

Use the observed position x and signed velocity v. Rule 4 is a depth-3 tree. It first asks whether x is at most 0.06340. Its 7 splits lead to 8 constant leaves. Rule 8 takes the positive part of 0.10045 -5.85750 v +14.12524 abs(v − 0.03957). Rule 11 takes the positive part of -0.13794 -1.21616 x +11.85138 v. Negative values become zero. With these outputs, the raw command is 0.28632 +0.70219 rule4 -0.81319 rule8 +0.44846 rule11. The hyperbolic tangent limits the push to the motor range. Coefficients here are rounded. As the car moves faster to the left, the velocity rule gives a larger response. Through its negative weight this pushes the command to the left, all else equal.

The two-rule version reached the flag on 128 of 128 validation starts. Its command error was 7.56%, and it had no aligned unit 8. The selected reconstruction has 3 wired responses, 7 tree splits and 4 weighted expression terms. It has 0 original coefficients and 26 fitted scalars. The original normalization needs 6 extra values, excluded from the size criterion. Compactness here counts numbers. It does not measure execution time or cognitive difficulty. Preserving the signs of two particular changes does not establish that the internal calculations are interchangeable.

![Validation only. Teal replaces the least influential hidden functions first, keeping the original readout. Purple reconstructs with the most influential rules first and refits the readout. The horizontal axis counts substituted units for teal and retained rules for purple. Dashed lines mark acceptance thresholds. The outlined dot marks the frozen version. The last four panels use one-sided confidence limits, not averages.](../../../docs/ars-circuit.svg)

Validation only. Teal replaces the least influential hidden functions first, keeping the original readout. Purple reconstructs with the most influential rules first and refits the readout. The horizontal axis counts substituted units for teal and retained rules for purple. Dashed lines mark acceptance thresholds. The outlined dot marks the frozen version. The last four panels use one-sided confidence limits, not averages.

## Validation estimates

35 controllers on 128 starts. The physical replay independently checked 22,400 sequences containing 3,781,949 motor commands. The original and the selected version had 0 gains and 0 losses in paired arrivals. The conservative lower bound was -2.84 percentage points. The upper limit for command error was 2.923%. These must be above −5 percentage points and below 5% of the motor range, respectively. All limits are one-sided at 95%.

The nearest eligible opposite directions were available in 128 starts. A swap copies the other response once. Its projection measures the change toward the original donor command. A hold sets the same response to zero from that decision to the end of the trip. Delay counts the added decisions until arrival or the original time limit. Both effects need positive lower limits in both versions.

| Version | Swap lower | Delay lower | Visits | Arrived | Held arrival |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 0.1778 | 35.91 | 256 | 256 | 256 |
| fit-03 | 0.4452 | 282.97 | 256 | 256 | 249 |

Arrived and Held arrival count suffixes, including both visits from a matched trip. Visits from a trip remain together in every resample. Paired mean changes below are replacement minus original, with two-sided 95% percentile intervals over starts.

| Quantity | Paired change |
| --- | ---: |
| Steps | -14.227 (-24.672 to -3.727) |
| Return | -0.040 (-0.163 to +0.086) |
| Swap | +0.286 (+0.263 to +0.310) |
| Delay | +271.082 (+240.488 to +300.751) |

Changing the incoming velocity or position term of unit 8 leaves all other neurons intact. The largest arithmetic discrepancy was 2.94e-07. The mean sum of absolute changes in all outgoing terms was 0.8533, compared with an absolute net change of 0.6597. Opposing terms can cancel. Across pairs of neurons the largest absolute departure from additivity was 2.38e-07 before and 0.1482 after the motor bound. The latter can arise from saturation alone.

| Changed term | Projection | Matched mean | Excess |
| --- | ---: | ---: | ---: |
| Position | +0.000002 | -0.000007 | +0.000 (-0.000 to +0.000) |
| Velocity | +0.189116 | +0.051285 | +0.138 (+0.127 to +0.149) |
| Whole unit | +0.189118 | +0.026936 | +0.162 (+0.150 to +0.175) |

Controls use four fixed peers close in absolute weight on the corresponding edge. The pairs have similar positions by design and opposite velocities. This limits what the position comparison can tell us about the rest of the state space.

Hits count full trips. Steps include the horizon for misses. Error averages absolute differences on the same original observations, divided by the full action range. Swap and Delay give means, while Failed uses bounds, with clear meaning every condition was met.

| Version | Scalars | Hits | Steps | Error | Swap | Delay | Failed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| partial-01 | 69 | 128 | 249.9 | 0.000% | +0.189 | +41.3 | size |
| partial-02 | 81 | 128 | 249.9 | 0.013% | +0.189 | +41.3 | size |
| partial-03 | 82 | 128 | 249.9 | 0.013% | +0.189 | +41.3 | size |
| partial-04 | 82 | 128 | 250.6 | 0.020% | +0.189 | +41.3 | size |
| partial-05 | 82 | 128 | 254.3 | 0.126% | +0.189 | +41.5 | size |
| partial-06 | 81 | 128 | 256.0 | 0.154% | +0.190 | +41.3 | size |
| partial-07 | 93 | 128 | 255.7 | 0.368% | +0.189 | +40.6 | size |
| partial-08 | 105 | 128 | 255.4 | 0.430% | +0.189 | +40.1 | size |
| partial-09 | 117 | 128 | 253.4 | 0.510% | +0.189 | +39.8 | size |
| partial-10 | 129 | 128 | 254.6 | 0.906% | +0.188 | +38.9 | size |
| partial-11 | 130 | 128 | 255.5 | 1.077% | +0.190 | +39.6 | size |
| partial-12 | 131 | 128 | 252.3 | 1.056% | +0.190 | +40.3 | size |
| partial-13 | 131 | 128 | 237.0 | 1.766% | +0.191 | +38.0 | size |
| partial-14 | 132 | 128 | 241.4 | 1.692% | +0.184 | +37.0 | size |
| partial-15 | 144 | 128 | 237.8 | 1.951% | +0.183 | +35.4 | size |
| partial-16 | 144 | 128 | 241.9 | 2.482% | +0.184 | +35.5 | size |

| Version | Scalars | Hits | Steps | Error | Swap | Delay | Failed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fit-01 | 5 | 104 | 808.7 | 13.559% | +0.000 | +0.0 | success, error, projection, delay |
| fit-02 | 21 | 128 | 395.1 | 7.558% | +0.000 | +0.0 | error, projection, delay |
| fit-03 | 26 | 128 | 235.6 | 2.861% | +0.475 | +312.4 | clear |
| fit-04 | 30 | 128 | 236.8 | 1.839% | +0.334 | +89.8 | clear |
| fit-05 | 35 | 128 | 235.6 | 1.830% | +0.386 | +133.4 | clear |
| fit-06 | 40 | 128 | 235.7 | 1.860% | +0.223 | +42.8 | clear |
| fit-07 | 56 | 128 | 234.2 | 1.670% | +0.253 | +49.6 | clear |
| fit-08 | 72 | 128 | 234.3 | 1.666% | +0.252 | +49.0 | size |
| fit-09 | 88 | 128 | 231.8 | 1.662% | +0.251 | +46.0 | size |
| fit-10 | 104 | 128 | 233.2 | 1.586% | +0.257 | +52.2 | size |
| fit-11 | 107 | 128 | 237.6 | 1.257% | +0.172 | +32.0 | size |
| fit-12 | 111 | 128 | 235.5 | 1.196% | +0.176 | +34.2 | size |
| fit-13 | 115 | 128 | 236.1 | 1.188% | +0.165 | +32.5 | size |
| fit-14 | 120 | 128 | 236.7 | 1.186% | +0.166 | +32.4 | size |
| fit-15 | 136 | 128 | 240.8 | 1.116% | +0.175 | +36.8 | size |
| fit-16 | 144 | 128 | 240.8 | 1.116% | +0.175 | +36.9 | size |

The extra diagnostic edits were ineligible for selection. Nominated substitutes unit 8 alone. Top-two substitutes the two highest-ranked responses together.

| Version | Scalars | Hits | Steps | Error | Swap | Delay | Failed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 65 | 128 | 249.9 | 0.000% | +0.189 | +41.3 | reference |
| nominated | 66 | 128 | 253.4 | 0.186% | +0.182 | +40.2 | diagnostic |
| top-two | 77 | 128 | 257.4 | 1.286% | +0.190 | +40.1 | diagnostic |

## Predicting hidden responses before closing the feedback loop

Each row compares mean squared errors on the validation sample. Tree and Formula show the best error within that family. The shortest rule within the registered tolerance supplies the selected error. This rule can have a larger error than the best predictor. The exact original computation reproduced all response values, including the two motor targets. The bounded and raw motor rules are diagnostics. They do not enter the replacement readout.

| Target | Selected | Mean | Linear | Tree | Formula | Error | Scalars |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U0 | symbolic | 0.222 | 0.102 | 0.013 | 0.0146 | 0.0146 | 4 |
| U1 | tree | 0.075 | 0.0282 | 0.0117 | 0.0134 | 0.0117 | 15 |
| U2 | symbolic | 0.0109 | 0.00557 | 8.45e-05 | 3.42e-06 | 3.42e-06 | 4 |
| U3 | symbolic | 0.29 | 0.000163 | 0.0109 | 0.000163 | 0.002 | 2 |
| U4 | tree | 0.109 | 0.0334 | 0.00888 | 0.0165 | 0.00888 | 15 |
| U5 | tree | 0.188 | 0.0622 | 0.0509 | 0.0582 | 0.0509 | 15 |
| U6 | tree | 0.228 | 0.117 | 0.0126 | 0.0199 | 0.0126 | 15 |
| U7 | tree | 0.0951 | 0.0501 | 0.0314 | 0.0472 | 0.0314 | 15 |
| U8 | symbolic | 0.147 | 0.0044 | 0.00429 | 0.000353 | 0.000353 | 4 |
| U9 | tree | 0.00382 | 0.00227 | 0.000445 | 0.00119 | 0.000445 | 15 |
| U10 | symbolic | 0.359 | 0.0443 | 0.0288 | 0.0252 | 0.0271 | 3 |
| U11 | affine | 0.157 | 0.00632 | 0.0367 | 0.00632 | 0.00632 | 3 |
| U12 | symbolic | 0.412 | 0.0229 | 0.0196 | 0.00955 | 0.00955 | 4 |
| U13 | tree | 9.42e-08 | 9.28e-08 | 6.75e-09 | 9.21e-08 | 8.21e-09 | 7 |
| U14 | affine | 0.0189 | 7.75e-06 | 0.00148 | 7.75e-06 | 7.75e-06 | 3 |
| U15 | affine | 0.0869 | 0.00493 | 0.0314 | 0.00493 | 0.00493 | 3 |
| Raw | symbolic | 0.21 | 0.0291 | 0.0269 | 0.00929 | 0.00929 | 4 |
| Motor | symbolic | 0.142 | 0.0207 | 0.0195 | 0.00748 | 0.00748 | 4 |
<!-- end-run-record -->
