<!-- run-record -->
# Qwen and the choice of observations

[Design](../../field-protocol.md) · [Raw records](../../../results/rule-fields/) · [Reproduction](../../../docs/rule-fields.md) · [Interpretation](learnings.md)

We kept only literal observation names in each rule. For example, a rule mentioning velocity gives the predictor that field. Discovery data supply the sign of its association with the response. The predictor then ranks two new observations. We average over named fields. Missing names, zero signs and ties receive half credit. This tests variable selection. It cannot establish that the written sign is correct or that Gemma understands the rule.

Named counts targets with a literal field. Assigned is the mean accuracy using each target’s own list. Shuffled is the exact expectation after reassigning lists within a layer and basis. Uniform uses all fields equally. Only varying responses were mixed. Discovery-constant targets remain in both denominators as unrotated placeholders. Half credit corresponds to 50%. Gains are in percentage points with paired 95% bootstrap intervals.

| Basis | Named | Assigned | Shuffled | Uniform | Gain (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ant native | 711/1024 | 51.99% | 51.73% | 51.69% | +0.26 (+0.10 to +0.43) |
| Ant rotated | 810/1024 | 52.92% | 52.93% | 52.43% | −0.01 (−0.35 to +0.33) |
| Car ARS native | 16/16 | 68.16% | 64.90% | 64.65% | +3.26 (+1.78 to +4.80) |
| Car ARS rotated | 16/16 | 71.29% | 68.19% | 66.60% | +3.10 (+1.54 to +4.57) |
| Car PPO native | 128/128 | 77.36% | 75.02% | 73.12% | +2.34 (+1.64 to +3.07) |
| Car PPO rotated | 128/128 | 74.82% | 72.90% | 71.70% | +1.92 (+1.36 to +2.47) |
| PointMass native | 163/500 | 50.80% | 50.52% | 52.27% | +0.28 (+0.12 to +0.43) |
| PointMass rotated | 197/500 | 51.67% | 50.81% | 52.65% | +0.86 (+0.56 to +1.15) |
| Swimmer native | 128/128 | 65.58% | 66.02% | 67.02% | −0.44 (−0.89 to +0.01) |
| Swimmer rotated | 122/128 | 65.76% | 65.33% | 65.70% | +0.43 (−0.11 to +0.99) |
| Hopper native | 484/512 | 60.17% | 59.28% | 58.22% | +0.89 (+0.56 to +1.22) |
| Hopper rotated | 493/512 | 59.79% | 59.48% | 58.70% | +0.31 (−0.00 to +0.61) |
| Walker native | 90/128 | 55.04% | 54.94% | 60.40% | +0.09 (−0.29 to +0.48) |
| Walker rotated | 95/128 | 55.35% | 55.37% | 58.78% | −0.03 (−0.66 to +0.58) |

On Swimmer, prediction accuracy was 65.58% with the observations named for each neuron and 66.02% with shuffled lists. The difference was −0.44 percentage points (95% interval −0.89 to +0.01). The point estimate goes against the prediction. The interval includes zero.

Native minus rotated gains in percentage points follow. Ant +0.27 (−0.07 to +0.61). Car ARS +0.16 (−1.67 to +2.08). Car PPO +0.42 (−0.10 to +0.96). PointMass −0.58 (−0.81 to −0.34). Swimmer −0.87 (−1.53 to −0.17). Hopper +0.58 (+0.13 to +1.07). Walker +0.12 (−0.61 to +0.82).

Retrospective checks cover Ant, Car ARS, Car PPO, PointMass. Only the Swimmer native comparison has a designated decision. The other estimates are descriptive. All calibration failures still apply.

[Field comparison protocol and limitations](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/reports/field-protocol.md)
<!-- end-run-record -->
