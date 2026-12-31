# Independent CPU verification of the locomotion release

The reference release is [76431cd1](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/tree/76431cd118294ffd0476317aa68fb13922060a46). This is a retrospective check of existing observations. It neither registers new scientific hypotheses nor replaces the original [protocol](../preregistration.md), [amendments](../amendment-01.md), [transfer design](../transfer-protocol.md) or subsequent experiment protocols. We use those documents, source implementations and measurements as evidence. Earlier reviews are excluded as sources for our verdicts.

## Verification plan

- Compare the archived commands with [targeted CPU replays](cpu-replay-design.md). Preserve disagreements and incomplete comparisons. Keep language generation and unfinished experiments paused.
- Check the reader inputs and labels, known-answer controls, held-out rule predictions and paired interventions against the original records. Test whether a displayed comparison can distinguish its two inputs. Keep the published scores even if a measurement limitation emerges.
- Reconstruct the sustained interventions from paired trials. Check the planned arm comparisons, decision thresholds, direction, time window and example selection. Retain the illustrations even when the lower index tie rule gives another example.
- Recompute the [MountainCar circuit criteria](../ars-circuit-protocol.md) on validation and reserved starts. Compare recorded control sequences with [Gym's equations](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py). Check errors on common inputs separately from trips under each controller's own actions. Require the registered selection, all gates and paired summary values to agree, allowing only numerical roundoff.
- Match report text, numerical tables, visual encodings and source links to the underlying data. Keep observations and interventions from a reset together. A [confidence interval](https://neurips.cc/public/guides/PaperChecklist) over fresh starts does not measure uncertainty across independently trained policies.
- Keep original runs and locked files intact. Check tracked asset retention, the rebuilt paper, the explorer and both public Hub cards. Record the limitations of coverage and any retraining required.
