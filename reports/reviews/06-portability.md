# Review before locking the Ant study

## Which numerical comparison does the model release support?

I traced the [download manifest](../../results/reference/hub-download.json) to the [published model](https://huggingface.co/BurnyCoder/GoalReachAnt/tree/70fa37e7162f2dd750f16b9b4c56c3673b9b6106) and [upstream bytes](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/GoalReachAnt_model.zip). The Hub ZIP and source file share their SHA-256. Every corresponding weight and bias of the deterministic mean path was compared directly, followed by every saved action in the corrected pilot and a closed-loop reconstruction of the first trip. The [verifier](../../scripts/goalreachant_hub.py) uses the [SafeTensors loader](https://huggingface.co/docs/safetensors/api/torch) for inference. These checks do not cover the critic or stochastic policy distribution. They use a different observation archive from the [original numerical correction](../amendment-01.md). Adding those counts together would inflate the amount of independent evidence.

## Can a fresh checkout verify the locked inputs?

[Git end-of-line conversion](https://git-scm.com/docs/gitattributes#_end_of_line_conversion) changes Windows JSON record delimiters to LF in this repository. A byte digest of the pre-conversion files would differ from a fresh checkout. The [pre-test preparation](../../src/locomotion/freeze.py) now canonicalizes only the line endings of the JSON inputs before recording their hashes. It compares parsed contents before replacement. Raw language archives are bound in name order with line endings standardized during hashing. Source, weights and arrays retain their original byte checks. The change leaves the controller, prompt generation, calibration thresholds, random streams, contrast definitions and primary test intact.

Before locking, verify the digests of the two physical samples. Confirm that the calibration model matches the reader, and the frozen model and field order match every archived writer answer. Retain all invalid responses with an empty description as specified. The [tests](../../tests/test_freeze.py) cover content changes, incorrect ordering, calibration failure, reader substitution and a text record containing literal escaped line endings. A failed calibration blocks a positive language interpretation. It does not gate the numerical tests.

## How can a format check mislead?

The [writer](../../src/locomotion/prompts.py) requests a word budget. Its structured response schema enforces required fields and does not cap prose length. The [progress ledger](../progress.md) therefore reports schema completion and over-budget replies separately. All records enter the predefined workflow unchanged. A well-formed answer can still invent a relation even for a constant neuron. Pair accuracy, untied accuracy, activity ties and calibration must accompany any language finding. The rotated panel includes unrotated discovery-constant placeholders so the two inventories align. Only varying axes enter the primary H1 rotation score.

## Remaining threats

Single training seed, early turning sensitivity, shared goals in the shuffled control, and a small set of common observation pairs limit generalization. Candidate selection on discovery maximizes apparent steering, so the discovery effect magnitudes are biased upward. A matched random direction can cause negative post-ReLU coordinates and must stay a disruption control. No result from this review can establish a held-out neuron role. Validate the actual archive after locking, then report both positive and negative outcomes under the [prospective criteria](../preregistration.md).
