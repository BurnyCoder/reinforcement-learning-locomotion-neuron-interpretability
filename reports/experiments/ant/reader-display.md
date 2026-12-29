# What did the reader choose on each observation pair?

This descriptive display was specified during blinded inference, after calibration and before calculating the full held-out scores. The [registered H2 decision](../../preregistration.md) stays fixed. The [validation failure](../../../results/ant-sb3/language/calibrate/calibration.json) motivates looking for repeated answer sequences. Work on [judges' sensitivity to position](https://aclanthology.org/2025.ijcnlp-long.18/) motivates caution in interpreting side preferences. Here the task is comparing physical responses, with a known ordering for every pair. The reader role follows the distinction between writing and testing explanations in [Goodfire's study](https://www.goodfire.com/research/neurons-as-an-interpretable-basis).

## Planned display

Preserve the original order of all common observation pairs, with dividers at the actual request boundaries. For each pair, show the fraction of all assigned targets choosing A, separately for native and rotated panels. A missing prediction contributes zero to the frequency. Plot the reference fraction with larger response on side A, assigning half to an exact tie. Show the common no-description answer separately. Retain the placeholder coordinates that were constant on the discovery sample. Count the fraction of exact matches to the entire no-description sequence across targets.

Let readers compare the printed inputs, target value, reader answer and absent-description answer for any target and pair. Target values are the exact stored precision used for grading, standardized by the discovery mean and scale before any rotation. A discovery-constant coordinate uses a scale of one and stays in its original slot. Use the same mixed target index throughout a panel. A rotated index identifies a coordinate of a mixture, with no claimed correspondence to the neuron at that index.

## Limits

Positions have different observation pairs. A recurring choice sequence can reflect pair content, output position, example order or the prompt format. We cannot separate these explanations without manipulating order or content. We will not use this plot to select targets, alter the prompt, choose an alternative reader or remove any failed observations. The [reader audit](../../../src/publication/blind.py) must verify every answer and label before the public view appears.
