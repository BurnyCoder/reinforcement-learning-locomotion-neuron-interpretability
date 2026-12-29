# What did the reader choose on each observation pair?

This descriptive display was specified during blinded inference, after calibration and before calculating the full held-out scores. The [registered H2 decision](../../preregistration.md) stays fixed. The [validation failure](../../../results/ant-sb3/language/calibrate/calibration.json) motivates looking for repeated answer sequences. Work on [judges' sensitivity to position](https://aclanthology.org/2025.ijcnlp-long.18/) motivates caution in interpreting side preferences. Here the task is comparing physical responses, with a known ordering for every pair. The reader role follows the distinction between writing and testing explanations in [Goodfire's study](https://www.goodfire.com/research/neurons-as-an-interpretable-basis).

## Planned display

Preserve the original order of all common observation pairs, with dividers at the actual request boundaries. For each pair, show the fraction of all assigned targets choosing A, separately for native and rotated panels. A missing prediction contributes zero to the frequency. Plot the reference fraction with larger response on side A, assigning half to an exact tie. Show the common no-description answer separately. Retain the placeholder coordinates that were constant on the discovery sample. Count the fraction of exact matches to the entire no-description sequence across targets.

Let readers compare the printed inputs, target value, reader answer and absent-description answer for any target and pair. Target values are the exact stored precision used for grading, standardized by the discovery mean and scale before any rotation. A discovery-constant coordinate uses a scale of one and stays in its original slot. Use the same mixed target index throughout a panel. A rotated index identifies a coordinate of a mixture, with no claimed correspondence to the neuron at that index.

## Limits

Positions have different observation pairs. A recurring choice sequence can reflect pair content, output position, example order or the prompt format. We cannot separate these explanations without manipulating order or content. We will not use this plot to select targets, alter the prompt, choose an alternative reader or remove any failed observations. The [reader audit](../../../src/publication/blind.py) must verify every answer and label before the public view appears.

## What if the answers barely depend on the target?

Additional exploratory diagnostic specified during inference, after calibration, before the held-out summaries. Quantify how much reader behavior alone constrains the magnitude of the assigned-minus-shuffled accuracy contrast. This is a deterministic calculation on the choices, with no new hypothesis test. Use exactly the existing assignment permutations.

Encode A as $+1$, B as $-1$ and invalid as $0$ in the prediction $p$. Use the same signs for the true comparison $t$ with zero for a tie. The [scoring rule](../../../src/locomotion/language.py) is $(|p| + t p)/2$. The average of $|p|$ is invariant under every within-layer permutation of targets. For each basis, write $m$ for the average shuffled signed prediction for each target and pair. Thus the gain $g$ and a bound that does not use any truth labels satisfy

$$g = \tfrac12\operatorname{mean}[t(p-m)], \qquad |g| \leq \tfrac12\operatorname{mean}|p-m|.$$

The inequality follows from the triangle inequality and $|t|\leq 1$. For example, identical prediction rows within each layer force a zero contrast for every possible answer key. With binary predictions this bound equals the mean fraction of answer flips under the shuffles. The bound is specific to the observed reader outputs. It says nothing about accuracy attainable by another reader, or what caused any repeated answers. The [implementation](../../../src/publication/reader_display.py) also checks the signed expression against the registered gain.

## Dependence inside each reader request

The registered intervals resample complete observation pairs across all units. Disjoint reset identities do not guarantee independent reader errors. A later choice in the same generated response can depend on previous letters. As an exploratory sensitivity check, omit one entire common request position group at a time and report the minimum and maximum of the resulting gain estimates. Use the existing shuffles and retain all targets. These ranges quantify sensitivity to leaving out a batch and have no confidence level. With so few request groups, avoid treating this as a remedy for failed calibration or as an independent test.
