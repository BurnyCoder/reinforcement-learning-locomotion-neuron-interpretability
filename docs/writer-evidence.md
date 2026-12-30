# What did the explanation model see?

Start with the [Ant foot example](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=ant-sb3.421#rule-fields). Qwen’s proposed rule appears above the table. The sentences on the right are the prediction and exceptions from the same reply. They can contradict each other. [The actual request and answer](../results/ant-sb3/language/write/0421.json) are available alongside [the filmed intervention](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/goal-switch.html).

## Read a row

Each row describes a different observation shown to Qwen. Choose `goal_dx` to see the goal’s x position relative to Ant. A positive value means the target lies toward increasing x. Choose `vz` to see how quickly the torso moves vertically. A negative value means it is descending. The [observation code](../src/locomotion/ant.py) defines each quantity. Keep an eye on the response as you switch inputs. The same signs can accompany large responses or small ones. Other inputs can differ between rows.

The response column preserves the numbers printed to Qwen. For a varying native neuron, zero means its average on the discovery data and one means a standard deviation above it, using [equal weight for each trip](../src/locomotion/rules.py). Even a neuron that never outputs a negative value can have a negative standardized response. A rotated coordinate mixes these standardized responses and can have a different spread. The [transfer implementation](../src/transfer/ruleset.py) keeps constant placeholders separate from the mixing.

The purple column is the short decision tree’s prediction on the same scale. The tree takes the whole observation before prompt rounding, including fields you have not selected. A difference from the response shows an approximation error on this example. The model that wrote the text never saw this column. The table omits it for constant slots and rotated controls whose fitted trees were not retained here.

## Compare examples

- In the [small hill-climbing policy](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=car-ars.8#rule-fields), choose velocity. Look at the direction of motion when the response is high. The [independent motor tests](../reports/experiments/car-ars/experiment.md) ask what happens when that neuron is edited.
- In the [PointMass example](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=pointmass.3#rule-fields), Qwen discusses two positive velocities. Every response shown is zero. Those rows give no example of a higher response. See [the full prompt](../results/transfer/pointmass/language/write/0003.json) and the [check of complete trajectories](activity-sampling.md).
- The [Hopper example](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=hopper.428#rule-fields) also looks constant. Unlike the PointMass example, it changes on every full recording. Compare the [sampling schedule](activity-sampling.md#what-the-grid-missed) with the bars in the third row.
- To inspect another neuron or a rotated coordinate, change the policy, basis and layer. “Link to this explanation” preserves the policy and target. The original exchange includes every field at once.

## What the table cannot tell you

[Sampling by response](../src/locomotion/language.py) deliberately includes four observations near each extreme and four around the middle, breaks ties at random, then shuffles them. Neighbouring rows need not belong to the same trip. The status reports how many distinct values survive the prompt’s rounding. If printed values cross a rank boundary, the panel flags the tie. A tie across groups can occur even for a varying neuron.

This is a way to inspect the available evidence. It cannot estimate prediction accuracy on fresh inputs. The chart above it tests [whether the chosen fields help on new pairs](../reports/field-protocol.md). It uses directions estimated from discovery, independently of the direction claimed in text. Separate [Gemma tests](../reports/summary.md#h2--blind-description-test) evaluate the reader. A reader that fails calibration cannot settle whether the explanation is useful.

## Reproduce

From the repository root, follow the [setup instructions](../README.md) and run `uv run --frozen python run.py report`. The [exporter](../src/publication/field_examples.py) checks the source arrays, example selection, original request, frozen answer, vocabulary and target order before publishing each completed field comparison. It requires the saved discovery samples and rule records. No model is queried. Start `uv run --frozen python scripts/dashboard.py` and open its loopback URL.

For the browser check with Chrome installed, run

```powershell
uv --system-certs run --isolated --no-project --with playwright python scripts/check_examples.py http://127.0.0.1:18436
```

[Audit and sources](../reports/reviews/33-description-evidence.md) · [Unit tests](../tests/test_field_examples.py) · [Browser checks](../scripts/check_examples.py)
