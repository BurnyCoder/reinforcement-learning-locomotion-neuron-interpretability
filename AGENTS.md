# Working with the locomotion study

The [study plan](reports/plan.md) describes the sequence of experiments. Read the [progress ledger](reports/progress.md) for what actually ran. The [independent review](reports/reviews/independent-review.md) links each current interpretation to measurements and limitations.

## Reproduce a release

- Start with a full Git checkout and `uv sync --frozen`. Follow the [CPU verification guide](docs/independent-checks.md) for inputs and commands. The controller checks are optional. Rebuilding the paper from stored measurements requires no new policy or language inference.
- Preserve the [original protocol](reports/preregistration.md), [amendment](reports/amendment-01.md), [transfer protocol](reports/transfer-protocol.md), locked inputs, raw runs and superseded results. Check source hashes before using a checkpoint. Store local paths in an untracked `.env`. Keep downloaded packages, credentials and model weights out of Git.
- For a new scientific question, record the hypothesis, outcome, controls, analysis and failure criteria before opening a fresh test. Report later sensitivity analyses separately. Keep observations and interventions from a reset together. A sample of resets does not estimate variability across training seeds.
- Correct the [publication code](src/publication/) before rebuilding generated text. Check the paper, README media, experiment notebooks and [explorer](docs/) against the measured outputs. Record negative results and link to the raw evidence. Run `uv run --frozen python -m pytest -q` and the relevant browser checks before publishing.
