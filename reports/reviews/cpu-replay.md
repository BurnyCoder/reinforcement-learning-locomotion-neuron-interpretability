# Frozen controller replay

**All selected cases matched exactly.** The [per-file measurements](../../results/cpu-release/replay.json) show no discrepancy in any checked action, raw output, hidden response or short trajectory. Every selected pair was available. The [Hub export](https://huggingface.co/BurnyCoder/GoalReachAnt/tree/70fa37e7162f2dd750f16b9b4c56c3673b9b6106) also matched the original actor tensors and commands. This gives no reason to retrain these policies on the basis of the checked cases. It leaves long trajectories and other training seeds untested.

The [design](cpu-replay-design.md) specifies the cases and the numerical decision rule. The [replay script](../../scripts/cpu_release_replay.py) compares the original library policy and study actor on the same recorded observations. It records errors before and after the output transformation. Clipping or squashing can hide a discrepancy in the raw action.

To count the completed comparisons directly from the saved evidence, run the following Python from the repository root.

```python
import json
from pathlib import Path

run = json.loads(Path("results/cpu-release/replay.json").read_bytes())
rows = [r for c in run["controllers"].values() for r in c["records"].values()]
fixed = [r for r in rows if "matched" not in r]
pairs = [r for r in rows if r.get("matched")]
print("Ordinary trips and decisions", len(fixed), sum(r["decisions"] for r in fixed))
print("Pairs, branches and decisions", len(pairs), sum(r["branches"] for r in pairs),
      sum(r["decisions"] for r in pairs))
print("Largest absolute error", max(c["max_abs"] for c in run["controllers"].values()))
```

## What this checks

An action can agree at one state while later positions diverge. The separate intervention check reconstructs the recipient state from reset, applies a temporary [PyTorch hook](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook) to the original library policy for one decision and removes it. Each later action uses the resulting observation. The comparison includes identity replacements and retains swaps even if the donor coordinate is unchanged. Branch counts include controls and overlapping prefixes, so they cannot be treated as independent samples.

For Ant the [Farama wrapper](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py) receives the saved goal. The replay uses horizontal root position to stop on arrival. Transfer tasks use their [recorded state definitions](../../src/transfer/tasks.py). Their simulator adapters and the [normalization statistics reader](../../src/transfer/sources.py) are shared with collection. Agreement cannot rule out a common error in those components. The [transfer release mapping](../../docs/transfer.md) describes the limits of recreating the historical software.

## Failed attempt and correction

The [first attempt](../../results/cpu-release/replay-first-attempt.txt) selected the wrapper's non-continuing mode to stop on the original goal. That [upstream code path](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py#L156-L165) passes an extra argument to the distance check and raised a TypeError. The [training code](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/train_ant.py#L61-L72) uses the wrapper's default continuing mode. The [study implementation](../../src/locomotion/ant.py) checks arrival itself. We therefore used continuing mode and tested the original goal from outside the wrapper. This preserves the recorded stopping rule even when the wrapper changes its goal. The selection and numerical tolerance stayed fixed.

## Repeat the comparison

Use the [Ant reference setup](../../docs/reference.md) through package installation only, followed by the [transfer setup](../../docs/transfer.md). These commands assume that the repository contains the recorded pilot data and intervention pairs. Retrieve the full test trips separately when absent. The [archive loader](../../scripts/traces.py) checks their receipts. Use the specified Hub revision because the executable and tensor checks refer to that revision.

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:HIP_VISIBLE_DEVICES = "-1"
$env:MUJOCO_GL = "disable"
hf download BurnyCoder/GoalReachAnt GoalReachAnt_model.zip model.safetensors goalreachant.py --revision 70fa37e7162f2dd750f16b9b4c56c3673b9b6106 --local-dir artifacts/hub-download
foreach ($key in "pointmass","swimmer","hopper","walker") {
    uv run --frozen python scripts/traces.py fetch $key test
}
uv run --frozen python -m pytest -q tests/test_cpu_release_replay.py
uv run --frozen python scripts/cpu_release_replay.py
```
