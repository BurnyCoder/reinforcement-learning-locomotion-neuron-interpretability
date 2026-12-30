# Ant · Moving the target from an identical pose

[Prospective test](../../foot-goal-protocol.md) · [Earlier examples](../../../docs/replay.md) · [Review](../../reviews/32-foot-goal.md) · [Interpretation](learnings.md)

Start with the [existing environment and checkpoint](../../../README.md) and the [frozen candidate](../../../results/ant-posture/freeze.json). These commands use the original CPU actor in the project environment. Collecting needs the checkpoint. Verification only needs the release files, including all recorded poses, and the simulator.

```powershell
uv run --frozen python scripts/measure.py foot-goal collect --jobs 3
uv run --frozen python -I scripts/foot_goal.py verify
uv run --frozen python run.py report
```

[The recorder](../../../src/foot_goal/trials.py) saves one file per body. The first axes of each outcome are warm-up direction, current target and condition in the order stored in the file. Direction order is east then south. Positions after an early hit repeat for the height average. The steps field counts decisions actually taken. Commands after the last real decision contain zero padding. [Verification](../../../src/foot_goal/audit.py) checks matching, sham equivalence, dose delivery, endpoint timing and tip geometry before [scoring](../../../src/foot_goal/analysis.py).
