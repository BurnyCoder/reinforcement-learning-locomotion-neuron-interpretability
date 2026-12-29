# Running the GoalReachAnt reference check

Use the locked project environment. Install the original [SB3 release](https://pypi.org/project/stable-baselines3/2.0.0/) and [Gymnasium](https://pypi.org/project/gymnasium/0.29.0/) in a separate import directory. SB3's declared Gymnasium pin differs from the training archive. We use the archived combination explicitly, without changing the project's locked environment. The wrapper is checked by SHA-256 before import. The reference loads weights from the verified state dictionary, never the serialized training environment.

```powershell
uv sync --frozen
New-Item -ItemType Directory -Force artifacts/reference
curl.exe -fsSL -o artifacts/reference/reach_goal_ant.py https://raw.githubusercontent.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py
uv --system-certs pip install --target artifacts/reference_packages --no-deps stable-baselines3==2.0.0 gymnasium-robotics==1.2.4 gymnasium==0.29.0 pettingzoo==1.24.3 pandas==2.3.3 matplotlib==3.10.8 contourpy cycler fonttools kiwisolver pyparsing python-dateutil pytz tzdata six Jinja2==3.1.6
uv run --frozen python run.py reference
$env:PYTHONPATH="artifacts/reference_packages"
.venv\Scripts\python.exe run.py reference
Remove-Item Env:PYTHONPATH
```

The first invocation uses the project's Gymnasium 0.29.1. The second explicitly selects 0.29.0. Use a new PowerShell session for the example. This checks both versions on the current Python, PyTorch and MuJoCo build. It does not recreate the original Linux environment. See the [amendment](../reports/amendment-01.md) for what constitutes a failure.

The archived NumPy trajectories at `results/ant` supply the old observations and actions. Current study phases write only to `results/ant-sb3`. Both versions of the comparison write records to `results/reference`. The joint reset/target stream matches the original source. Separate streams expose the actor to the same body states with different goals. The two conditions share resets and must not be pooled as independent evidence.
