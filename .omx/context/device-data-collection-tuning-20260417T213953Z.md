# Deep Interview Context Snapshot

- Task statement: Read the latest progress under `docs/`, then help run a full real-device "data collection + tuning" pass. User says the phone is connected and the game is already in the foreground.
- Desired outcome: Select the correct end-to-end runtime path and produce an execution-ready spec for this machine and this repository state.
- Stated solution: Use the `deep-interview` workflow first.
- Probable intent hypothesis: The user wants a verified, real-device closed loop rather than a paper walkthrough, and wants the next execution handoff to be aligned with the repo's latest changes.

## Known Facts / Evidence

- Brownfield repo with multiple real-device paths:
  - `scripts/collect.py`: QGTF log-driven data collection only.
  - `scripts/auto_tune.py`: timed online tuning only.
  - `scripts/monitor_and_tune.py`: QGTF log-driven auto-tune loop.
  - `scripts/auto_tune_bin.py`: segmented bin collection -> parse CSV -> reward/obs extraction -> LinUCB update -> next action.
- Recent doc progress:
  - `docs/progress_20260417_online_rl_validation.md`: real-device LinUCB episode previously validated; `.bin -> .csv` parsing still depends on external `rl_parse.py`.
  - `docs/progress_20260418_data_quality_review.md`: post-processing/reward/state-space updates were added; observation space is now effectively 19-D (`gpu_jank_rate` added), and reward includes jank/power fixes.
- Local environment facts gathered now:
  - `D:\Tools\ADB\platform-tools\adb.exe` exists.
  - `C:\Python312\python.exe` exists.
  - `adb devices` shows device `b0a4968f`.
  - `adb` is on PATH in the current shell.
  - QGTF log root from `configs/collection.yaml` exists, but the newest log folder is from `2026-03-10`, not from the current session.
  - Direct device reads now show low activity (`clock_mhz=160`, `gpubusy=0/0`) and `SurfaceFlinger --latency SurfaceView` returned only the refresh-period line, which does not yet confirm active game-frame sampling.
- Config / code constraints:
  - `configs/collection.yaml` points `rl_parse_script` to a UNC path outside this repo.
  - `scripts/monitor_and_tune.py` does not expose `--adb-binary`, unlike `scripts/auto_tune.py`.

## Constraints

- Deep-interview mode must clarify before implementation/execution handoff.
- The user is on Windows and expects machine-verified steps.
- No destructive changes are needed for preflight.
- If the chosen path depends on current QGTF logging, fresh log activity must exist.

## Unknowns / Open Questions

- Does the user want:
  - QGTF log-driven "collect + tune" closed loop,
  - segmented bin-based tuning with fresh CSVs each iteration,
  - or a timed online tuning episode while the game is already running?
- Should the run prioritize producing offline training data, immediate online tuning, or both?
- Is the current foreground game expected to be launched through QGTF so that `Record begin/stop` markers exist now?
- What duration / number of rounds / safety posture is acceptable for this run?

## Decision-Boundary Unknowns

- May the agent choose between the repo's multiple runtime paths on its own, or does the user want a specific path preserved?
- If QGTF logging is not active, may the handoff switch to a non-QGTF path automatically?
- Should guardrails be mandatory for this run?

## Likely Touchpoints

- `docs/progress_20260418_data_quality_review.md`
- `docs/progress_20260417_online_rl_validation.md`
- `docs/quickstart_20260417_online_rl.md`
- `configs/collection.yaml`
- `scripts/collect.py`
- `scripts/auto_tune.py`
- `scripts/monitor_and_tune.py`
- `scripts/auto_tune_bin.py`
- `src/dvfs_rl/data/collector.py`
- `src/dvfs_rl/utils/adb.py`
