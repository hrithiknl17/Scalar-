# Razorpay Itch Hackathon Environment

`RazorpayItch-v0` is a Gymnasium environment for the outbound pickup logistics problem:

"Why can't manufacturers rely on guaranteed, accountable pickup logistics for outbound deliveries?"

The task is framed as a dynamic vehicle routing and capacity-constrained dispatch problem. An RL agent controls a fleet of trucks that must pick up factory cargo, return it to a hub, and prevent factory loading docks from overflowing.

## Environment summary

- `Observation`: fixed-length vector containing factory backlog, truck state, traffic map, and global utilization signals.
- `Action`: discrete control space with `NOOP`, smart dispatch, return-to-hub, and explicit truck-to-factory assignments.
- `Reward`: shaped for partial progress.
  - Positive reward for efficient pickups and deliveries.
  - Negative reward for over-capacity factories, failed dispatches, and stranded trucks at episode end.

## Repo layout

```text
razorpay_itch_env/
  __init__.py
  env.py
  models.py
  spaces.py
  generator.py
  renderer.py
train.py
evaluate.py
demo.py
tests/
```

## Install

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Note: `pygame` was intentionally left out of `requirements.txt` because it currently fails to build on Python 3.14 on Windows and is not required for the matplotlib-based renderer or PPO baseline.

## Run

Quick random rollout:

```powershell
venv\Scripts\python.exe demo.py
```

Train PPO:

```powershell
venv\Scripts\python.exe train.py --timesteps 200000
```

Evaluate a saved model:

```powershell
venv\Scripts\python.exe evaluate.py --model-path artifacts\ppo_razorpay_itch.zip
```

## Baseline outputs

Short random-policy sanity check:

```json
{"episode": 0, "steps": 25, "total_reward": 7.51, "cargo_delivered": 1, "cargo_picked_up": 23, "overflow_events": 55, "fuel_consumed": 237.89}
{"episode": 1, "steps": 25, "total_reward": 3.17, "cargo_delivered": 7, "cargo_picked_up": 20, "overflow_events": 95, "fuel_consumed": 187.473}
```

PPO baseline trained for `20000` timesteps with `2` environments:

```json
{"episodes": 10, "avg_reward": -695.246, "avg_deliveries": 71.6, "avg_overflows": 4292.3}
```

Artifacts produced by training:

- `artifacts/ppo_razorpay_itch.zip`
- `artifacts/vecnormalize.pkl`
- `artifacts/tensorboard/`

## Submission framing

This environment is strong for the hackathon because it is:

- grounded in a real logistics pain point
- RL-native instead of a static optimization script
- shaped for partial credit instead of all-or-nothing rewards
- extensible toward time windows, multi-stop routes, and curriculum training

## Next improvements

- add multi-stop routing instead of one-pickup dispatch
- model travel time directly instead of instant movement
- add hard delivery deadlines and SLA penalties
- add curriculum generation for easy-to-hard scenarios
- benchmark PPO against heuristic dispatch baselines
