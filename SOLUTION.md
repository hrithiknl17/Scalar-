# Solution Brief

## Problem statement

The environment models outbound pickup logistics for manufacturers:

"Why can't manufacturers rely on guaranteed, accountable pickup logistics for outbound deliveries?"

This is formulated as a dynamic vehicle routing problem with capacity constraints, backlog pressure, and limited driver operating hours.

## RL formulation

- Agent objective: maximize successful pickups and hub deliveries while minimizing overflow, wasted dispatches, and stranded trucks.
- Environment entities:
  - factories with stochastic cargo generation and finite loading-dock capacity
  - trucks with weight and volume limits
  - a central hub where trucks unload
  - a traffic grid embedded in observation state

## Observation space

The observation is a fixed-length vector containing:

- per-factory backlog, fullness, wait-time, and location features
- per-truck location, remaining capacity, utilization, status, and target features
- flattened traffic-map signals
- global congestion and utilization summary metrics

## Action space

The action space is discrete and semantically structured:

- `0`: no-op
- `1..N`: smart-dispatch a truck to the best available factory
- `N+1..2N`: return a truck to the hub
- remaining actions: explicit truck-to-factory assignments

## Reward shaping

This environment is designed for partial progress:

- positive reward for efficient pickups that improve truck utilization
- positive reward for successful returns to the hub with cargo
- negative reward each step a factory remains at capacity
- negative reward for invalid or impossible dispatches
- negative reward when trucks end an episode stranded with undelivered cargo

## Why this works for the hackathon

- It is a real operations problem, not a toy gridworld.
- It has clear partial-credit reward shaping.
- It is Gymnasium-compatible and directly trainable with PPO.
- It is extensible toward time windows, multi-stop routing, heuristics, and curriculum learning.

## Delivered in this repo

- working Gymnasium environment: `RazorpayItch-v0`
- PPO training script
- evaluation script
- random-policy demo script
- baseline checkpoint and normalization stats in `artifacts/`
