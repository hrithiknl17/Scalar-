from __future__ import annotations

import argparse
import json
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from razorpay_itch_env.env import RazorpayItchEnv


def make_env(seed: int):
    def _init():
        env = RazorpayItchEnv()
        env.reset(seed=seed)
        return Monitor(env)

    return _init


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO policy.")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--stats-path", type=Path, default=Path("artifacts") / "vecnormalize.pkl")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    env = DummyVecEnv([make_env(args.seed)])
    if args.stats_path.exists():
        env = VecNormalize.load(str(args.stats_path), env)
        env.training = False
        env.norm_reward = False

    model = PPO.load(args.model_path)

    rewards = []
    deliveries = []
    overflows = []

    obs = env.reset()
    for episode in range(args.episodes):
        done = False
        episode_reward = 0.0
        last_info = {}

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, infos = env.step(action)
            episode_reward += float(reward[0])
            done = bool(dones[0])
            last_info = infos[0]

        rewards.append(episode_reward)
        deliveries.append(last_info.get("cargo_delivered", 0))
        overflows.append(last_info.get("overflow_events", 0))
        obs = env.reset()

    summary = {
        "episodes": args.episodes,
        "avg_reward": round(sum(rewards) / len(rewards), 3),
        "avg_deliveries": round(sum(deliveries) / len(deliveries), 3),
        "avg_overflows": round(sum(overflows) / len(overflows), 3),
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
