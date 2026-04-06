from __future__ import annotations

import argparse
import json

import gymnasium as gym

import razorpay_itch_env  # noqa: F401


def run_demo(episodes: int, max_steps: int, seed: int) -> None:
    env = gym.make("RazorpayItch-v0")

    for episode in range(episodes):
        obs, info = env.reset(seed=seed + episode)
        total_reward = 0.0
        steps = 0

        while steps < max_steps:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            if terminated or truncated:
                break

        summary = {
            "episode": episode,
            "steps": steps,
            "total_reward": round(total_reward, 3),
            "cargo_delivered": info["cargo_delivered"],
            "cargo_picked_up": info["cargo_picked_up"],
            "overflow_events": info["overflow_events"],
            "fuel_consumed": round(info["fuel_consumed"], 3),
        }
        print(json.dumps(summary))

    env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a random policy demo rollout.")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_demo(args.episodes, args.max_steps, args.seed)
