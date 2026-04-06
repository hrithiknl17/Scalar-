from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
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
    parser = argparse.ArgumentParser(description="Train PPO on RazorpayItch-v0.")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    eval_log_dir = args.output_dir / "eval_logs"
    tensorboard_dir = args.output_dir / "tensorboard"
    eval_log_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)

    train_env = DummyVecEnv([make_env(args.seed + i) for i in range(args.n_envs)])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True)

    eval_env = DummyVecEnv([make_env(args.seed + 10_000)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=True, training=False)

    callback = EvalCallback(
        eval_env,
        best_model_save_path=str(args.output_dir),
        log_path=str(eval_log_dir),
        eval_freq=5_000,
        deterministic=True,
        render=False,
    )

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log=str(tensorboard_dir),
        seed=args.seed,
    )

    model.learn(total_timesteps=args.timesteps, callback=callback)
    model.save(args.output_dir / "ppo_razorpay_itch")
    train_env.save(str(args.output_dir / "vecnormalize.pkl"))


if __name__ == "__main__":
    main()
