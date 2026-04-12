from __future__ import annotations

import argparse
import json
import os
from typing import Any, List, Optional

from openai import OpenAI

from razorpay_itch_env.openenv_env import RazorpayItchOpenEnv
from razorpay_itch_env.openenv_models import FreightAction, FreightObservation


API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/together/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "meta-llama/Llama-3.3-70B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

BENCHMARK = "razorpay-itch"

SYSTEM_PROMPT = """You are a fleet dispatch planner for a logistics RL environment.
Return exactly one JSON object with keys:
- truck_id: integer
- action_type: one of DISPATCH_TO_FACTORY, SMART_DISPATCH, RETURN_TO_HUB, NOOP
- target_factory_id: integer, use -1 when not needed

Choose actions that improve deliveries, maintain truck utilization, and reduce overflow.
Do not include markdown fences or extra text.
"""


# ── Structured stdout logging (mandatory format) ────────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ── LLM interaction ─────────────────────────────────────────────────────────────

def build_observation_prompt(observation: FreightObservation) -> str:
    payload = observation.model_dump()
    return json.dumps(payload, indent=2)


def parse_action(response_text: str) -> FreightAction:
    start = response_text.find("{")
    end = response_text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Model response did not contain JSON: {response_text}")
    action_data = json.loads(response_text[start: end + 1])
    return FreightAction(**action_data)


def query_model(client: OpenAI, observation: FreightObservation) -> FreightAction:
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_observation_prompt(observation)},
        ],
    )
    content = completion.choices[0].message.content or ""
    return parse_action(content)


# ── Episode runner ──────────────────────────────────────────────────────────────

def run_episode(scenario: str, max_steps: int, seed: int) -> dict[str, Any]:
    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
    env = RazorpayItchOpenEnv()

    log_start(task=f"{scenario}-dispatch", env=BENCHMARK, model=MODEL_NAME)

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    observation: Optional[FreightObservation] = None

    try:
        observation = env.reset(seed=seed, scenario=scenario)

        for step_num in range(1, max_steps + 1):
            error: Optional[str] = None

            try:
                action = query_model(client, observation)
            except Exception as exc:
                error = str(exc)
                log_step(step=step_num, action="parse_error", reward=0.0, done=True, error=error)
                rewards.append(0.0)
                steps_taken = step_num
                break

            try:
                observation = env.step(action)
            except Exception as exc:
                error = str(exc)
                log_step(step=step_num, action=str(action), reward=0.0, done=True, error=error)
                rewards.append(0.0)
                steps_taken = step_num
                break

            reward = observation.reward if observation.reward is not None else 0.0
            done = observation.done
            rewards.append(reward)
            steps_taken = step_num

            action_str = f"{action.action_type}:truck{action.truck_id}"
            log_step(step=step_num, action=action_str, reward=reward, done=done, error=error)

            if done:
                break

        if observation is not None and observation.task_scores:
            score = sum(observation.task_scores.values()) / len(observation.task_scores)
            score = min(max(score, 0.0), 1.0)

        success = score >= 0.1

    finally:
        try:
            env.close()
        except Exception:
            pass
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return {
        "steps": steps_taken,
        "score": score,
        "final_task_scores": observation.task_scores if observation else {},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LLM inference on the Razorpay Itch OpenEnv.")
    parser.add_argument("--scenario", default="medium", choices=["easy", "medium", "hard"])
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_episode(scenario=args.scenario, max_steps=args.max_steps, seed=args.seed)
