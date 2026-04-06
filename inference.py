from __future__ import annotations

import argparse
import json
import os
from typing import Any

from openai import OpenAI

from razorpay_itch_env.openenv_env import RazorpayItchOpenEnv
from razorpay_itch_env.openenv_models import FreightAction, FreightObservation


SYSTEM_PROMPT = """You are a fleet dispatch planner for a logistics RL environment.
Return exactly one JSON object with keys:
- truck_id: integer
- action_type: one of DISPATCH_TO_FACTORY, SMART_DISPATCH, RETURN_TO_HUB, NOOP
- target_factory_id: integer, use -1 when not needed

Choose actions that improve deliveries, maintain truck utilization, and reduce overflow.
Do not include markdown fences or extra text.
"""


def build_observation_prompt(observation: FreightObservation) -> str:
    payload = observation.model_dump()
    return json.dumps(payload, indent=2)


def parse_action(response_text: str) -> FreightAction:
    start = response_text.find("{")
    end = response_text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Model response did not contain JSON: {response_text}")
    action_data = json.loads(response_text[start : end + 1])
    return FreightAction(**action_data)


def query_model(client: OpenAI, model_name: str, observation: FreightObservation) -> FreightAction:
    completion = client.chat.completions.create(
        model=model_name,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Given this observation, choose the next action.\n"
                    f"{build_observation_prompt(observation)}"
                ),
            },
        ],
    )
    content = completion.choices[0].message.content or ""
    return parse_action(content)


def run_episode(max_steps: int, seed: int) -> dict[str, Any]:
    base_url = os.getenv("API_BASE_URL")
    model_name = os.getenv("MODEL_NAME")
    api_key = os.getenv("HF_TOKEN", "local")

    if not base_url or not model_name:
        raise RuntimeError("API_BASE_URL and MODEL_NAME must be set.")

    client = OpenAI(base_url=base_url, api_key=api_key)
    env = RazorpayItchOpenEnv()

    observation = env.reset(seed=seed)
    trajectory: list[dict[str, Any]] = []

    for _ in range(max_steps):
        action = query_model(client, model_name, observation)
        observation = env.step(action)
        trajectory.append(
            {
                "action": action.model_dump(),
                "reward": observation.reward,
                "done": observation.done,
                "task_scores": observation.task_scores,
                "message": observation.message,
            }
        )
        if observation.done:
            break

    summary = {
        "steps": len(trajectory),
        "final_task_scores": observation.task_scores,
        "final_state": env.state.model_dump(),
        "trajectory": trajectory,
    }
    env.close()
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LLM inference on the OpenEnv adapter.")
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_episode(max_steps=args.max_steps, seed=args.seed)
    print(json.dumps(result, indent=2))
