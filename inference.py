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


API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/together/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "meta-llama/Llama-3.3-70B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")


def run_episode(max_steps: int, seed: int) -> dict[str, Any]:
    api_key = HF_TOKEN or "local"
    client = OpenAI(base_url=API_BASE_URL, api_key=api_key)
    env = RazorpayItchOpenEnv()

    observation = env.reset(seed=seed)
    trajectory: list[dict[str, Any]] = []

    print(json.dumps({"event": "[START]", "seed": seed, "max_steps": max_steps}))

    for step_num in range(max_steps):
        action = query_model(client, MODEL_NAME, observation)
        observation = env.step(action)
        step_log: dict[str, Any] = {
            "event": "[STEP]",
            "step": step_num + 1,
            "action": action.model_dump(),
            "reward": observation.reward,
            "done": observation.done,
            "task_scores": observation.task_scores,
        }
        print(json.dumps(step_log))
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
    print(json.dumps({"event": "[END]", "steps": len(trajectory), "final_task_scores": observation.task_scores}))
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
