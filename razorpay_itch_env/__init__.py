from gymnasium.envs.registration import register

from .env import RazorpayItchEnv
from .openenv_env import RazorpayItchOpenEnv
from .openenv_models import FreightAction, FreightObservation, FreightState

register(
    id="RazorpayItch-v0",
    entry_point="razorpay_itch_env.env:RazorpayItchEnv",
    max_episode_steps=480,
)

__all__ = [
    "RazorpayItchEnv",
    "RazorpayItchOpenEnv",
    "FreightAction",
    "FreightObservation",
    "FreightState",
]
