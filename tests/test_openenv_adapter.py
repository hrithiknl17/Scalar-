from __future__ import annotations

import unittest

from razorpay_itch_env.openenv_env import RazorpayItchOpenEnv
from razorpay_itch_env.openenv_models import FreightAction


class TestRazorpayItchOpenEnv(unittest.TestCase):
    def test_openenv_reset_and_step(self) -> None:
        env = RazorpayItchOpenEnv()
        observation = env.reset(seed=7, episode_id="test-episode")

        self.assertFalse(observation.done)
        self.assertEqual(observation.metadata["step_count"], 0)
        self.assertGreater(len(observation.factories), 0)
        self.assertGreater(len(observation.trucks), 0)

        next_observation = env.step(
            FreightAction(truck_id=0, action_type="SMART_DISPATCH")
        )

        self.assertIsInstance(next_observation.reward, float)
        self.assertEqual(env.state.step_count, 1)
        self.assertGreaterEqual(next_observation.metadata["step_count"], 1)
        env.close()
