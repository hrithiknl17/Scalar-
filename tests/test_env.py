from __future__ import annotations

import unittest


try:
    import gymnasium as gym
    import razorpay_itch_env  # noqa: F401
except ModuleNotFoundError:
    gym = None


@unittest.skipIf(gym is None, "gymnasium is not installed")
class TestRazorpayItchEnv(unittest.TestCase):
    def test_env_reset_and_step(self) -> None:
        env = gym.make("RazorpayItch-v0")
        obs, info = env.reset(seed=7)

        self.assertEqual(obs.shape, env.observation_space.shape)
        self.assertIn("cargo_delivered", info)

        obs, reward, terminated, truncated, info = env.step(0)
        self.assertEqual(obs.shape, env.observation_space.shape)
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertIn("fuel_consumed", info)

        env.close()


if __name__ == "__main__":
    unittest.main()
