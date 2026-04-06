from gymnasium.envs.registration import register

register(
    id="RazorpayItch-v0",
    entry_point="razorpay_itch_env.env:RazorpayItchEnv",
    max_episode_steps=480,
)