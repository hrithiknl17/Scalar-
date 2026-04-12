import uvicorn
from openenv.core.env_server import create_app

from razorpay_itch_env.openenv_env import RazorpayItchOpenEnv
from razorpay_itch_env.openenv_models import FreightAction, FreightObservation


app = create_app(
    env=lambda: RazorpayItchOpenEnv(),
    action_cls=FreightAction,
    observation_cls=FreightObservation,
    env_name="razorpay-itch",
)


@app.get("/")
def root():
    return {"status": "ok", "env": "razorpay-itch", "version": "0.1.0"}


def main():
    uvicorn.run(app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
