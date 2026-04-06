from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from .env import RazorpayItchEnv


class FleetRenderer:
    """Minimal matplotlib renderer for quick debugging and demos."""

    def __init__(self, env: "RazorpayItchEnv") -> None:
        self.env = env
        self.fig = None
        self.ax = None

    def render(self, mode: str = "human"):
        if self.fig is None or self.ax is None:
            self.fig, self.ax = plt.subplots(figsize=(7, 7))

        self.ax.clear()
        self.ax.set_title(f"Razorpay Itch | step={self.env.current_step}")
        self.ax.set_xlim(0, self.env.grid_size)
        self.ax.set_ylim(0, self.env.grid_size)
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")

        hub_x, hub_y = self.env.hub_location
        self.ax.scatter([hub_x], [hub_y], c="black", s=150, marker="s", label="Hub")

        factory_x = [factory.location[0] for factory in self.env.factories]
        factory_y = [factory.location[1] for factory in self.env.factories]
        factory_load = [len(factory.current_cargo) for factory in self.env.factories]
        self.ax.scatter(
            factory_x,
            factory_y,
            c=factory_load,
            cmap="YlOrRd",
            s=120,
            marker="o",
            label="Factories",
        )

        truck_x = [truck.location[0] for truck in self.env.trucks]
        truck_y = [truck.location[1] for truck in self.env.trucks]
        self.ax.scatter(truck_x, truck_y, c="tab:blue", s=80, marker="^", label="Trucks")

        for truck in self.env.trucks:
            self.ax.text(truck.location[0] + 1, truck.location[1] + 1, f"T{truck.id}", fontsize=8)

        self.ax.legend(loc="upper right")
        self.fig.tight_layout()

        if mode == "human":
            plt.pause(0.001)
            return None

        self.fig.canvas.draw()
        width, height = self.fig.canvas.get_width_height()
        return np.frombuffer(self.fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(height, width, 4)

    def close(self) -> None:
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None
