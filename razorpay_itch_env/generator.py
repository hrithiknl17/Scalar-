from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .models import Cargo, Factory, Truck


@dataclass
class Scenario:
    factories: List[Factory]
    trucks: List[Truck]
    traffic_grid: np.ndarray


class ScenarioGenerator:
    """Reusable scenario generator for curriculum or evaluation sweeps."""

    def __init__(
        self,
        grid_size: float = 100.0,
        n_factories: int = 10,
        n_trucks: int = 5,
        max_steps: int = 480,
    ) -> None:
        self.grid_size = grid_size
        self.n_factories = n_factories
        self.n_trucks = n_trucks
        self.max_steps = max_steps
        self.hub_location = (grid_size / 2, grid_size / 2)

    def generate(self, seed: int | None = None) -> Scenario:
        rng = np.random.RandomState(seed)
        factories: List[Factory] = []
        trucks: List[Truck] = []

        for factory_id in range(self.n_factories):
            location = (
                rng.uniform(0, self.grid_size),
                rng.uniform(0, self.grid_size),
            )
            factory = Factory(
                id=factory_id,
                location=location,
                loading_dock_capacity=rng.randint(3, 8),
                production_rate=rng.uniform(0.1, 0.4),
                current_cargo=[],
            )
            for _ in range(rng.randint(1, 4)):
                factory.add_cargo(self._generate_cargo(rng))
            factories.append(factory)

        for truck_id in range(self.n_trucks):
            trucks.append(
                Truck(
                    id=truck_id,
                    location=self.hub_location,
                    max_weight=rng.uniform(8000, 15000),
                    max_volume=rng.uniform(40, 80),
                    fuel_efficiency=rng.uniform(3, 6),
                    operating_hours_remaining=self.max_steps,
                )
            )

        traffic_grid = rng.uniform(0.5, 2.0, (10, 10))
        return Scenario(factories=factories, trucks=trucks, traffic_grid=traffic_grid)

    def _generate_cargo(self, rng: np.random.RandomState) -> Cargo:
        return Cargo(
            weight=rng.uniform(500, 2500),
            volume=rng.uniform(2, 12),
            priority=rng.randint(1, 6),
            time_waiting=0,
            destination_hub=0,
        )
