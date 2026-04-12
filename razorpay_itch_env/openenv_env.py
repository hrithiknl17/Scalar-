from __future__ import annotations

import uuid
from typing import List, Optional

from openenv.core.env_server import Environment
from openenv.core.env_server.types import EnvironmentMetadata

from .env import RazorpayItchEnv
from .models import Cargo, Factory, Truck
from .openenv_models import (
    CargoModel,
    FactoryStatus,
    FreightAction,
    FreightObservation,
    FreightState,
    TruckStatus,
)


class RazorpayItchOpenEnv(
    Environment[FreightAction, FreightObservation, FreightState]
):
    SUPPORTS_CONCURRENT_SESSIONS = True

    SCENARIO_CONFIGS = {
        "easy":   dict(n_factories=5,  n_trucks=5, max_steps=120),
        "medium": dict(n_factories=10, n_trucks=5, max_steps=240),
        "hard":   dict(n_factories=15, n_trucks=3, max_steps=480),
    }

    def __init__(
        self,
        n_factories: int = 10,
        n_trucks: int = 5,
        grid_size: float = 100.0,
        max_steps: int = 240,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self._gym_env = RazorpayItchEnv(
            n_factories=n_factories,
            n_trucks=n_trucks,
            grid_size=grid_size,
            max_steps=max_steps,
            seed=seed,
        )
        self._gym_env.reset(seed=seed)  # ensure factories/trucks are populated
        self.max_steps = max_steps
        self._n_factories = n_factories
        self._state = FreightState(
            episode_id="init",
            step_count=0,
        )

    @property
    def state(self) -> FreightState:
        return self._state

    def get_metadata(self) -> EnvironmentMetadata:
        return EnvironmentMetadata(
            name="RazorpayItchOpenEnv",
            description="OpenEnv server for outbound pickup logistics dispatch.",
            version="1.0.0",
        )

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        scenario: Optional[str] = None,
        **kwargs,
    ) -> FreightObservation:
        self._reset_rubric()
        if scenario and scenario in self.SCENARIO_CONFIGS:
            cfg = self.SCENARIO_CONFIGS[scenario]
            self._gym_env.n_factories = cfg["n_factories"]
            self._gym_env.n_trucks = cfg["n_trucks"]
            self.max_steps = cfg["max_steps"]
            self._gym_env.max_steps = cfg["max_steps"]
            self._n_factories = cfg["n_factories"]
        self._gym_env.reset(seed=seed)
        self._state = FreightState(
            episode_id=episode_id or str(uuid.uuid4()),
            step_count=0,
            total_fuel_consumed=0.0,
            total_cargo_delivered=0,
            total_cargo_picked_up=0,
            overflow_events=0,
            failed_dispatches=0,
            stranded_trucks=0,
        )
        observation = self._build_observation(
            reward=None,
            done=False,
            message="Environment initialized. Awaiting dispatch orders.",
        )
        return self._apply_transform(observation)

    def step(
        self,
        action: FreightAction,
        timeout_s: Optional[float] = None,
        **kwargs,
    ) -> FreightObservation:
        del timeout_s
        self._state.step_count += 1

        reward = 0.0
        message = "No action executed."

        if action.action_type == "DISPATCH_TO_FACTORY":
            reward = self._gym_env._dispatch_truck(
                action.truck_id, action.target_factory_id
            )
            if reward < 0:
                self._gym_env.failed_dispatches += 1
            message = (
                f"Truck {action.truck_id} dispatched to factory "
                f"{action.target_factory_id}."
            )
        elif action.action_type == "SMART_DISPATCH":
            reward = self._gym_env._smart_dispatch(action.truck_id)
            if reward < 0:
                self._gym_env.failed_dispatches += 1
            message = f"Truck {action.truck_id} smart-dispatch attempted."
        elif action.action_type == "RETURN_TO_HUB":
            reward = self._gym_env._return_to_hub(action.truck_id)
            message = f"Truck {action.truck_id} return-to-hub attempted."
        elif action.action_type == "NOOP":
            message = "No-op action executed."

        self._gym_env._update_simulation()
        self._gym_env._spawn_new_cargo()
        reward += self._gym_env._calculate_step_rewards()

        done = self._state.step_count >= self.max_steps
        if done:
            for truck in self._gym_env.trucks:
                if truck.current_cargo:
                    reward -= 1.0
                    self._gym_env.stranded_trucks += 1

        self._sync_state()
        observation = self._build_observation(
            reward=reward,
            done=done,
            message=f"{message} Reward: {reward:.3f}",
        )
        observation.reward = self._apply_rubric(action, observation) or reward
        return self._apply_transform(observation)

    def close(self) -> None:
        self._gym_env.close()

    def _sync_state(self) -> None:
        self._state.total_fuel_consumed = self._gym_env.total_fuel_consumed
        self._state.total_cargo_delivered = self._gym_env.total_cargo_delivered
        self._state.total_cargo_picked_up = self._gym_env.total_cargo_picked_up
        self._state.overflow_events = self._gym_env.overflow_events
        self._state.failed_dispatches = self._gym_env.failed_dispatches
        self._state.stranded_trucks = self._gym_env.stranded_trucks

    def _build_observation(
        self,
        reward: float | None,
        done: bool,
        message: str,
    ) -> FreightObservation:
        return FreightObservation(
            done=done,
            reward=reward,
            factories=self._get_factory_statuses(),
            trucks=self._get_truck_statuses(),
            message=message,
            task_scores=self._compute_task_scores(),
            metadata={
                "episode_id": self._state.episode_id,
                "step_count": self._state.step_count,
                "fuel_consumed": self._gym_env.total_fuel_consumed,
                "cargo_delivered": self._gym_env.total_cargo_delivered,
                "overflow_events": self._gym_env.overflow_events,
            },
        )

    def _compute_task_scores(self) -> dict[str, float]:
        easy_task = 1.0 if self._gym_env.total_cargo_delivered > 0 else 0.0

        if self._gym_env.trucks:
            medium_task = sum(truck.utilization for truck in self._gym_env.trucks) / len(
                self._gym_env.trucks
            )
        else:
            medium_task = 0.0

        # Normalize overflow against opportunity: steps_elapsed × n_factories
        steps_elapsed = max(1, self._state.step_count)
        max_possible_overflows = steps_elapsed * self._n_factories
        overflow_rate = self._gym_env.overflow_events / max_possible_overflows
        hard_task = max(0.0, 1.0 - overflow_rate)

        return {
            "easy_deliver_one_load": round(min(max(easy_task, 0.0), 1.0), 4),
            "medium_fleet_efficiency": round(min(max(medium_task, 0.0), 1.0), 4),
            "hard_zero_overflow": round(min(max(hard_task, 0.0), 1.0), 4),
        }

    def _get_factory_statuses(self) -> List[FactoryStatus]:
        return [self._serialize_factory(factory) for factory in self._gym_env.factories]

    def _get_truck_statuses(self) -> List[TruckStatus]:
        return [self._serialize_truck(truck) for truck in self._gym_env.trucks]

    def _serialize_cargo(self, cargo: Cargo) -> CargoModel:
        return CargoModel(
            weight=cargo.weight,
            volume=cargo.volume,
            priority=cargo.priority,
            time_waiting=cargo.time_waiting,
            destination_hub=cargo.destination_hub,
        )

    def _serialize_factory(self, factory: Factory) -> FactoryStatus:
        return FactoryStatus(
            id=factory.id,
            location=factory.location,
            loading_dock_capacity=factory.loading_dock_capacity,
            current_cargo=[self._serialize_cargo(cargo) for cargo in factory.current_cargo],
            production_rate=factory.production_rate,
            overflow_penalty_accumulated=factory.overflow_penalty_accumulated,
        )

    def _serialize_truck(self, truck: Truck) -> TruckStatus:
        return TruckStatus(
            id=truck.id,
            location=truck.location,
            max_weight=truck.max_weight,
            max_volume=truck.max_volume,
            current_cargo=[self._serialize_cargo(cargo) for cargo in truck.current_cargo],
            status=truck.status,
            remaining_weight=truck.remaining_weight,
            remaining_volume=truck.remaining_volume,
            utilization=truck.utilization,
            operating_hours_remaining=truck.operating_hours_remaining,
            target_factory_id=truck.target_factory_id,
        )
