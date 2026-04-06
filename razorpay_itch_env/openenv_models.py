from __future__ import annotations

from typing import List, Literal, Tuple

from pydantic import BaseModel, Field

from openenv.core.env_server import Action, Observation, State


class CargoModel(BaseModel):
    weight: float
    volume: float
    priority: int
    time_waiting: int
    destination_hub: int


class FactoryStatus(BaseModel):
    id: int
    location: Tuple[float, float]
    loading_dock_capacity: int
    current_cargo: List[CargoModel]
    production_rate: float
    overflow_penalty_accumulated: float = 0.0


class TruckStatus(BaseModel):
    id: int
    location: Tuple[float, float]
    max_weight: float
    max_volume: float
    current_cargo: List[CargoModel]
    status: str
    remaining_weight: float
    remaining_volume: float
    utilization: float
    operating_hours_remaining: int
    target_factory_id: int = -1


class FreightAction(Action):
    truck_id: int = Field(default=0, ge=0)
    action_type: Literal["DISPATCH_TO_FACTORY", "SMART_DISPATCH", "RETURN_TO_HUB", "NOOP"]
    target_factory_id: int = -1


class FreightObservation(Observation):
    factories: List[FactoryStatus]
    trucks: List[TruckStatus]
    message: str
    task_scores: dict[str, float] = Field(default_factory=dict)


class FreightState(State):
    total_fuel_consumed: float = 0.0
    total_cargo_delivered: int = 0
    total_cargo_picked_up: int = 0
    overflow_events: int = 0
    failed_dispatches: int = 0
    stranded_trucks: int = 0
