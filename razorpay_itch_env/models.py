from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np


@dataclass
class Cargo:
    weight: float          # kg
    volume: float          # cubic meters
    priority: int          # 1-5, higher = more urgent
    time_waiting: int      # steps since creation
    destination_hub: int   # which shipping hub
    
    def __post_init__(self):
        if self.weight <= 0 or self.volume <= 0:
            raise ValueError("Cargo weight and volume must be positive")


@dataclass
class Factory:
    id: int
    location: Tuple[float, float]  # (x, y) grid coords
    loading_dock_capacity: int     # max pallets waiting
    current_cargo: List[Cargo] = field(default_factory=list)
    production_rate: float = 0.3   # probability of new cargo per step
    overflow_penalty_accumulated: float = 0.0
    
    @property
    def is_at_capacity(self) -> bool:
        return len(self.current_cargo) >= self.loading_dock_capacity
    
    @property
    def total_cargo_weight(self) -> float:
        return sum(c.weight for c in self.current_cargo)
    
    @property
    def total_cargo_volume(self) -> float:
        return sum(c.volume for c in self.current_cargo)
    
    def add_cargo(self, cargo: Cargo) -> bool:
        """Add cargo if capacity allows. Returns success."""
        if self.is_at_capacity:
            return False
        self.current_cargo.append(cargo)
        return True
    
    def remove_cargo(self, index: int = 0) -> Cargo:
        """Remove and return cargo at index (default FIFO)."""
        return self.current_cargo.pop(index)


@dataclass
class Truck:
    id: int
    location: Tuple[float, float]
    max_weight: float
    max_volume: float
    fuel_efficiency: float = 4.0   # km per liter
    operating_hours_remaining: int = 480  # steps until shift ends (8 hours)
    
    current_cargo: List[Cargo] = field(default_factory=list)
    current_route: List[int] = field(default_factory=list)
    status: str = "idle"  # idle, en_route, loading, returning, unloading
    target_factory_id: int = -1
    
    @property
    def remaining_weight(self) -> float:
        return self.max_weight - sum(c.weight for c in self.current_cargo)
    
    @property
    def remaining_volume(self) -> float:
        return self.max_volume - sum(c.volume for c in self.current_cargo)
    
    @property
    def utilization(self) -> float:
        """Returns max of weight or volume utilization (bottleneck)."""
        if not self.current_cargo:
            return 0.0
        weight_util = sum(c.weight for c in self.current_cargo) / self.max_weight
        vol_util = sum(c.volume for c in self.current_cargo) / self.max_volume
        return max(weight_util, vol_util)
    
    @property
    def current_load_weight(self) -> float:
        return sum(c.weight for c in self.current_cargo)
    
    @property
    def current_load_volume(self) -> float:
        return sum(c.volume for c in self.current_cargo)
    
    def can_fit(self, cargo: Cargo) -> bool:
        """Check if cargo can fit in remaining capacity."""
        return (cargo.weight <= self.remaining_weight and 
                cargo.volume <= self.remaining_volume)
    
    def load_cargo(self, cargo: Cargo) -> bool:
        """Load cargo if it fits. Returns success."""
        if not self.can_fit(cargo):
            return False
        self.current_cargo.append(cargo)
        return True
    
    def unload_all(self) -> List[Cargo]:
        """Unload all cargo and return list."""
        cargo = self.current_cargo.copy()
        self.current_cargo.clear()
        return cargo