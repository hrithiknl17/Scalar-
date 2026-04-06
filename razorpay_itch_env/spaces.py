import gymnasium as gym
import numpy as np
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from .models import Factory, Truck


class FleetObservation:
    """
    Observation space for the fleet dispatch environment.
    Fixed-size vector representation for neural network consumption.
    """
    
    MAX_FACTORIES = 20
    MAX_TRUCKS = 10
    TRAFFIC_GRID_SIZE = 10  # 10x10 grid
    
    def __init__(self, 
                 factories: List["Factory"], 
                 trucks: List["Truck"],
                 traffic_grid: np.ndarray,
                 current_step: int,
                 max_steps: int):
        
        self.factories = factories
        self.trucks = trucks
        self.traffic_grid = traffic_grid
        self.current_step = current_step
        self.max_steps = max_steps
        
    def to_vector(self) -> np.ndarray:
        """Convert to fixed-length numpy array."""
        
        # Factory features: [weight, volume, is_full, oldest_wait_time, x, y, n_cargo]
        factory_features = np.zeros((self.MAX_FACTORIES, 7))
        for i, f in enumerate(self.factories[:self.MAX_FACTORIES]):
            oldest_wait = max((c.time_waiting for c in f.current_cargo), default=0)
            factory_features[i] = [
                f.total_cargo_weight / 15000.0,      # normalized to max truck capacity
                f.total_cargo_volume / 80.0,          # normalized
                1.0 if f.is_at_capacity else 0.0,
                min(oldest_wait, 100) / 100.0,        # cap at 100 steps
                f.location[0] / 100.0,                # normalized coords
                f.location[1] / 100.0,
                len(f.current_cargo) / f.loading_dock_capacity if f.loading_dock_capacity > 0 else 0,
            ]
        
        # Truck features: [x, y, rem_weight, rem_volume, utilization, hours_left, status, has_cargo, target]
        truck_features = np.zeros((self.MAX_TRUCKS, 9))
        status_map = {"idle": 0, "en_route": 0.25, "loading": 0.5, "returning": 0.75, "unloading": 1.0}
        
        for i, t in enumerate(self.trucks[:self.MAX_TRUCKS]):
            truck_features[i] = [
                t.location[0] / 100.0,
                t.location[1] / 100.0,
                t.remaining_weight / t.max_weight if t.max_weight > 0 else 0,
                t.remaining_volume / t.max_volume if t.max_volume > 0 else 0,
                t.utilization,
                t.operating_hours_remaining / 480.0,  # normalized to 8-hour shift
                status_map.get(t.status, 0),
                1.0 if t.current_cargo else 0.0,
                (t.target_factory_id + 1) / self.MAX_FACTORIES if t.target_factory_id >= 0 else 0,
            ]
        
        # Global features
        global_features = np.array([
            self.current_step / self.max_steps,
            np.mean([f.is_at_capacity for f in self.factories]) if self.factories else 0,
            np.mean([t.utilization for t in self.trucks]) if self.trucks else 0,
            sum(len(f.current_cargo) for f in self.factories) / max(len(self.factories) * 5, 1),
        ])
        
        # Flatten everything
        flat_factories = factory_features.flatten()
        flat_trucks = truck_features.flatten()
        traffic_flat = self.traffic_grid.flatten()[:100]
        
        return np.concatenate([flat_factories, flat_trucks, traffic_flat, global_features]).astype(np.float32)
    
    @classmethod
    def get_observation_dim(cls) -> int:
        """Return the dimension of the observation vector."""
        factory_dim = cls.MAX_FACTORIES * 7
        truck_dim = cls.MAX_TRUCKS * 9
        traffic_dim = 100
        global_dim = 4
        return factory_dim + truck_dim + traffic_dim + global_dim
    
    @classmethod
    def get_space(cls) -> gym.spaces.Box:
        """Define the observation space bounds."""
        dim = cls.get_observation_dim()
        return gym.spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(dim,),
            dtype=np.float32
        )


class FleetAction:
    """
    Discrete action space.
    0: NO-OP
    1-N: Smart dispatch truck i to best factory
    N+1-2N: Return truck i to hub
    2N+1-2N+(N*F): Specific truck-factory assignment
    """
    
    def __init__(self, n_trucks: int = 5, n_factories: int = 10):
        self.n_trucks = min(n_trucks, FleetObservation.MAX_TRUCKS)
        self.n_factories = min(n_factories, FleetObservation.MAX_FACTORIES)
        
        # Action space:
        # 0: NO-OP
        # 1 to n_trucks: Smart dispatch
        # n_trucks+1 to 2*n_trucks: Return to hub
        # 2*n_trucks+1 to 2*n_trucks+(n_trucks*n_factories): Specific assignment
        self.smart_dispatch_start = 1
        self.return_hub_start = 1 + self.n_trucks
        self.specific_start = 1 + 2 * self.n_trucks
        self.action_size = 1 + 2 * self.n_trucks + (self.n_trucks * self.n_factories)
        
    def decode(self, action: int) -> dict:
        """Convert discrete action to semantic command."""
        if action == 0:
            return {"type": "NOOP"}
        
        elif self.smart_dispatch_start <= action < self.return_hub_start:
            truck_id = action - self.smart_dispatch_start
            return {"type": "SMART_DISPATCH", "truck_id": truck_id}
        
        elif self.return_hub_start <= action < self.specific_start:
            truck_id = action - self.return_hub_start
            return {"type": "RETURN_TO_HUB", "truck_id": truck_id}
        
        else:
            # Specific assignment
            idx = action - self.specific_start
            truck_id = idx // self.n_factories
            factory_id = idx % self.n_factories
            
            if truck_id >= self.n_trucks or factory_id >= self.n_factories:
                return {"type": "NOOP"}  # Invalid action
            
            return {
                "type": "DISPATCH_TO_FACTORY",
                "truck_id": truck_id,
                "factory_id": factory_id
            }
    
    def get_space(self) -> gym.spaces.Discrete:
        return gym.spaces.Discrete(self.action_size)
    
    def get_action_mask(self, trucks: List["Truck"], factories: List["Factory"]) -> np.ndarray:
        """
        Return a mask of valid actions (1 = valid, 0 = invalid).
        Useful for masking invalid actions in RL.
        """
        mask = np.zeros(self.action_size, dtype=np.int8)
        mask[0] = 1  # NOOP is always valid
        
        # Smart dispatch: valid if truck is idle
        for i, t in enumerate(trucks[:self.n_trucks]):
            if t.status == "idle" and t.operating_hours_remaining > 0:
                mask[self.smart_dispatch_start + i] = 1
        
        # Return to hub: valid if truck has cargo
        for i, t in enumerate(trucks[:self.n_trucks]):
            if t.current_cargo and t.status in ["idle", "en_route", "loading"]:
                mask[self.return_hub_start + i] = 1
        
        # Specific dispatch: valid if truck idle and factory has cargo
        for t_idx, t in enumerate(trucks[:self.n_trucks]):
            if t.status != "idle" or t.operating_hours_remaining <= 0:
                continue
            for f_idx, f in enumerate(factories[:self.n_factories]):
                if f.current_cargo:
                    action_idx = self.specific_start + t_idx * self.n_factories + f_idx
                    mask[action_idx] = 1
        
        return mask