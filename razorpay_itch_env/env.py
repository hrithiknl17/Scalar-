import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Tuple, Optional, List
from .models import Factory, Truck, Cargo
from .spaces import FleetObservation, FleetAction


class RazorpayItchEnv(gym.Env):
    """
    Dynamic Vehicle Routing Problem with Capacity Constraints.
    
    The Real-World Task: An AI agent must manage a fleet of freight trucks 
    to pick up newly manufactured goods from various factory floors and route 
    them to shipping hubs. The agent must maximize the trucks' cargo space 
    while minimizing fuel consumption and preventing factory floors from 
    overflowing with uncollected goods.
    
    Partial Progress Reward Structure:
    +1.0: Successfully picking up a load that pushes a truck to >90% capacity
    +0.5: Picking up a load, but the truck is mostly empty (inefficient)
    +0.3: Successfully returning to hub with cargo
    -0.1: Every tick a factory's loading dock is completely full
    -0.5: Sending a truck to a factory when it doesn't have enough capacity
    -1.0: Truck runs out of operating hours before returning to hub
    """
    
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 4,
    }
    
    def __init__(self, 
                 n_factories: int = 10,
                 n_trucks: int = 5,
                 grid_size: float = 100.0,
                 max_steps: int = 480,
                 render_mode: Optional[str] = None,
                 seed: Optional[int] = None):
        super().__init__()
        
        self.n_factories = min(n_factories, FleetObservation.MAX_FACTORIES)
        self.n_trucks = min(n_trucks, FleetObservation.MAX_TRUCKS)
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.render_mode = render_mode
        
        # Random state
        self._np_random = np.random.RandomState(seed)
        
        # Spaces
        self.observation_space = FleetObservation.get_space()
        self.action_handler = FleetAction(self.n_trucks, self.n_factories)
        self.action_space = self.action_handler.get_space()
        
        # State
        self.factories: List[Factory] = []
        self.trucks: List[Truck] = []
        self.hub_location = (grid_size / 2, grid_size / 2)
        self.traffic_grid: np.ndarray = np.ones((10, 10))
        self.current_step = 0
        
        # Metrics
        self.total_fuel_consumed = 0.0
        self.total_cargo_delivered = 0
        self.total_cargo_picked_up = 0
        self.overflow_events = 0
        self.failed_dispatches = 0
        self.stranded_trucks = 0
        
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        
        if seed is not None:
            self._np_random = np.random.RandomState(seed)
        
        self._generate_scenario()
        self.current_step = 0
        self.total_fuel_consumed = 0.0
        self.total_cargo_delivered = 0
        self.total_cargo_picked_up = 0
        self.overflow_events = 0
        self.failed_dispatches = 0
        self.stranded_trucks = 0
        
        obs = self._get_obs()
        info = self._get_info()
        
        return obs, info
    
    def _generate_scenario(self):
        """Generate random factory/truck layout."""
        # Generate factories at random locations (not too close to hub)
        self.factories = []
        min_dist_from_hub = self.grid_size * 0.1
        
        for i in range(self.n_factories):
            while True:
                loc = (
                    self._np_random.uniform(0, self.grid_size),
                    self._np_random.uniform(0, self.grid_size)
                )
                dist_from_hub = self._distance(loc, self.hub_location)
                if dist_from_hub > min_dist_from_hub:
                    break
            
            self.factories.append(Factory(
                id=i,
                location=loc,
                loading_dock_capacity=self._np_random.randint(3, 8),
                production_rate=self._np_random.uniform(0.1, 0.4),
                current_cargo=[]
            ))
        
        # Generate trucks at hub
        self.trucks = []
        for i in range(self.n_trucks):
            self.trucks.append(Truck(
                id=i,
                location=self.hub_location,
                max_weight=self._np_random.uniform(8000, 15000),
                max_volume=self._np_random.uniform(40, 80),
                fuel_efficiency=self._np_random.uniform(3, 6),
                operating_hours_remaining=self.max_steps,
                current_cargo=[],
                current_route=[]
            ))
        
        # Initial cargo
        for factory in self.factories:
            n_initial = self._np_random.randint(1, 4)
            for _ in range(n_initial):
                cargo = self._generate_cargo()
                factory.add_cargo(cargo)
        
        # Random traffic
        self.traffic_grid = self._np_random.uniform(0.5, 2.0, (10, 10))
    
    def _generate_cargo(self) -> Cargo:
        """Generate random cargo."""
        return Cargo(
            weight=self._np_random.uniform(500, 2500),
            volume=self._np_random.uniform(2, 12),
            priority=self._np_random.randint(1, 6),
            time_waiting=0,
            destination_hub=0
        )
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one timestep."""
        reward = 0.0
        command = self.action_handler.decode(action)
        
        # Process action
        if command["type"] == "DISPATCH_TO_FACTORY":
            r = self._dispatch_truck(command["truck_id"], command["factory_id"])
            reward += r
            if r < 0:
                self.failed_dispatches += 1
                
        elif command["type"] == "SMART_DISPATCH":
            r = self._smart_dispatch(command["truck_id"])
            reward += r
            if r < 0:
                self.failed_dispatches += 1
                
        elif command["type"] == "RETURN_TO_HUB":
            reward += self._return_to_hub(command["truck_id"])
        
        # Simulation update
        self._update_simulation()
        
        # Spawn new cargo
        self._spawn_new_cargo()
        
        # Calculate continuous rewards/penalties
        reward += self._calculate_step_rewards()
        
        self.current_step += 1
        
        # Check termination
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        # End-of-episode penalties
        if terminated:
            for truck in self.trucks:
                if truck.current_cargo:
                    # Truck stranded with cargo
                    reward -= 1.0
                    self.stranded_trucks += 1
        
        obs = self._get_obs()
        info = self._get_info()
        
        return obs, reward, terminated, truncated, info
    
    def _dispatch_truck(self, truck_id: int, factory_id: int) -> float:
        """Attempt to dispatch truck to factory."""
        if truck_id >= len(self.trucks) or factory_id >= len(self.factories):
            return -0.1  # Invalid
        
        truck = self.trucks[truck_id]
        factory = self.factories[factory_id]
        
        if truck.status != "idle":
            return -0.05  # Truck busy
        
        if not factory.current_cargo:
            return -0.1  # Empty factory
        
        # Check capacity fit for next cargo
        next_cargo = factory.current_cargo[0]
        if not truck.can_fit(next_cargo):
            return -0.5  # Insufficient capacity
        
        # Calculate distance and fuel cost
        dist = self._distance(truck.location, factory.location)
        fuel_cost = dist / truck.fuel_efficiency
        self.total_fuel_consumed += fuel_cost
        
        # Move truck and load cargo
        truck.location = factory.location
        cargo = factory.remove_cargo(0)
        truck.load_cargo(cargo)
        truck.status = "loading"
        truck.target_factory_id = factory_id
        self.total_cargo_picked_up += 1
        
        # REWARD SHAPING based on utilization
        utilization = truck.utilization
        if utilization > 0.9:
            return 1.0  # Highly efficient
        elif utilization > 0.7:
            return 0.8
        elif utilization > 0.5:
            return 0.6
        else:
            return 0.5  # Inefficient
    
    def _smart_dispatch(self, truck_id: int) -> float:
        """Auto-assign to nearest factory with cargo that fits."""
        if truck_id >= len(self.trucks):
            return -0.1
        
        truck = self.trucks[truck_id]
        if truck.status != "idle":
            return -0.05
        
        # Find best factory (nearest with fitting cargo)
        best_factory = None
        best_score = float('inf')
        
        for factory in self.factories:
            if not factory.current_cargo:
                continue
            
            next_cargo = factory.current_cargo[0]
            if not truck.can_fit(next_cargo):
                continue
            
            dist = self._distance(truck.location, factory.location)
            # Score: distance - priority bonus
            priority_bonus = max(c.priority for c in factory.current_cargo) * 5
            score = dist - priority_bonus
            
            if score < best_score:
                best_score = score
                best_factory = factory
        
        if best_factory is None:
            return -0.1
        
        return self._dispatch_truck(truck_id, best_factory.id)
    
    def _return_to_hub(self, truck_id: int) -> float:
        """Send truck back to hub to unload."""
        if truck_id >= len(self.trucks):
            return -0.1
        
        truck = self.trucks[truck_id]
        
        if not truck.current_cargo:
            return -0.1  # Returning empty is wasteful
        
        # Calculate fuel cost
        dist = self._distance(truck.location, self.hub_location)
        fuel_cost = dist / truck.fuel_efficiency
        self.total_fuel_consumed += fuel_cost
        
        # Move to hub and unload
        truck.location = self.hub_location
        n_cargo = len(truck.current_cargo)
        truck.unload_all()
        truck.status = "idle"
        truck.current_route = []
        truck.target_factory_id = -1
        
        self.total_cargo_delivered += n_cargo
        
        return 0.3 * n_cargo
    
    def _update_simulation(self):
        """Update truck positions, fuel, time."""
        for truck in self.trucks:
            truck.operating_hours_remaining -= 1
            
            # Simple state transitions
            if truck.status == "loading":
                truck.status = "idle"  # Done loading
            
            # Age cargo
            for cargo in truck.current_cargo:
                cargo.time_waiting += 1
    
    def _spawn_new_cargo(self):
        """Generate new cargo at factories."""
        for factory in self.factories:
            if self._np_random.random() < factory.production_rate:
                cargo = self._generate_cargo()
                if not factory.add_cargo(cargo):
                    # Factory full - cargo rejected
                    pass
    
    def _calculate_step_rewards(self) -> float:
        """Continuous penalties for bad states."""
        reward = 0.0
        
        # Penalty for factory overflow
        for factory in self.factories:
            if factory.is_at_capacity:
                reward -= 0.1
                self.overflow_events += 1
                factory.overflow_penalty_accumulated += 0.1
            
            # Age cargo waiting
            for cargo in factory.current_cargo:
                cargo.time_waiting += 1
                if cargo.time_waiting > 50:
                    reward -= 0.01  # Cargo waiting too long
        
        # Small penalty for idle trucks with remaining hours
        for truck in self.trucks:
            if truck.status == "idle" and truck.operating_hours_remaining > 0:
                if not truck.current_cargo:
                    reward -= 0.005  # Opportunity cost
        
        return reward
    
    def _distance(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        """Euclidean distance."""
        return np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
    
    def _get_obs(self) -> np.ndarray:
        """Get observation vector."""
        obs = FleetObservation(
            factories=self.factories,
            trucks=self.trucks,
            traffic_grid=self.traffic_grid,
            current_step=self.current_step,
            max_steps=self.max_steps
        )
        return obs.to_vector()
    
    def _get_info(self) -> dict:
        """Get info dict."""
        return {
            "fuel_consumed": self.total_fuel_consumed,
            "cargo_delivered": self.total_cargo_delivered,
            "cargo_picked_up": self.total_cargo_picked_up,
            "overflow_events": self.overflow_events,
            "failed_dispatches": self.failed_dispatches,
            "stranded_trucks": self.stranded_trucks,
            "avg_utilization": np.mean([t.utilization for t in self.trucks]),
            "step": self.current_step,
        }
    
    def render(self):
        """Render environment."""
        if self.render_mode is None:
            return
        
        # Import renderer here to avoid dependency issues
        from .renderer import FleetRenderer
        
        if not hasattr(self, '_renderer'):
            self._renderer = FleetRenderer(self)
        
        return self._renderer.render(self.render_mode)
    
    def close(self):
        """Close environment."""
        if hasattr(self, '_renderer'):
            self._renderer.close()