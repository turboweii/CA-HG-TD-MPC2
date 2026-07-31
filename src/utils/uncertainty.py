"""
Uncertainty Manager for Stochastic Environment
Handles random sampling of demands, weather, equipment failures, etc.
"""

import numpy as np
from typing import Optional, Dict, Tuple


class UncertaintyManager:
    """
    Manages all sources of uncertainty in the environment.
    
    Features:
    - OD demand uncertainty
    - Renewable energy (weather) uncertainty  
    - Household load uncertainty
    - Equipment failure (optional)
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize uncertainty manager.
        
        Args:
            config: Configuration dict with uncertainty parameters
        """
        self.config = config or {}
        uncertainty_config = self.config.get('uncertainty', {})
        
        # OD demand uncertainty
        self.demand_uncertainty = uncertainty_config.get('demand_uncertainty', True)
        self.demand_noise_std = uncertainty_config.get('demand_noise_std', 0.2)
        self.demand_noise_type = uncertainty_config.get('demand_noise_type', 'multiplicative')
        
        # Renewable energy uncertainty
        self.renewable_uncertainty = uncertainty_config.get('renewable_uncertainty', True)
        self.weather_probs = np.array(uncertainty_config.get('weather_probabilities', [0.5, 0.3, 0.2]))
        self.weather_factors = np.array(uncertainty_config.get('weather_factors', [1.0, 0.7, 0.3]))
        
        # Household load uncertainty
        self.load_uncertainty = uncertainty_config.get('load_uncertainty', True)
        self.load_noise_std = uncertainty_config.get('load_noise_std', 0.1)
        
        # Equipment failure
        self.equipment_failure = uncertainty_config.get('equipment_failure', False)
        self.failure_rate = uncertainty_config.get('failure_rate', 0.05)
        
        # Random seed control
        self.use_fixed_seed = uncertainty_config.get('use_fixed_seed', False)
        self.random_seed = uncertainty_config.get('random_seed', 42)
        
        # Current episode state
        self.current_weather_factor = 1.0
        self.current_demand_multiplier = None
        self.failed_equipment = []
        
        if self.use_fixed_seed:
            np.random.seed(self.random_seed)
    
    def reset(self) -> Dict:
        """
        Sample new uncertainty for a new episode.
        
        Returns:
            Dict with sampled uncertainty parameters
        """
        # Sample weather for this episode
        if self.renewable_uncertainty:
            weather_idx = np.random.choice(
                len(self.weather_factors), 
                p=self.weather_probs
            )
            self.current_weather_factor = self.weather_factors[weather_idx]
        else:
            self.current_weather_factor = 1.0
        
        # Sample demand multiplier for this episode
        if self.demand_uncertainty:
            if self.demand_noise_type == 'multiplicative':
                # Multiplicative noise: D = D_base * (1 + noise)
                noise = np.random.normal(0, self.demand_noise_std)
                self.current_demand_multiplier = max(0.3, 1.0 + noise)  # At least 30%
            else:  # additive
                # Will be applied per OD pair
                self.current_demand_multiplier = 1.0
        else:
            self.current_demand_multiplier = 1.0
        
        # Sample equipment failures
        self.failed_equipment = []
        # Equipment failure sampling will be done when needed
        
        return {
            'weather_factor': self.current_weather_factor,
            'demand_multiplier': self.current_demand_multiplier,
            'failed_equipment': self.failed_equipment
        }
    
    def sample_demand_uncertainty(self, base_demand: np.ndarray) -> np.ndarray:
        """
        Apply demand uncertainty to base demand.
        
        Args:
            base_demand: Base OD demand values
            
        Returns:
            Demand with uncertainty applied
        """
        if not self.demand_uncertainty:
            return base_demand.copy()
        
        if self.demand_noise_type == 'multiplicative':
            # Use episode-level multiplier
            return base_demand * self.current_demand_multiplier
        else:  # additive
            # Add independent noise to each OD pair
            noise = np.random.normal(0, self.demand_noise_std, size=base_demand.shape)
            return np.maximum(base_demand + noise, base_demand * 0.3)  # At least 30%
    
    def sample_renewable_uncertainty(self, base_generation: np.ndarray) -> np.ndarray:
        """
        Apply weather uncertainty to renewable generation.
        
        Args:
            base_generation: Base PV generation profile
            
        Returns:
            Generation with weather uncertainty applied
        """
        if not self.renewable_uncertainty:
            return base_generation.copy()
        
        return base_generation * self.current_weather_factor
    
    def sample_load_uncertainty(self, base_load: np.ndarray) -> np.ndarray:
        """
        Apply uncertainty to household load.
        
        Args:
            base_load: Base household load
            
        Returns:
            Load with uncertainty applied
        """
        if not self.load_uncertainty:
            return base_load.copy()
        
        # Multiplicative noise
        noise = np.random.normal(1.0, self.load_noise_std, size=base_load.shape)
        return base_load * np.maximum(noise, 0.5)  # At least 50% load
    
    def sample_equipment_failure(self, num_equipment: int) -> np.ndarray:
        """
        Sample equipment failures.
        
        Args:
            num_equipment: Number of equipment units (e.g., charging stations)
            
        Returns:
            Boolean array indicating which equipment has failed
        """
        if not self.equipment_failure:
            return np.zeros(num_equipment, dtype=bool)
        
        # Each equipment has independent failure probability
        failures = np.random.rand(num_equipment) < self.failure_rate
        return failures
    
    def get_current_state(self) -> Dict:
        """
        Get current uncertainty state.
        
        Returns:
            Dict with current uncertainty parameters
        """
        return {
            'weather_factor': self.current_weather_factor,
            'demand_multiplier': self.current_demand_multiplier,
            'weather_type': self._get_weather_type(),
            'failed_equipment': self.failed_equipment
        }
    
    def _get_weather_type(self) -> str:
        """Get weather type string"""
        if not self.renewable_uncertainty:
            return 'N/A'
        
        # Find closest weather factor
        idx = np.argmin(np.abs(self.weather_factors - self.current_weather_factor))
        weather_types = ['Sunny', 'Cloudy', 'Rainy']
        return weather_types[idx] if idx < len(weather_types) else 'Unknown'


class DemandElasticityModel:
    """
    Demand elasticity model for price-responsive demand.
    
    Models how EV/GV demand responds to prices/tolls using exponential utility.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize demand elasticity model.
        
        Args:
            config: Configuration dict
        """
        self.config = config or {}
        elasticity_config = self.config.get('demand_elasticity', {})
        
        self.enable = elasticity_config.get('enable', True)
        
        # EV price elasticity
        self.ev_price_elasticity = elasticity_config.get('ev_price_elasticity', -0.5)
        self.ev_base_price = elasticity_config.get('ev_base_price', 150.0)
        
        # GV toll elasticity
        self.gv_toll_elasticity = elasticity_config.get('gv_toll_elasticity', -0.3)
        
        # Minimum demand ratio
        self.min_demand_ratio = elasticity_config.get('min_demand_ratio', 0.3)
    
    def apply_ev_price_elasticity(
        self, 
        base_demand: np.ndarray, 
        prices: np.ndarray,
        od_to_fcs_mapping: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Apply LINEAR price elasticity to EV demand.
        
        D_new = D_base * (1 + elasticity * (price - base_price) / base_price)
        
        Example: elasticity=-0.5, price increases 20% -> demand decreases 10%
        
        Args:
            base_demand: Base EV demand for each OD pair
            prices: Charging prices at FCS ($/MWh)
            od_to_fcs_mapping: Which FCS each EV OD pair uses (if available)
            
        Returns:
            Adjusted EV demand
        """
        if not self.enable or len(base_demand) == 0:
            return base_demand.copy()
        
        # Numerical safety: clip prices to reasonable range
        prices = np.clip(prices, 50.0, 300.0)  # Reasonable price range for $/MWh
        
        # Average price (if no mapping provided)
        if od_to_fcs_mapping is None:
            avg_price = np.mean(prices)
            price_ratio = (avg_price - self.ev_base_price) / self.ev_base_price
            # Linear elasticity: multiplier = 1 + elasticity * price_change_ratio
            multiplier = 1.0 + self.ev_price_elasticity * price_ratio
        else:
            # Use specific FCS prices
            relevant_prices = prices[od_to_fcs_mapping]
            price_ratios = (relevant_prices - self.ev_base_price) / self.ev_base_price
            # Linear elasticity
            multiplier = 1.0 + self.ev_price_elasticity * price_ratios
        
        # Clip multiplier to reasonable range [0.3, 2.0]
        multiplier = np.clip(multiplier, 0.3, 2.0)
        
        # Apply elasticity with minimum demand constraint
        adjusted_demand = base_demand * multiplier
        min_demand = base_demand * self.min_demand_ratio
        
        # Additional safety: ensure no NaN or Inf
        adjusted_demand = np.nan_to_num(adjusted_demand, nan=base_demand.copy(), 
                                        posinf=base_demand * 2.0, 
                                        neginf=base_demand * self.min_demand_ratio)
        
        return np.maximum(adjusted_demand, min_demand)
    
    def apply_gv_toll_elasticity(
        self,
        base_demand: np.ndarray,
        tolls: np.ndarray,
        od_uses_toll: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Apply LINEAR toll elasticity to GV demand.
        
        D_new = D_base * (1 + elasticity * toll / max_toll)
        
        Example: elasticity=-0.3, toll=$5 (50% of max) -> demand decreases 15%
        
        Args:
            base_demand: Base GV demand for each OD pair
            tolls: Toll amounts on tolled roads
            od_uses_toll: Boolean array indicating if OD pair uses tolled roads
            
        Returns:
            Adjusted GV demand
        """
        if not self.enable or len(base_demand) == 0:
            return base_demand.copy()
        
        # Numerical safety: clip tolls to reasonable range
        tolls = np.clip(tolls, 0.0, 20.0)  # Reasonable toll range
        
        # Average toll impact
        avg_toll = np.mean(tolls)
        
        if od_uses_toll is None:
            # All GV OD pairs affected by average toll
            # Normalize by max toll (10$ after config change)
            toll_ratio = avg_toll / 10.0
            # Linear elasticity: multiplier = 1 + elasticity * toll_ratio
            multiplier = 1.0 + self.gv_toll_elasticity * toll_ratio
        else:
            # Only affected OD pairs
            multiplier = np.ones(len(base_demand))
            affected = od_uses_toll
            toll_ratio = avg_toll / 10.0
            multiplier[affected] = 1.0 + self.gv_toll_elasticity * toll_ratio
        
        # Clip multiplier to reasonable range [0.3, 2.0]
        multiplier = np.clip(multiplier, 0.3, 2.0)
        
        # Apply elasticity with minimum demand constraint
        adjusted_demand = base_demand * multiplier
        min_demand = base_demand * self.min_demand_ratio
        
        # Additional safety: ensure no NaN or Inf
        adjusted_demand = np.nan_to_num(adjusted_demand, nan=base_demand.copy(),
                                        posinf=base_demand * 2.0,
                                        neginf=base_demand * self.min_demand_ratio)
        
        return np.maximum(adjusted_demand, min_demand)
