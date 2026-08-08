"""
Uncertainty Manager for the RiskSafe coupled power-traffic environment.

Single source of truth for every episode-level exogenous factor
(``sample_day_factors``): weather category, global day demand multiplier,
per-OD demand factors, per-node household load multipliers and the
virtual-EV population episode seed.  ``reset()`` samples a fresh day;
scenario mode (manifest replay) injects a stored day verbatim via
``set_day_factors`` — the two paths share the same application code
(``apply_demand_factors``), so a manifest day is exactly the day the
stochastic path would have sampled.
"""

import numpy as np
from typing import Dict, Optional


class UncertaintyManager:
    """
    Manages all sources of uncertainty in the environment.

    Features:
    - OD demand uncertainty
    - Renewable energy (weather) uncertainty
    - Household load uncertainty
    """

    def __init__(self, config: Optional[Dict] = None, seed: Optional[int] = None):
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

        # Random seed control
        self.use_fixed_seed = uncertainty_config.get('use_fixed_seed', False)
        self.random_seed = uncertainty_config.get('random_seed', 42)
        if seed is None and self.use_fixed_seed:
            seed = self.random_seed
        self.rng = np.random.default_rng(seed)

        # Multi-day domain randomization.  A single scalar demand multiplier
        # creates only "the same day, uniformly busier"; per-OD variation and
        # event jitter change the spatial/temporal coordination problem too.
        self.demand_per_od_std = float(
            uncertainty_config.get('demand_per_od_std', 0.0))
        self.event_step_jitter = int(
            uncertainty_config.get('event_step_jitter', 0))
        self.event_duration_jitter = int(
            uncertainty_config.get('event_duration_jitter', 0))
        self.event_severity_std = float(
            uncertainty_config.get('event_severity_std', 0.0))
        self.ev_population_uncertainty = bool(
            uncertainty_config.get('ev_population_uncertainty', False))

        # Current episode state (set by sample_day_factors / set_day_factors)
        self.current_weather_factor = 1.0
        self.current_demand_multiplier = 1.0
        self.current_od_factors = np.zeros(0, dtype=np.float64)
        self.current_load_multipliers = np.zeros(0, dtype=np.float64)
        self.day_factors: Dict = {}

    def seed(self, seed: int) -> None:
        """Reset this environment's private RNG without touching NumPy global state."""
        self.rng = np.random.default_rng(int(seed))

    def sample_day_factors(self, num_od_pairs: int = 0,
                           num_nodes: int = 0) -> Dict:
        """Sample every episode-level exogenous factor in one call.

        THE single source of truth for day factors, shared by the stochastic
        env path (``reset``) and the scenario manifest generator, so the two
        draw from exactly the same distributions and clamps.  Draw order is
        fixed so a given seed yields a given day: weather -> global demand
        multiplier -> episode seed -> per-OD factors -> per-node load
        factors.

        Returns a self-describing dict (also stored as ``self.day_factors``):
        it carries ``demand_uncertainty`` / ``demand_noise_type`` so the
        manifest can be applied verbatim by ``apply_demand_factors`` even if
        the replaying config differs.
        """
        # Weather (episode-level category)
        if self.renewable_uncertainty:
            weather_idx = int(self.rng.choice(
                len(self.weather_factors), p=self.weather_probs))
            self.current_weather_factor = float(self.weather_factors[weather_idx])
        else:
            self.current_weather_factor = 1.0

        # Global day demand multiplier
        if self.demand_uncertainty and self.demand_noise_type == 'multiplicative':
            self.current_demand_multiplier = max(
                0.3, 1.0 + float(self.rng.normal(0, self.demand_noise_std)))
        else:
            self.current_demand_multiplier = 1.0

        # Per-OD demand factors (multiplicative: factors; additive: deltas)
        if self.demand_uncertainty:
            if self.demand_noise_type == 'multiplicative':
                od_factors = np.ones(num_od_pairs, dtype=np.float64)
                if self.demand_per_od_std > 0 and num_od_pairs > 0:
                    od_factors += self.rng.normal(
                        0.0, self.demand_per_od_std, size=num_od_pairs)
                    od_factors = np.clip(od_factors, 0.4, 1.8)
            else:  # additive
                od_factors = (self.rng.normal(0.0, self.demand_noise_std,
                                              size=num_od_pairs)
                              if num_od_pairs > 0 else np.zeros(0))
        else:
            od_factors = np.ones(num_od_pairs, dtype=np.float64)

        # Per-node household load multipliers
        if self.load_uncertainty and num_nodes > 0:
            load_factors = np.maximum(
                self.rng.normal(1.0, self.load_noise_std, size=num_nodes), 0.5)
        else:
            load_factors = np.ones(num_nodes, dtype=np.float64)

        # EV-population episode seed (virtual individual EV draws)
        episode_seed = (int(self.rng.integers(0, 2**31 - 1))
                        if self.ev_population_uncertainty else 0)

        self.current_od_factors = od_factors
        self.current_load_multipliers = load_factors
        self.day_factors = {
            'weather_factor': self.current_weather_factor,
            'demand_multiplier': self.current_demand_multiplier,
            'od_factors': od_factors.tolist(),
            'load_factors': load_factors.tolist(),
            'episode_seed': episode_seed,
            'demand_uncertainty': bool(self.demand_uncertainty),
            'demand_noise_type': self.demand_noise_type,
        }
        return dict(self.day_factors)

    def set_day_factors(self, day_factors: Dict) -> None:
        """Use a manifest's stored day factors verbatim (scenario mode).

        No random draws: the manifest is the authority for the whole
        episode.  Values are re-typed to float arrays for the environment.
        """
        self.day_factors = dict(day_factors)
        self.current_weather_factor = float(day_factors['weather_factor'])
        self.current_demand_multiplier = float(day_factors['demand_multiplier'])
        self.current_od_factors = np.asarray(
            day_factors['od_factors'], dtype=np.float64)
        self.current_load_multipliers = np.asarray(
            day_factors['load_factors'], dtype=np.float64)

    def reset(self, num_od_pairs: int = 0, num_nodes: int = 0) -> Dict:
        """
        Sample a fresh day of uncertainty for a new episode.

        Args:
            num_od_pairs: number of OD pairs (per-OD factor sampling).
            num_nodes: number of PDN nodes (load multiplier sampling).

        Returns:
            Dict with the episode's sampled uncertainty parameters.
        """
        self.sample_day_factors(num_od_pairs, num_nodes)
        return {
            'weather_factor': self.current_weather_factor,
            'demand_multiplier': self.current_demand_multiplier,
            'episode_seed': int(self.day_factors['episode_seed']),
        }

    def apply_demand_factors(self, base_demand: np.ndarray,
                             day_factors: Optional[Dict] = None) -> np.ndarray:
        """
        Apply the episode's sampled (or manifest-stored) demand factors to
        the base OD demand.  Pure application — no random draws.  The day
        factors are self-describing, so the multiplicative/additive semantics
        stored in the manifest are what get applied.
        """
        df = self.day_factors if day_factors is None else day_factors
        if not df.get('demand_uncertainty', self.demand_uncertainty):
            return base_demand.copy()
        if df.get('demand_noise_type', self.demand_noise_type) == 'multiplicative':
            od_factors = np.asarray(df['od_factors'], dtype=np.float64)
            return base_demand * float(df['demand_multiplier']) * od_factors
        else:  # additive
            noise = np.asarray(df['od_factors'], dtype=np.float64)
            return np.maximum(base_demand + noise, base_demand * 0.3)

    def sample_events(self, base_events, episode_length: int):
        """Return a reproducible randomized copy of exogenous day events."""
        events = []
        for base in base_events or []:
            ev = dict(base)
            duration = max(1, int(ev.get('duration', 1)))
            if self.event_duration_jitter > 0:
                duration += int(self.rng.integers(
                    -self.event_duration_jitter,
                    self.event_duration_jitter + 1))
                duration = max(1, duration)
            step = int(ev.get('step', 0))
            if self.event_step_jitter > 0:
                step += int(self.rng.integers(
                    -self.event_step_jitter, self.event_step_jitter + 1))
            ev['duration'] = duration
            ev['step'] = int(np.clip(step, 0, max(0, episode_length - duration)))
            if self.event_severity_std > 0:
                if 'capacity_factor' in ev:
                    ev['capacity_factor'] = float(np.clip(
                        float(ev['capacity_factor'])
                        + self.rng.normal(0.0, self.event_severity_std),
                        0.2, 1.0))
                if 'demand_factor' in ev:
                    ev['demand_factor'] = float(np.clip(
                        float(ev['demand_factor'])
                        + self.rng.normal(0.0, self.event_severity_std),
                        1.0, 3.0))
            events.append(ev)
        return events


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

        # Demand destruction is not a free social benefit.  Unless the reward
        # also includes consumer-surplus / lost-trip cost, tolls should change
        # route choice rather than silently remove trips from the objective.
        # Keep elasticity opt-in so configs without an explicit welfare model
        # remain transfer-neutral and demand-conserving.
        self.enable = elasticity_config.get('enable', False)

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

        Example: elasticity=-0.5, toll=$5 (50% of max) -> demand decreases 15%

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
