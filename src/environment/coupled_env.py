"""
Coupled Environment
Combines Traffic Network and Power Grid environments.
Computes the shared social welfare reward function.
"""

import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass

from .traffic_network import TrafficNetwork
from .power_grid import PowerGrid
from ..utils.data_loader import DataLoader
from ..utils.uncertainty import UncertaintyManager, DemandElasticityModel


@dataclass
class CoupledState:
    """Combined state from both environments"""
    pdn_state: np.ndarray  # [t, P_dg, P_res, P_ev, P_h]
    tn_state: np.ndarray   # [X_C, X_R]
    time_step: int


class CoupledEnvironment:
    """
    Coupled Power Grid and Traffic Network Environment.
    
    This environment:
    - Manages interaction between two sub-environments
    - Computes the shared social welfare reward
    - Provides separate observations for each agent
    """
    
    def __init__(self, data_dir: str = "data", config: Optional[dict] = None):
        """
        Initialize coupled environment.
        
        Args:
            data_dir: Path to data directory
            config: Configuration dictionary
        """
        self.config = config or self._default_config()
        
        # Load data (pass config for PV/WT node assignments)
        self.data_loader = DataLoader(data_dir, env_config=self.config)
        self.data_loader.load_all()
        
        # Create sub-environments
        self.traffic_network = TrafficNetwork(self.data_loader, self.config)
        self.power_grid = PowerGrid(self.data_loader, self.config)
        
        # Uncertainty and elasticity managers
        self.uncertainty_manager = UncertaintyManager(self.config)
        self.demand_elasticity = DemandElasticityModel(self.config)
        
        # Episode settings
        env_config = self.config.get('environment', {})
        self.episode_length = env_config.get('episode_length', 96)
        self.time_resolution = env_config.get('time_resolution', 0.25)  # hours per step (15 min)
        self.current_step = 0
        
        # Reward parameters
        self._load_reward_config()
        
        # State
        self.current_state: Optional[CoupledState] = None
    
    def _default_config(self) -> dict:
        """Get default configuration"""
        return {
            'system': {
                'base_mva': 10.0,
                'base_kv': 12.66,
                'base_price': 150.0
            },
            'environment': {
                'episode_length': 96,  # 96 steps per day (15-min resolution)
                'time_resolution': 0.25,  # hours per step
                'coupling_constant': 0.05
            },
            'traffic': {
                'lambda_cost': 0.1,
                'lambda_time': 0.1,
                'eta_cost': 0.4,
                'eta_time': 0.4,
                'eta_random': 0.2,
                'bpr_alpha': 0.15,
                'bpr_beta': 4
            },
            'power_grid': {
                'pv_nodes': [9, 12]
            },
            'reward': {
                'e_bar': 0.05,
                'mu': 15.0,
                'carbon_price': 100.0,
                'emission_quad': 0.001689,
                'emission_linear': 0.897
            },
            'action': {
                'price_offset_min': -10.0,
                'price_offset_max': 10.0,
                'toll_min': 0.0,
                'toll_max': 5.0
            }
        }
    
    def _load_reward_config(self) -> None:
        """Load reward function parameters"""
        reward_config = self.config.get('reward', {})
        
        self.e_bar = reward_config.get('e_bar', 0.05)  # MWh per vehicle
        self.mu = reward_config.get('mu', 15.0)  # $/hour congestion weight
        self.carbon_price = reward_config.get('carbon_price', 100.0)  # $/ton
        self.emission_quad = reward_config.get('emission_quad', 0.001689)
        self.emission_linear = reward_config.get('emission_linear', 0.897)
        # Optional saturation cap on per-step total congestion (models finite
        # gridlock delay; prevents the unbounded BPR (flow/cap)^4 term from
        # producing astronomically large penalties under uncoordinated policies).
        # None -> no cap (backward compatible).
        self.congestion_cap = reward_config.get('congestion_cap', None)
        # --- Reward formulation selector ---
        # 'legacy'        : single social welfare incl. revenue (original behaviour)
        #                   congestion = μ × BPR extra delay (not flow-weighted)
        # 'operator_split': social welfare = r_pdn + r_tn (IPSO/ITSO profit)
        # 'privcpm'       : PrivCPM-aligned: revenue - gen_cost - ω×travel_time
        #                   - μ_loss×power_loss - carbon - V_penalty + toll_revenue
        #                   Uses full travel time (incl. free-flow), flow-weighted.
        self.reward_formulation = reward_config.get('formulation', 'legacy')
        self.value_of_time = reward_config.get('value_of_time', 10.0)  # $/veh-hour (PrivCPM default)
        self.travel_time_cap = reward_config.get('travel_time_cap', None)
        self.power_loss_price = reward_config.get('power_loss_price', 50.0)  # $/MWh for network losses

        # Dynamic-queue penalty prices (active only with traffic.dynamic_station_queues).
        self.unserved_energy_price = reward_config.get('unserved_energy_price', 0.0)
        self.queue_holding_price = reward_config.get('queue_holding_price', 0.0)
        self.terminal_unserved_energy_price = reward_config.get(
            'terminal_unserved_energy_price', 0.0
        )
        # PDN service-cap floor: node voltage at/under which a station's charging
        # service is fully capped by the grid (bidirectional coupling).
        self.pdn_cap_floor = float(reward_config.get('pdn_cap_floor', 0.90))
        # Charging-infrastructure physics: fast-charger PCS (power-conversion
        # system) has a minimum operating power below which it disconnects
        # rather than charge at ~0 power. Physically ~30% of rated power for
        # grid-supporting chargers. Without the floor, voltage at/under
        # v_floor gives power factor 0 -> service_time = E/(P*pf) diverges ->
        # unbounded travel time under deep-undervoltage stress scenarios
        # (non-IID robustness eval). Default 0.0 keeps legacy behavior.
        self.pcs_power_factor_min = float(
            self.config.get('power_grid', {}).get('pcs_power_factor_min', 0.0))
        
        action_config = self.config.get('action', {})
        self.base_price = self.config.get('system', {}).get('base_price', 150.0)
        self.price_offset_min = action_config.get('price_offset_min', -10.0)
        self.price_offset_max = action_config.get('price_offset_max', 10.0)
        self.toll_min = action_config.get('toll_min', 0.0)
        self.toll_max = action_config.get('toll_max', 5.0)
    
    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Reset both environments with uncertainty sampling.
        
        Returns:
            pdn_obs: Power grid observation [t, P_dg, P_res, P_ev, P_h]
            tn_obs: Traffic network observation [X_C, X_R]
        """
        self.current_step = 0
        
        # Sample uncertainty for this episode
        uncertainty_state = self.uncertainty_manager.reset()
        
        # Apply demand uncertainty to OD pairs
        if self.data_loader.od_pair_data is not None:
            base_demand = self.data_loader.od_pair_data.base_demand.copy()
            uncertain_demand = self.uncertainty_manager.sample_demand_uncertainty(base_demand)
            # Update current demand
            self.data_loader.od_pair_data.demand = uncertain_demand
            # Episode-level demand baseline (after uncertainty, before price/toll
            # elasticity). Each step's elastic demand is recomputed FROM this
            # baseline, never from the previous step's already-elastic demand —
            # otherwise the elasticity multiplier compounds multiplicatively
            # across steps (e.g. a constant +5% price decays EV demand to ~0
            # over 96 steps instead of holding a constant response).
            self._episode_base_demand = uncertain_demand.copy()
        
        # Apply renewable uncertainty (will be used in power_grid.step())
        # Store in power_grid for use during episode
        self.power_grid.current_weather_factor = uncertainty_state['weather_factor']
        
        # Apply household load uncertainty
        # Sample per-node multipliers for this episode
        load_multipliers = np.random.normal(1.0, 
            self.uncertainty_manager.load_noise_std, 
            size=self.power_grid.num_nodes) if self.uncertainty_manager.load_uncertainty else None
        if load_multipliers is not None:
            load_multipliers = np.maximum(load_multipliers, 0.5)  # At least 50% load
        self.power_grid.current_load_multipliers = load_multipliers
        
        tn_obs = self.traffic_network.reset()
        pdn_obs = self.power_grid.reset()
        
        self.current_state = CoupledState(
            pdn_state=pdn_obs,
            tn_state=tn_obs,
            time_step=0
        )
        
        return pdn_obs, tn_obs
    
    def step(self, pdn_action: np.ndarray, tn_action: np.ndarray) -> Tuple[
        np.ndarray, np.ndarray, float, bool, dict
    ]:
        """
        Execute one step in both environments.
        
        Args:
            pdn_action: Power grid action (charging price offsets, $/MWh)
            tn_action: Traffic network action (congestion tolls, $)
            
        Returns:
            pdn_obs: Power grid observation
            tn_obs: Traffic network observation
            reward: Shared social welfare reward
            done: Whether episode is finished
            info: Additional information
        """
        # Process actions
        charging_prices = self._process_pdn_action(pdn_action)
        tolls = self._process_tn_action(tn_action)
        
        # Apply demand elasticity (price-responsive demand).
        # IMPORTANT (physical realism): EV trip demand is INELASTIC to charging
        # prices — a driver decides to travel first, then decides where/whether
        # to charge. So EV demand is NOT multiplied by a price elasticity here;
        # the price only acts on the STATION choice via the softmin path cost
        # (price x e_bar on charging links) inside the traffic network. GV trip
        # demand keeps a toll elasticity (toll changes route/whole-trip cost).
        if self.data_loader.od_pair_data is not None:
            # Start from the episode demand baseline (uncertainty applied at
            # reset). Never chain from the previous step's already-modified
            # demand (would compound multiplicatively, see reset()).
            current_demand = getattr(
                self, '_episode_base_demand',
                self.data_loader.od_pair_data.demand.copy(),
            ).copy()

            # Toll elasticity on GV demand only
            gv_mask = self.data_loader.od_pair_data.is_ev == 0
            if np.any(gv_mask):
                gv_base_demand = current_demand[gv_mask]
                gv_elastic_demand = self.demand_elasticity.apply_gv_toll_elasticity(
                    gv_base_demand, tolls
                )
                current_demand[gv_mask] = gv_elastic_demand

            # Update OD demand with elasticity applied
            self.data_loader.od_pair_data.demand = current_demand
        
        # Step traffic network first (to get EV charging demand)
        tn_obs, tn_info = self.traffic_network.step(
            tolls=tolls,
            charging_prices=charging_prices,
            time_step=self.current_step
        )
        
        # Get EV charging demand for power grid
        ev_charging_demand = self.traffic_network.get_charging_demand()

        # This step's mean charge energy per EV (SOC-dependent individuals,
        # replaces the fixed coupling_constant when computing grid load).
        self._avg_energy_mwh = getattr(
            self.traffic_network, 'current_avg_energy_mwh', self.e_bar
        )
        # Per-station demand-side price response: an EV at an expensive
        # station charges less (station choice already responds to price via
        # softmin; this scales the energy actually drawn and paid for).
        self._station_pf = self.traffic_network.get_station_price_factors()
        self.power_grid.coupling_constant = self._avg_energy_mwh

        # Step power grid (tentative, with plug-capped EV demand). The grid
        # sees the price-responsive ENERGY: served rate x station price factor.
        pdn_obs, pdn_info = self.power_grid.step(
            charging_prices=charging_prices,
            ev_charging_demand=ev_charging_demand * self._station_pf,
            time_step=self.current_step
        )

        # PDN service cap (bidirectional coupling). If a station's PDN node
        # voltage is below the limit, the grid cannot physically deliver that
        # much charging power, so the PDN restricts the station's service to
        # what the local voltage headroom allows. Refused EVs return to the TN
        # queue (-> unserved). EV charging is the TN<->PDN carrier. Then re-step
        # the power grid with the PDN-capped demand for accurate voltages.
        ev_charging_demand = self._apply_pdn_service_cap(ev_charging_demand)
        self.power_grid.coupling_constant = self._avg_energy_mwh
        # Expose station queues to the PDN observation (Markov-ize the state).
        self.power_grid.current_station_queues = (
            self.traffic_network.station_queue_vehicles.copy()
        )
        pdn_obs, pdn_info = self.power_grid.step(
            charging_prices=charging_prices,
            ev_charging_demand=ev_charging_demand * self._station_pf,
            time_step=self.current_step
        )

        # Compute shared reward
        reward = self._compute_reward(
            charging_prices=charging_prices,
            ev_demand=ev_charging_demand,
            tn_info=tn_info,
            pdn_info=pdn_info
        )
        
        # Update state
        self.current_step += 1
        done = self.current_step >= self.episode_length
        
        self.current_state = CoupledState(
            pdn_state=pdn_obs,
            tn_state=tn_obs,
            time_step=self.current_step
        )
        
        # Combine info
        info = {
            'traffic': tn_info,
            'power': pdn_info,
            'charging_prices': charging_prices,
            'tolls': tolls,
            'ev_demand': ev_charging_demand,
            # Mean charge energy per EV this step (MWh, SOC-dependent).
            'avg_energy_mwh': getattr(self, '_avg_energy_mwh', self.e_bar),
            # Station-level price-response factors (charge energy at each FCS).
            'station_price_factors': self._station_pf.copy(),
            'reward_components': self._get_reward_components(
                charging_prices, ev_charging_demand, tn_info, pdn_info
            )
        }
        
        return pdn_obs, tn_obs, reward, done, info
    
    def _apply_pdn_service_cap(self, ev_demand: np.ndarray) -> np.ndarray:
        """Derate each FCS's charging power by its PDN voltage headroom.

        When an FCS node voltage is below the limit, the grid cannot supply
        the station's full charging power, so the PDN derates it linearly
        (1.0 at v_min -> 0.0 at v_floor). Derated power means longer charge
        times -> longer plug occupancy -> queueing (the physical PDN->TN half
        of the bidirectional coupling; no direct service refusal). Returns the
        re-computed served rate under the derated power.
        """
        if not self.traffic_network.dynamic_station_queues:
            return ev_demand
        pg = self.power_grid
        v_raw = getattr(pg.current_state, 'voltage_raw', None)
        if v_raw is None:
            return ev_demand
        v_min = pg.v_min
        v_floor = self.pdn_cap_floor  # voltage at/under which charging power -> 0
        pf_min = float(self.pcs_power_factor_min)  # PCS minimum operating power
        num_stations = len(pg.fcs_pdn_nodes)
        factors = np.ones(num_stations, dtype=np.float64)
        for s, pdn_node in enumerate(pg.fcs_pdn_nodes):
            idx = pg.node_to_idx[pdn_node]
            v = float(v_raw[idx])
            if v < v_min:
                frac = (v - v_floor) / max(v_min - v_floor, 1e-9)
                frac = min(max(frac, 0.0), 1.0)
                # derate linearly 1.0 (at v_min) -> pf_min (at/under v_floor):
                # the station keeps serving at its PCS minimum power instead
                # of charging at ~0 W (which would make plug occupancy and
                # travel time unbounded — a modeling cliff, not physics)
                factors[s] = pf_min + (1.0 - pf_min) * frac
        self.traffic_network.apply_pdn_power_factors(factors)
        return self.traffic_network.get_charging_demand()

    def _process_pdn_action(self, action: np.ndarray) -> np.ndarray:
        """
        Process power grid action to charging prices.
        
        Action is price offset in [-10, 10], actual price = base_price + offset
        
        Args:
            action: Price offsets (should be in [-1, 1] from tanh)
            
        Returns:
            Charging prices ($/MWh)
        """
        # Safety: clip action to expected range
        action = np.clip(action, -1.0, 1.0)
        
        # Scale from [-1, 1] to [price_offset_min, price_offset_max]
        offset = (action + 1) / 2 * (self.price_offset_max - self.price_offset_min) + self.price_offset_min
        prices = self.base_price + offset
        
        # Additional safety: ensure prices are in reasonable range
        prices = np.clip(prices, 50.0, 300.0)
        
        return prices
    
    def _process_tn_action(self, action: np.ndarray) -> np.ndarray:
        """
        Process traffic network action to tolls.

        Tolls are one-sided ($0..toll_max): a zero action means NO toll, so the
        mapping is max(0, action) * toll_max, not the two-sided
        (action+1)/2*(max-min)+min used for prices. The old symmetric mapping
        sent a zero action to toll_max/2 (=$5), which is not the neutral
        "no policy" action and — combined with toll elasticity — quietly
        decayed GV demand every step.

        Args:
            action: Toll values (should be in [-1, 1] from tanh)

        Returns:
            Tolls ($)
        """
        # Safety: clip action to expected range
        action = np.clip(action, -1.0, 1.0)

        # One-sided mapping: action 0 -> no toll, action 1 -> toll_max
        tolls = self.toll_min + np.maximum(action, 0.0) * (
            self.toll_max - self.toll_min
        )

        # Additional safety: ensure tolls are in reasonable range
        tolls = np.clip(tolls, 0.0, 20.0)

        return tolls
    
    def _compute_reward(self, charging_prices: np.ndarray, ev_demand: np.ndarray,
                        tn_info: dict, pdn_info: dict) -> float:
        """
        Compute shared social welfare reward.
        
        r_t = Σ(s∈S) λ_{s,t} e_{s,t} + P_h × market_price - Σ(g∈G) C_g(P_{g,t}) 
              - μ Σ(i∈L^R) w_i CL_{i,t} - η Σ(g∈G) ξ_g P_{g,t}
        
        All quantities are scaled by time_resolution to convert from /hour to /step.
        
        Args:
            charging_prices: Prices at each FCS ($/MWh)
            ev_demand: EV demand at each FCS (vehicles/hour)
            tn_info: Traffic network info
            pdn_info: Power grid info
            
        Returns:
            Social welfare reward ($ per time step)
        """
        # Time resolution factor (converts /hour to /step)
        dt = self.time_resolution  # e.g., 0.25 for 15-min steps

        # Mean charge energy per EV this step (SOC-dependent individuals),
        # falls back to the configured e_bar.
        e_bar = getattr(self, '_avg_energy_mwh', self.e_bar)

        # 1a. EV charging revenue: Σ λ_{s,t} * e_{s,t} * dt
        #     e_{s,t} = e_bar * N_{s,t} * price_factor_s (station-level
        #     demand-side response: at an expensive station EVs charge less),
        #     N is vehicles/hour, so multiply by dt.
        pf = getattr(self, '_station_pf',
                     np.ones(len(np.atleast_1d(ev_demand))))
        ev_charging_revenue = np.sum(
            charging_prices * e_bar * ev_demand * pf
        ) * dt
        
        # 1b. Household electricity revenue: P_h × market_price × dt
        #     Household load (MW) × wholesale market price ($/MWh) × dt = $/step
        household_load = pdn_info.get('total_household_load', 0.0)  # MW
        market_price = pdn_info.get('market_price', 0.0)  # $/MWh
        household_revenue = household_load * market_price * dt  # $/step
        
        # Total revenue
        total_revenue = ev_charging_revenue + household_revenue
        
        # 2. Local generation cost: Σ C_g(P_{g,t}) × dt
        #    Note: generation_cost is already computed for instantaneous power,
        #    multiply by dt to get cost for the time step
        local_gen_cost = pdn_info.get('generation_cost', 0.0) * dt
        
        # 3. Grid purchase cost: P_grid * market_price × dt
        grid_purchase_cost = pdn_info.get('grid_purchase_cost', 0.0) * dt
        
        # Total generation cost = local + grid purchase
        total_gen_cost = local_gen_cost + grid_purchase_cost
        
        # 4. Congestion cost: μ * Σ w_i * CL_{i,t} × dt
        _, total_congestion = self.traffic_network.get_congestion_costs()
        if self.congestion_cap is not None:
            total_congestion = min(float(total_congestion), self.congestion_cap)
        congestion_cost = self.mu * total_congestion * dt
        
        # 5. Carbon cost: (local + grid + GV emissions) × carbon_price × dt
        carbon_emission_energy = pdn_info.get('carbon_emission', 0.0)  # tons/hour
        carbon_emission_gv = self.traffic_network.get_gv_carbon_emission()  # tons/hour
        carbon_emission = carbon_emission_energy + carbon_emission_gv
        carbon_cost = carbon_emission * self.carbon_price * dt  # $/step
        
        # 6. Voltage violation penalty (instantaneous, no time scaling needed)
        voltage_violation = pdn_info.get('voltage_violation', 0.0)

        # 7. Dynamic-queue penalties (only active when the traffic network runs
        # finite-capacity FCS queues). Unserved charging = required - actually
        # served; queue holding penalizes deferred vehicles; a terminal term
        # charges any queue left at the episode end.
        # IMPORTANT: use the POST-PDN-cap values. `ev_demand` is the service
        # rate after the PDN voltage-headroom cap was applied, and the traffic
        # network's queue already includes vehicles refused by that cap. Using
        # the pre-cap tn_info values would make the PDN's refusal invisible to
        # the unserved/queue penalty (the reward would show 0 unserved while
        # the grid actually refuses most demand).
        required_charging = float(tn_info.get('required_charging_demand', 0.0))
        served_charging = float(np.sum(ev_demand))
        unserved_charging = max(0.0, required_charging - served_charging)
        unserved_charging_cost = (
            getattr(self, 'unserved_energy_price', 0.0) * e_bar
            * unserved_charging * dt
        )
        queue_vehicles = float(np.sum(
            self.traffic_network.station_queue_vehicles
        ))
        queue_holding_cost = (
            getattr(self, 'queue_holding_price', 0.0) * queue_vehicles * dt
        )
        terminal_queue_cost = 0.0
        if (getattr(self, 'current_step', 0)
                == getattr(self, 'episode_length', 96) - 1):
            terminal_queue_cost = (
                getattr(self, 'terminal_unserved_energy_price', 0.0)
                * e_bar * queue_vehicles
            )
        queue_penalty = (
            unserved_charging_cost + queue_holding_cost + terminal_queue_cost
        )
        
        if self.reward_formulation == 'operator_split':
            total_travel_time = tn_info.get('total_travel_time', 0.0)
            if self.travel_time_cap is not None:
                total_travel_time = min(float(total_travel_time), self.travel_time_cap)
            travel_cost = self.value_of_time * total_travel_time * dt
            carbon_cost_pdn = carbon_emission_energy * self.carbon_price * dt
            carbon_cost_tn = carbon_emission_gv * self.carbon_price * dt
            toll_revenue = float(tn_info.get('toll_revenue', 0.0))  # already $/step
            r_pdn = total_revenue - total_gen_cost - carbon_cost_pdn - voltage_violation
            r_tn = toll_revenue - travel_cost - carbon_cost_tn
            return r_pdn + r_tn - queue_penalty

        if self.reward_formulation == 'privcpm':
            # PrivCPM-aligned: revenue kept, but cost terms follow PrivCPM modeling.
            # UTO cost: ω × Σ(flow × travel_time) — full travel time, flow-weighted
            # PDO cost: μ_loss × power_loss — network active power loss
            # Revenue: charging + household + toll (user requirement)
            total_travel_time = tn_info.get('total_travel_time', 0.0)
            if self.travel_time_cap is not None:
                total_travel_time = min(float(total_travel_time), self.travel_time_cap)
            travel_time_cost = self.value_of_time * total_travel_time * dt

            power_loss_pu = pdn_info.get('power_loss', 0.0)
            base_mva = self.config.get('system', {}).get('base_mva', 10.0)
            power_loss_mw = power_loss_pu * base_mva
            power_loss_cost = self.power_loss_price * power_loss_mw * dt

            toll_revenue = float(tn_info.get('toll_revenue', 0.0))  # already $/step

            reward = (total_revenue + toll_revenue
                      - total_gen_cost
                      - travel_time_cost
                      - power_loss_cost
                      - carbon_cost
                      - voltage_violation
                      - queue_penalty)
            return reward

        if self.reward_formulation == 'transfer_neutral':
            # Transfer-neutral system-cost objective. Charging/household/toll
            # revenue are operator income (internal transfers) that do not create
            # social value, so they are excluded. Maximizing this is equivalent to
            # minimizing the real system cost: generation + energy purchase + user
            # travel time + network losses + carbon + voltage/branch violations +
            # unserved/queue. This is the honest, non-inflated objective.
            total_travel_time = tn_info.get('total_travel_time', 0.0)
            if self.travel_time_cap is not None:
                total_travel_time = min(float(total_travel_time), self.travel_time_cap)
            travel_cost = self.value_of_time * total_travel_time * dt
            power_loss_pu = pdn_info.get('power_loss', 0.0)
            base_mva = self.config.get('system', {}).get('base_mva', 10.0)
            power_loss_cost = self.power_loss_price * (power_loss_pu * base_mva) * dt
            return -(total_gen_cost + travel_cost + power_loss_cost
                     + carbon_cost + voltage_violation + queue_penalty)

        # Legacy social welfare (includes both EV charging and household revenue)
        reward = total_revenue - total_gen_cost - congestion_cost - carbon_cost - voltage_violation - queue_penalty

        return reward
    
    def _get_reward_components(self, charging_prices: np.ndarray, ev_demand: np.ndarray,
                               tn_info: dict, pdn_info: dict) -> dict:
        """Get individual reward components for logging (scaled by time_resolution)"""
        # Time resolution factor
        dt = self.time_resolution
        
        # Revenue components (scaled by dt); e_bar = this step's SOC-dependent
        # mean charge energy per EV; pf = station-level price response.
        e_bar = getattr(self, '_avg_energy_mwh', self.e_bar)
        pf = getattr(self, '_station_pf',
                     np.ones(len(np.atleast_1d(ev_demand))))
        ev_charging_revenue = np.sum(
            charging_prices * e_bar * ev_demand * pf
        ) * dt
        household_load = pdn_info.get('total_household_load', 0.0)
        market_price = pdn_info.get('market_price', 0.0)
        household_revenue = household_load * market_price * dt
        total_revenue = ev_charging_revenue + household_revenue
        
        # Cost components (scaled by dt)
        local_gen_cost = pdn_info.get('generation_cost', 0.0) * dt
        grid_purchase_cost = pdn_info.get('grid_purchase_cost', 0.0) * dt
        _, total_congestion = self.traffic_network.get_congestion_costs()
        if self.congestion_cap is not None:
            total_congestion = min(float(total_congestion), self.congestion_cap)
        congestion_cost = self.mu * total_congestion * dt
        carbon_emission_energy = pdn_info.get('carbon_emission', 0.0)
        carbon_emission_gv = self.traffic_network.get_gv_carbon_emission()
        carbon_emission = carbon_emission_energy + carbon_emission_gv
        carbon_cost = carbon_emission * self.carbon_price * dt
        voltage_violation = pdn_info.get('voltage_violation', 0.0)

        # --- Operator-split PROFIT objectives (IPSO/ITSO) ---
        total_travel_time = tn_info.get('total_travel_time', 0.0)
        if self.travel_time_cap is not None:
            total_travel_time = min(float(total_travel_time), self.travel_time_cap)
        travel_cost = self.value_of_time * total_travel_time * dt
        carbon_cost_pdn = carbon_emission_energy * self.carbon_price * dt
        carbon_cost_tn = carbon_emission_gv * self.carbon_price * dt
        toll_revenue = float(tn_info.get('toll_revenue', 0.0))  # already $/step
        r_pdn = total_revenue - local_gen_cost - grid_purchase_cost - carbon_cost_pdn - voltage_violation
        r_tn = toll_revenue - travel_cost - carbon_cost_tn
        social_welfare = r_pdn + r_tn

        # --- Power loss (PrivCPM PDO cost) ---
        power_loss_pu = pdn_info.get('power_loss', 0.0)
        base_mva = self.config.get('system', {}).get('base_mva', 10.0)
        power_loss_mw = power_loss_pu * base_mva
        power_loss_cost = self.power_loss_price * power_loss_mw * dt

        return {
            # Revenue breakdown (per time step)
            'ev_charging_revenue': ev_charging_revenue,
            'charging_revenue': total_revenue,
            'household_revenue': household_revenue,
            'total_revenue': total_revenue,
            'toll_revenue': toll_revenue,
            
            # Cost breakdown (per time step)
            'local_gen_cost': local_gen_cost,
            'grid_purchase_cost': grid_purchase_cost,
            'total_gen_cost': local_gen_cost + grid_purchase_cost,
            'congestion_cost': congestion_cost,
            'carbon_cost': carbon_cost,
            'voltage_violation': voltage_violation,
            'travel_cost': travel_cost,
            'power_loss_mw': power_loss_mw * dt,
            'power_loss_cost': power_loss_cost,

            # Operator-split objectives (IPSO / ITSO)
            'total_travel_time': total_travel_time,
            'r_pdn': r_pdn,
            'r_tn': r_tn,
            'social_welfare': social_welfare,
            # Transfer payments (operator income, NOT social value) vs real cost.
            # transfer_revenue = money moving between parties (no value created).
            # real_social_cost = actual resource consumption / externalities.
            'transfer_revenue': total_revenue + toll_revenue,
            'real_social_cost': (local_gen_cost + grid_purchase_cost + travel_cost
                                 + power_loss_cost + carbon_cost + congestion_cost
                                 + voltage_violation
                                 + pdn_info.get('branch_violation', 0.0)),

            # Additional info
            'carbon_emission': carbon_emission * dt,
            'carbon_emission_energy': carbon_emission_energy * dt,
            'carbon_emission_gv': carbon_emission_gv * dt,
            'grid_purchase': pdn_info.get('grid_purchase', 0.0),
            'household_load': household_load,
            'market_price': market_price,
            'avg_voltage': pdn_info.get('avg_voltage', 1.0),
            'min_voltage': pdn_info.get('min_voltage', 1.0),
            'max_voltage': pdn_info.get('max_voltage', 1.0),
            # True (unclipped) worst-case voltage; min_voltage is clipped to v_min.
            'min_voltage_raw': pdn_info.get('min_voltage_raw', 1.0),
            'branch_violation': pdn_info.get('branch_violation', 0.0),
            'max_branch_p_flow': pdn_info.get('max_branch_p_flow', 0.0),
        }
    
    def get_pdn_observation_dim(self) -> int:
        """Get power grid observation dimension"""
        return self.power_grid.get_observation_dim()
    
    def get_tn_observation_dim(self) -> int:
        """Get traffic network observation dimension"""
        return self.traffic_network.get_observation_dim()
    
    def get_pdn_action_dim(self) -> int:
        """Get power grid action dimension (number of FCS)"""
        return self.power_grid.get_action_dim()
    
    def get_tn_action_dim(self) -> int:
        """Get traffic network action dimension (number of toll links)"""
        return self.traffic_network.get_action_dim()
    
    def get_observation_spaces(self) -> Tuple[int, int]:
        """Get observation dimensions for both agents"""
        return self.get_pdn_observation_dim(), self.get_tn_observation_dim()
    
    def get_action_spaces(self) -> Tuple[int, int]:
        """Get action dimensions for both agents"""
        return self.get_pdn_action_dim(), self.get_tn_action_dim()
