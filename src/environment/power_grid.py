"""
Power Grid Environment
Implements the power distribution network using Pandapower.
Uses linearized DistFlow model for power flow computation.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

try:
    import pandapower as pp
    PANDAPOWER_AVAILABLE = True
except ImportError:
    PANDAPOWER_AVAILABLE = False
    print("Warning: pandapower not available. Using simplified power flow.")

from ..utils.data_loader import DataLoader, SystemConfig


@dataclass
class BranchFlowResult:
    """Branch power flow results"""
    from_node: np.ndarray  # Branch from node indices
    to_node: np.ndarray    # Branch to node indices
    p_flow: np.ndarray     # Active power flow P^l_{ij} (MW)
    q_flow: np.ndarray     # Reactive power flow Q^l_{ij} (MVar)
    i_mag: np.ndarray      # Current magnitude (kA)
    p_loss: np.ndarray     # Active power loss on each branch (MW)
    num_branches: int = 0
    
    def __post_init__(self):
        self.num_branches = len(self.from_node)


@dataclass
class PowerFlowState:
    """Current power flow state"""
    voltage: np.ndarray  # Node voltages (per-unit, clipped to [v_min, v_max] for storage)
    p_gen: np.ndarray  # Generator active power (per-unit)
    q_gen: np.ndarray  # Generator reactive power (per-unit)
    p_load: np.ndarray  # Node active power load (per-unit)
    q_load: np.ndarray  # Node reactive power load (per-unit)
    p_loss: float  # Total active power loss (per-unit)
    gen_cost: float  # Total generation cost ($)
    # New fields for main grid purchase
    p_grid_purchase: float = 0.0  # Power purchased from main grid (MW)
    grid_purchase_cost: float = 0.0  # Cost of grid purchase ($)
    grid_carbon_emission: float = 0.0  # Carbon emission from grid purchase (ton)
    voltage_violation: float = 0.0  # Voltage violation penalty
    # Branch flow results (new)
    branch_flow: Optional['BranchFlowResult'] = None  # Branch power flow results
    branch_violation: float = 0.0  # Branch flow constraint violation
    voltage_raw: Optional[np.ndarray] = None  # Unclipped voltages (true violation accounting)


class PowerGrid:
    """
    Power Grid Environment using Pandapower.
    
    Implements:
    - Network construction from data
    - Linearized DistFlow power flow
    - Economic dispatch
    - Coupling with traffic network (EV charging load)
    """
    
    def __init__(self, data_loader: DataLoader, config: Optional[dict] = None):
        """
        Initialize power grid environment.
        
        Args:
            data_loader: Loaded data from DataLoader
            config: Configuration dictionary
        """
        self.data_loader = data_loader
        self.config = config or {}
        self.system_config = data_loader.config
        
        # Load configuration
        self._load_config()
        
        # Node mapping (initialize before building network)
        branch_data = data_loader.branch_data
        all_nodes = set(branch_data.from_node) | set(branch_data.to_node)
        node_list = sorted(list(all_nodes))
        self.node_to_idx = {node: idx for idx, node in enumerate(node_list)}
        self.idx_to_node = {idx: node for node, idx in self.node_to_idx.items()}
        self.num_nodes = len(node_list)
        
        # Build Pandapower network
        self.net = self._build_network()
        
        # Build radial network tree structure for DistFlow
        self._build_network_tree()
        
        # Uncertainty factors (must initialize BEFORE reset())
        self.current_weather_factor = 1.0
        self.current_load_multipliers = None
        
        # State tracking
        self.current_state: Optional[PowerFlowState] = None
        self.current_charging_prices = None
        self.current_time_step = 0
        
        # Generator info
        self.num_generators = data_loader.generator_data.num_generators
        self.gen_nodes = data_loader.generator_data.node.copy()
        
        # FCS info
        self.fcs_pdn_nodes = data_loader.get_fcs_pdn_nodes()
        self.num_fcs = len(self.fcs_pdn_nodes)
        # Per-FCS EV charging load (MW), refreshed each step; used for the
        # station observation block and the corrected aggregate p_ev.
        self.current_ev_loads_mw = np.zeros(self.num_fcs, dtype=np.float64)
        
        # Initialize
        self.reset()
    
    def _load_config(self) -> None:
        """Load configuration parameters"""
        env_config = self.config.get('environment', {})
        reward_config = self.config.get('reward', {})
        power_grid_config = self.config.get('power_grid', {})
        
        # Coupling constant: MWh per vehicle
        self.coupling_constant = env_config.get('coupling_constant', 0.05)
        
        # Base price for charging
        self.base_price = self.config.get('system', {}).get('base_price', 150.0)

        # Per-station observation block (for the hierarchical PDN actor). When
        # enabled, get_observation appends [EV_load, voltage, price_offset,
        # (voltage_margin), (queue)] per FCS after the 5 aggregate features.
        # Queue (from coupled_env via current_station_queues) makes the
        # observation Markov w.r.t. the queue dynamics — without it the agent
        # cannot see the backlog that its past actions created, and RL fails
        # to learn (all SAC variants scored below the zero-action baseline).
        self.station_observations = bool(
            power_grid_config.get('station_observations', False)
        )
        self.station_feature_dim = int(
            power_grid_config.get('station_feature_dim', 3)
        )
        # Per-station queue (vehicles) written by coupled_env each step.
        self.current_station_queues = None
        # Deprecated: the aggregate observation now always uses the correct EV
        # load (get_observation reads current_ev_loads_mw directly). Kept for
        # config-file compatibility; has no effect.
        self.correct_aggregate_observation = bool(
            power_grid_config.get('correct_aggregate_observation', False)
        )
        
        # Emission factors for local generators
        self.emission_quad = reward_config.get('emission_quad', 0.001689)
        self.emission_linear = reward_config.get('emission_linear', 0.897)
        
        # PV nodes
        self.pv_nodes = power_grid_config.get('pv_nodes', [9, 12])

        # Scenario (EventEngine) per-step modifiers: branch derating (branch
        # index -> thermal capacity factor), PV drop (source index -> remaining
        # factor), load spike (PDN bus id -> multiplier).  Neutral == empty
        # dict == base limits / base generation / base load.  Set every step
        # by set_scenario_modifiers and cleared on reset so a non-scenario
        # episode can never inherit another episode's events.
        self._branch_derate: dict = {}
        self._pv_drop_factors: dict = {}
        self._load_spike_factors: dict = {}

        # Residential load scaling. The household data (~10 MW) far exceeds the
        # IEEE-33 design load (~3.7 MW); with standard impedances this collapses
        # voltage to ~0.7 pu. Scaling load down to the network's design level
        # keeps voltage in a realistic, stressable range ([0.90, 1.0]).
        self.load_scale = float(power_grid_config.get('load_scale', 1.0))

        # DG dispatch cap as a fraction of total active demand. With full merit-
        # order dispatch the DG capacity (>demand) absorbs the entire load and
        # the slack imports ~0, so EV charging never stresses the feeder and the
        # EV->voltage coupling is lost (even inverted by local DG injection).
        # Capping DG to a fraction of demand forces the main grid (slack) to
        # supply the balance, so EV charging load flows through the feeder and
        # produces a physical voltage drop.
        self.dg_fraction = float(power_grid_config.get('dg_fraction', 1.0))

        # EV charger power factor (<1): fast chargers draw reactive power,
        # Q = P * tan(acos(pf)). Precompute the factor.
        ev_pf = float(power_grid_config.get('ev_pf', 0.95))
        ev_pf = min(max(ev_pf, 0.01), 0.999)
        self.ev_q_factor = float(np.tan(np.arccos(ev_pf)))

        # Voltage limits (per-unit)
        self.v_min = 0.95
        self.v_max = 1.05
        # Penalty for voltage violations. Treated as a penalty/barrier realization of the
        # hard voltage constraint: a large coefficient makes any violation economically
        # irrational, so the agent cannot "buy" extra charging revenue by overloading the
        # grid. Configurable via reward.voltage_penalty_coef.
        self.voltage_penalty_coef = reward_config.get('voltage_penalty_coef', 1000.0)
        
        # Carbon price ($/ton)
        self.carbon_price = reward_config.get('carbon_price', 20.0)
        
        # Power flow model selection
        # Options: 
        #   "simplified" - fast, ~4% fixed loss
        #   "distflow"   - linearized DistFlow equations (default, for training)
        #   "pandapower"  - Pandapower AC power flow (Newton-Raphson, for accurate visualization)
        #   "pandapower_opf" - Pandapower OPF with branch power limits (for constraint analysis)
        self.power_flow_model = power_grid_config.get('power_flow_model', 'distflow')
        
        # Branch power limit for OPF (MW), if specified overrides default branch_p_max
        self.branch_limit_mw = power_grid_config.get('branch_limit_mw', None)
    
    def _build_network(self):
        """
        Build Pandapower network from data.
        
        Returns:
            Pandapower network object
        """
        if not PANDAPOWER_AVAILABLE:
            return None
        
        net = pp.create_empty_network()
        
        branch_data = self.data_loader.branch_data
        gen_data = self.data_loader.generator_data
        
        # Use already initialized node mappings
        node_list = sorted(list(self.node_to_idx.keys()))
        
        # Create buses
        for node in node_list:
            pp.create_bus(net, vn_kv=self.system_config.base_kv, name=f"Bus_{node}")
        
        # Create external grid (slack bus at node 0)
        slack_idx = self.node_to_idx.get(0, 0)
        pp.create_ext_grid(net, bus=slack_idx, vm_pu=1.0)
        
        # Create lines
        for i in range(branch_data.num_branches):
            from_node = branch_data.from_node[i]
            to_node = branch_data.to_node[i]
            r_pu = branch_data.r_pu[i]
            x_pu = branch_data.x_pu[i]
            
            from_idx = self.node_to_idx[from_node]
            to_idx = self.node_to_idx[to_node]
            
            # Convert per-unit impedance to ohms/km for pandapower
            # Assuming 1 km line length
            z_base = self.system_config.base_impedance
            r_ohm_per_km = r_pu * z_base
            x_ohm_per_km = x_pu * z_base
            
            pp.create_line_from_parameters(
                net, from_bus=from_idx, to_bus=to_idx,
                length_km=1.0,
                r_ohm_per_km=r_ohm_per_km,
                x_ohm_per_km=x_ohm_per_km,
                c_nf_per_km=0,  # No capacitance
                max_i_ka=1.0,  # Large enough limit
                name=f"Line_{from_node}_{to_node}"
            )
        
        # Create generators
        for i in range(gen_data.num_generators):
            node = gen_data.node[i]
            p_max_mw = gen_data.p_max[i] * self.system_config.base_mva
            
            if node in self.node_to_idx:
                bus_idx = self.node_to_idx[node]
                pp.create_gen(
                    net, bus=bus_idx,
                    p_mw=p_max_mw * 0.5,  # Initial 50% output
                    min_p_mw=gen_data.p_min[i] * self.system_config.base_mva,
                    max_p_mw=p_max_mw,
                    min_q_mvar=gen_data.q_min[i] * self.system_config.base_mva,
                    max_q_mvar=gen_data.q_max[i] * self.system_config.base_mva,
                    name=f"Gen_{node}"
                )
        
        # Create loads (will be updated during simulation)
        for node in node_list:
            if node in self.node_to_idx:
                bus_idx = self.node_to_idx[node]
                pp.create_load(
                    net, bus=bus_idx,
                    p_mw=0.1,  # Small initial load
                    q_mvar=0.05,
                    name=f"Load_{node}"
                )
        
        return net
    
    def _build_network_tree(self) -> None:
        """
        Build radial network tree structure for DistFlow computation.
        
        Constructs:
        - Parent-child relationships for BFS/DFS traversal
        - Branch ordering from root (slack bus) to leaves
        - Downstream node sets for each branch (for power accumulation)
        """
        branch_data = self.data_loader.branch_data
        
        # Build adjacency list
        adj = {i: [] for i in range(self.num_nodes)}
        self.branch_info = {}  # (from_idx, to_idx) -> branch_idx, r, x
        
        for i in range(branch_data.num_branches):
            from_node = branch_data.from_node[i]
            to_node = branch_data.to_node[i]
            r_pu = branch_data.r_pu[i]
            x_pu = branch_data.x_pu[i]
            
            if from_node in self.node_to_idx and to_node in self.node_to_idx:
                from_idx = self.node_to_idx[from_node]
                to_idx = self.node_to_idx[to_node]
                adj[from_idx].append(to_idx)
                adj[to_idx].append(from_idx)
                self.branch_info[(from_idx, to_idx)] = (i, r_pu, x_pu)
                self.branch_info[(to_idx, from_idx)] = (i, r_pu, x_pu)
        
        # BFS from slack bus (node 0) to build tree structure
        self.slack_idx = 0
        self.parent = {self.slack_idx: None}  # node -> parent node
        self.children = {i: [] for i in range(self.num_nodes)}  # node -> list of children
        self.node_depth = {self.slack_idx: 0}  # node -> depth in tree
        self.branch_to_node = {}  # branch_idx -> (parent_idx, child_idx)
        
        visited = {self.slack_idx}
        queue = [self.slack_idx]
        self.bfs_order = [self.slack_idx]  # Nodes in BFS order (root to leaves)
        
        while queue:
            current = queue.pop(0)
            for neighbor in adj[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
                    self.bfs_order.append(neighbor)
                    
                    # Set parent-child relationship
                    self.parent[neighbor] = current
                    self.children[current].append(neighbor)
                    self.node_depth[neighbor] = self.node_depth[current] + 1
                    
                    # Map branch to directed edge (parent -> child)
                    branch_idx, _, _ = self.branch_info[(current, neighbor)]
                    self.branch_to_node[branch_idx] = (current, neighbor)
        
        # Reverse BFS order for backward sweep (leaves to root)
        self.reverse_bfs_order = list(reversed(self.bfs_order))
        
        # Compute downstream nodes for each node (including itself)
        # This is needed for accumulating power in backward sweep
        self.downstream_nodes = {i: set() for i in range(self.num_nodes)}
        
        # Process in reverse BFS order (leaves first)
        for node in self.reverse_bfs_order:
            self.downstream_nodes[node].add(node)
            for child in self.children[node]:
                self.downstream_nodes[node].update(self.downstream_nodes[child])

        # Cumulative per-unit resistance from the slack (root) to each node
        # along the radial path. The marginal voltage drop per pu-MW of load
        # injected at node n is approximately cumulative_r[n] (LinDistFlow).
        # Used by the PDN service-cap coupling (voltage headroom -> max FCS load).
        self.cumulative_r = np.zeros(self.num_nodes, dtype=np.float64)
        for node in self.bfs_order:
            parent = self.parent[node]
            if parent is not None and (parent, node) in self.branch_info:
                _, r_pu, _ = self.branch_info[(parent, node)]
                self.cumulative_r[node] = self.cumulative_r[parent] + r_pu
        
        # Branch power limits
        if self.branch_limit_mw is not None:
            self.branch_p_max = np.ones(branch_data.num_branches) * self.branch_limit_mw  # MW
            self.branch_q_max = np.ones(branch_data.num_branches) * self.branch_limit_mw  # MVar
        else:
            self.branch_p_max = np.ones(branch_data.num_branches) * 10.0  # MW (default)
            self.branch_q_max = np.ones(branch_data.num_branches) * 10.0  # MVar
        
        # Store number of branches
        self.num_branches = branch_data.num_branches
    
    def reset(self) -> np.ndarray:
        """
        Reset power grid to initial state.
        
        Returns:
            Initial observation [t, P_dg, P_res, P_ev, P_h]
        """
        self.current_time_step = 0
        # Clear all episode-coupled station state.  Without this, reset() could
        # return a station observation containing the previous day's final EV
        # load even though the initial power flow correctly used zero EV load.
        self.current_ev_loads_mw = np.zeros(self.num_fcs, dtype=np.float64)
        # Scenario events are per-step overlays; a fresh episode starts with
        # none (the initial power flow below must use base limits/generation/
        # load, plus the episode day factors set by CoupledEnvironment).
        self._branch_derate = {}
        self._pv_drop_factors = {}
        self._load_spike_factors = {}
        
        # Initialize charging prices to base price
        self.current_charging_prices = np.ones(self.num_fcs) * self.base_price
        
        # Run initial power flow
        p_loads, q_loads = self._get_residential_load(0)
        self._run_power_flow(
            ev_loads=np.zeros(self.num_fcs),
            p_loads=p_loads,
            q_loads=q_loads
        )
        
        return self.get_observation()
    
    def set_scenario_modifiers(self, mods: dict) -> None:
        """Store THIS STEP's scenario modifiers (computed by the EventEngine).

        Only the power-grid keys are consumed here (branch_derate, pv_factor,
        load_factor); traffic keys are ignored.  Called by
        CoupledEnvironment.step before the power flow so the violation report
        and the renewable/load sampling all see the same factors.
        """
        self._branch_derate = dict(mods.get('branch_derate', {}))
        self._pv_drop_factors = dict(mods.get('pv_factor', {}))
        self._load_spike_factors = dict(mods.get('load_factor', {}))

    def _branch_p_limit(self, branch_idx: int) -> float:
        """Effective branch active-power limit: base limit x scenario derating."""
        return self.branch_p_max[branch_idx] * self._branch_derate.get(branch_idx, 1.0)

    def _branch_q_limit(self, branch_idx: int) -> float:
        """Effective branch reactive-power limit: base limit x scenario derating."""
        return self.branch_q_max[branch_idx] * self._branch_derate.get(branch_idx, 1.0)

    def step(self, charging_prices: np.ndarray, ev_charging_demand: np.ndarray,
             time_step: int) -> Tuple[np.ndarray, dict]:
        """
        Execute one time step in the power grid.
        
        Args:
            charging_prices: Charging prices at each FCS ($/MWh)
            ev_charging_demand: EV charging demand at each FCS (vehicles/hour)
            time_step: Current time step (hour)
            
        Returns:
            observation: [t, P_dg, P_res, P_ev, P_h]
            info: Additional information dict
        """
        self.current_time_step = time_step
        self.current_charging_prices = charging_prices
        
        # Convert EV demand to power (MW)
        # Power = vehicles/hour * coupling_constant (MWh/vehicle)
        ev_loads_mw = ev_charging_demand * self.coupling_constant
        # Cache per-FCS EV load (MW) for the station observation block.
        self.current_ev_loads_mw = np.asarray(ev_loads_mw, dtype=np.float64)
        
        # Get residential load profile (P and Q)
        p_loads, q_loads = self._get_residential_load(time_step)
        
        # Run power flow
        self._run_power_flow(ev_loads_mw, p_loads, q_loads)
        
        # Get observation
        obs = self.get_observation()
        
        # Compute info with new fields
        local_carbon = self._compute_carbon_emission()
        grid_carbon = self.current_state.grid_carbon_emission if self.current_state else 0.0
        
        # Total household load (MW) - for computing household electricity revenue
        total_household_load = np.sum(p_loads)
        
        # Branch flow info
        branch_flow = self.current_state.branch_flow
        branch_info = {}
        if branch_flow is not None:
            branch_info = {
                'branch_p_flow': branch_flow.p_flow.copy(),  # MW
                'branch_q_flow': branch_flow.q_flow.copy(),  # MVar
                'branch_i_mag': branch_flow.i_mag.copy(),    # kA
                'branch_p_loss': branch_flow.p_loss.copy(),  # MW
                'max_branch_p_flow': np.max(np.abs(branch_flow.p_flow)),
                'max_branch_i': np.max(branch_flow.i_mag),
                'total_branch_loss': np.sum(branch_flow.p_loss),
            }
        
        info = {
            'generation_cost': self.current_state.gen_cost,
            'power_loss': self.current_state.p_loss,
            'total_ev_load': np.sum(ev_loads_mw),
            'total_household_load': total_household_load,  # NEW: for household revenue
            'total_gen': np.sum(self.current_state.p_gen),
            'total_q_gen': np.sum(self.current_state.q_gen),  # NEW: reactive power generation
            'carbon_emission': local_carbon + grid_carbon,  # Total carbon
            'local_carbon_emission': local_carbon,
            'grid_carbon_emission': grid_carbon,
            'grid_purchase': self.current_state.p_grid_purchase,
            'grid_purchase_cost': self.current_state.grid_purchase_cost,
            'voltage_violation': self.current_state.voltage_violation,
            'branch_violation': self.current_state.branch_violation,  # NEW: branch constraint violation
            'market_price': self._get_market_price(time_step),
            'avg_voltage': np.mean(self.current_state.voltage),
            'min_voltage': np.min(self.current_state.voltage),
            'max_voltage': np.max(self.current_state.voltage),
            # Unclipped voltage profile (true worst-case; `min_voltage` above is
            # clipped to v_min and therefore reports 0.95 even when violated).
            'min_voltage_raw': float(np.min(self.current_state.voltage_raw))
            if self.current_state.voltage_raw is not None else np.min(self.current_state.voltage),
            # Branch flow results
            **branch_info
        }
        
        return obs, info
    
    def _run_power_flow(self, ev_loads: np.ndarray, 
                        p_loads: np.ndarray, q_loads: np.ndarray) -> None:
        """
        Run power flow calculation.
        
        Model selection based on config 'power_grid.power_flow_model':
        - "simplified": Fast simplified model with ~4% fixed loss (original)
        - "distflow": Complete DistFlow equations with branch power flow
        
        Args:
            ev_loads: EV charging loads at FCS nodes (MW)
            p_loads: Active power loads at all nodes (MW)
            q_loads: Reactive power loads at all nodes (MVar)
        """
        if self.power_flow_model == 'simplified':
            self._simplified_power_flow_fast(ev_loads, p_loads, q_loads)
        elif self.power_flow_model == 'pandapower':
            self._pandapower_ac_power_flow(ev_loads, p_loads, q_loads)
        elif self.power_flow_model == 'pandapower_opf':
            self._pandapower_opf_power_flow(ev_loads, p_loads, q_loads)
        else:  # 'distflow' or default
            self._distflow_power_flow(ev_loads, p_loads, q_loads)
    
    def _distflow_power_flow(self, ev_loads: np.ndarray,
                             p_loads: np.ndarray, q_loads: np.ndarray) -> None:
        """
        Complete DistFlow power flow calculation.
        
        Implements the full DistFlow equations from the paper:
        
        Node Power Balance:
            P^l_{ij,t} + P^{dg}_{j,t} + P^g_t = Σ P^l_{jk,t} + P^d_{j,t}
            Q^l_{ij,t} + Q^{dg}_{j,t} = Σ Q^l_{jk,t} + Q^h_{j,t}
        
        Voltage Equation:
            V_{j,t} = V_{i,t} - (r^l_{ij} P^l_{ij,t} + x^l_{ij} Q^l_{ij,t}) / V_0
        
        Load Composition:
            P^d_{j,t} = P^h_{j,t} + P^{ch}_{j,t} - P^{dis}_{j,t} - P^r_{j,t}
        
        Args:
            ev_loads: EV charging loads at FCS nodes P^{ch} (MW)
            p_loads: Household active power loads P^h at all nodes (MW)
            q_loads: Household reactive power loads Q^h at all nodes (MVar)
        """
        gen_data = self.data_loader.generator_data
        branch_data = self.data_loader.branch_data
        
        # ===== Step 1: Compute node net demand P^d and generation =====
        
        # Get renewable generation P^r
        renewable_gen = self._get_renewable_generation()  # MW
        
        # Compute total demand P^d at each node
        # P^d_{j,t} = P^h_{j,t} + P^{ch}_{j,t} - P^{dis}_{j,t} - P^r_{j,t}
        # Note: P^{dis} (discharge) is 0 in current implementation (no storage)
        p_demand = np.zeros(self.num_nodes)  # MW
        q_demand = np.zeros(self.num_nodes)  # MVar
        
        # Add household loads P^h
        for i in range(self.num_nodes):
            p_demand[i] = p_loads[i]
            q_demand[i] = q_loads[i]
        
        # Add EV charging loads P^{ch} (and reactive draw at pf<1). Real EV
        # fast-chargers are not unity power factor; they draw Q ~= P*tan(acos(pf)).
        for fcs_idx, pdn_node in enumerate(self.fcs_pdn_nodes):
            if pdn_node in self.node_to_idx:
                node_idx = self.node_to_idx[pdn_node]
                p_demand[node_idx] += ev_loads[fcs_idx]
                q_demand[node_idx] += ev_loads[fcs_idx] * self.ev_q_factor
        
        # Subtract renewable generation P^r
        for i, pv_node in enumerate(self.pv_nodes):
            if pv_node in self.node_to_idx and i < len(renewable_gen):
                node_idx = self.node_to_idx[pv_node]
                p_demand[node_idx] -= renewable_gen[i]
        
        # Total system demand
        total_p_demand = np.sum(p_demand)
        total_q_demand = np.sum(q_demand)
        
        # ===== Step 2: Economic Dispatch for DG P^{dg} =====
        market_price = self._get_market_price(self.current_time_step)
        
        p_gen = np.zeros(self.num_generators)  # P^{dg} for each generator (MW)
        q_gen = np.zeros(self.num_generators)  # Q^{dg} for each generator (MVar)
        
        total_p = max(0.0, total_p_demand)
        # DG may supply at most dg_fraction of demand; the remainder is imported
        # from the main grid (slack) so EV charging load flows through the
        # feeder and produces a physical voltage drop.
        remaining_p_demand = self.dg_fraction * total_p
        remaining_q_demand = max(0, total_q_demand)

        # Sort generators by marginal cost
        gen_order = np.argsort(gen_data.cost_b)
        
        for i in gen_order:
            if remaining_p_demand <= 0:
                break
            
            p_max_mw = gen_data.p_max[i] * self.system_config.base_mva
            q_max_mvar = gen_data.q_max[i] * self.system_config.base_mva
            ai = gen_data.cost_a[i]
            bi = gen_data.cost_b[i]
            
            if bi >= market_price:
                continue
            
            # Economic dispatch: MC = market_price
            if ai > 0:
                p_economic_max = (market_price - bi) / (2 * ai)
            else:
                p_economic_max = p_max_mw
            
            # Apply constraints: P^{dg}_min <= P^{dg} <= P^{dg}_max
            p_gen[i] = min(remaining_p_demand, p_max_mw, p_economic_max)
            p_gen[i] = max(p_gen[i], gen_data.p_min[i] * self.system_config.base_mva)
            
            # Simple reactive power dispatch (proportional to active power)
            if p_max_mw > 0:
                q_gen[i] = min(remaining_q_demand, q_max_mvar * (p_gen[i] / p_max_mw))
            
            remaining_p_demand -= p_gen[i]
            remaining_q_demand -= q_gen[i]
        
        # Power from main grid P^g (slack bus): supplies all demand not met by DG.
        p_grid_purchase = max(0.0, total_p - float(np.sum(p_gen)))
        
        # ===== Step 3: Backward Sweep - Compute Branch Power Flow P^l, Q^l =====
        branch_p_flow = np.zeros(self.num_branches)  # P^l_{ij} (MW)
        branch_q_flow = np.zeros(self.num_branches)  # Q^l_{ij} (MVar)
        
        # Node net injection: generation - demand (MW)
        p_injection = np.zeros(self.num_nodes)
        q_injection = np.zeros(self.num_nodes)
        
        # Add DG generation P^{dg}
        for i, node in enumerate(gen_data.node):
            if node in self.node_to_idx:
                node_idx = self.node_to_idx[node]
                p_injection[node_idx] += p_gen[i]
                q_injection[node_idx] += q_gen[i]
        
        # Subtract demand P^d (already includes P^h, P^{ch}, -P^r)
        for i in range(self.num_nodes):
            p_injection[i] -= p_demand[i]
            q_injection[i] -= q_demand[i]
        
        # Add grid purchase at slack bus
        p_injection[self.slack_idx] += p_grid_purchase

        # Reactive balance at the slack: the slack bus (main grid) supplies the
        # reactive deficit so that sum(q_injection) == 0. Without this the Q
        # flows from the backward sweep are systematically biased (the DG Q
        # dispatch only partially covers reactive demand).
        q_injection[self.slack_idx] -= float(np.sum(q_injection))

        # Backward sweep: from leaves to root
        # P^l_{ij} = Σ_{k∈downstream(j)} P^d_k - Σ_{k∈downstream(j)} P^{dg}_k
        for node in self.reverse_bfs_order:
            if self.parent[node] is not None:
                parent = self.parent[node]
                
                # Find branch index
                if (parent, node) in self.branch_info:
                    branch_idx, r_pu, x_pu = self.branch_info[(parent, node)]
                    
                    # Sum power demand of all downstream nodes (including this node)
                    p_downstream = 0.0
                    q_downstream = 0.0
                    for downstream_node in self.downstream_nodes[node]:
                        p_downstream -= p_injection[downstream_node]  # Demand is positive
                        q_downstream -= q_injection[downstream_node]
                    
                    branch_p_flow[branch_idx] = p_downstream
                    branch_q_flow[branch_idx] = q_downstream
        
        # ===== Step 4: Forward Sweep - Compute Voltage =====
        # V_{j,t} = V_{i,t} - (r^l_{ij} P^l_{ij,t} + x^l_{ij} Q^l_{ij,t}) / V_0
        voltage = np.ones(self.num_nodes)  # p.u.
        V0 = 1.0  # Reference voltage
        
        # Forward sweep: from root to leaves
        for node in self.bfs_order:
            if self.parent[node] is not None:
                parent = self.parent[node]
                
                if (parent, node) in self.branch_info:
                    branch_idx, r_pu, x_pu = self.branch_info[(parent, node)]
                    
                    # Convert MW to p.u. for voltage calculation
                    P_ij_pu = branch_p_flow[branch_idx] / self.system_config.base_mva
                    Q_ij_pu = branch_q_flow[branch_idx] / self.system_config.base_mva
                    
                    # Voltage drop equation
                    voltage[node] = voltage[parent] - (r_pu * P_ij_pu + x_pu * Q_ij_pu) / V0
        
        # Store unclipped voltage for violation calculation
        voltage_raw = voltage.copy()
        
        # Apply voltage constraints: V_min <= V <= V_max
        voltage = np.clip(voltage, self.v_min, self.v_max)
        
        # ===== Step 5: Compute Branch Current and Losses =====
        branch_i_mag = np.zeros(self.num_branches)  # kA
        branch_p_loss = np.zeros(self.num_branches)  # MW
        
        for branch_idx in range(self.num_branches):
            if branch_idx in self.branch_to_node:
                parent, child = self.branch_to_node[branch_idx]
                _, r_pu, x_pu = self.branch_info[(parent, child)]
                
                # Current magnitude: I = S / V = sqrt(P^2 + Q^2) / V
                S_mag = np.sqrt(branch_p_flow[branch_idx]**2 + branch_q_flow[branch_idx]**2)
                V_node = max(voltage[child], 0.9)  # Avoid division by very small voltage
                
                # Convert to kA: I = S(MVA) / (sqrt(3) * V(kV))
                branch_i_mag[branch_idx] = S_mag / (np.sqrt(3) * self.system_config.base_kv * V_node)
                
                # Power loss: P_loss = I^2 * R = (P^2 + Q^2) / V^2 * r
                # In p.u.: P_loss_pu = (P_pu^2 + Q_pu^2) * r_pu / V^2
                P_ij_pu = branch_p_flow[branch_idx] / self.system_config.base_mva
                Q_ij_pu = branch_q_flow[branch_idx] / self.system_config.base_mva
                p_loss_pu = (P_ij_pu**2 + Q_ij_pu**2) * r_pu / (V_node**2)
                branch_p_loss[branch_idx] = p_loss_pu * self.system_config.base_mva
        
        total_p_loss = np.sum(branch_p_loss)
        
        # ===== Step 6: Compute Violations and Costs =====
        
        # Voltage violation
        voltage_violation = self._compute_voltage_violation(voltage_raw)
        
        # Branch flow constraint violation: -P^l_max <= P^l <= P^l_max
        branch_violation = 0.0
        for branch_idx in range(self.num_branches):
            p_over = max(0, abs(branch_p_flow[branch_idx]) - self._branch_p_limit(branch_idx))
            q_over = max(0, abs(branch_q_flow[branch_idx]) - self._branch_q_limit(branch_idx))
            branch_violation += (p_over**2 + q_over**2)
        branch_violation *= 100.0  # Penalty coefficient
        
        # Generation cost
        gen_cost = 0.0
        for i in range(self.num_generators):
            ai = gen_data.cost_a[i]
            bi = gen_data.cost_b[i]
            gen_cost += ai * (p_gen[i] ** 2) + bi * p_gen[i]
        
        # Grid purchase cost
        grid_purchase_cost = p_grid_purchase * market_price
        
        # Grid carbon emission
        grid_carbon_intensity = self._get_grid_carbon_intensity(self.current_time_step)
        grid_carbon_emission = p_grid_purchase * grid_carbon_intensity
        
        # ===== Step 7: Create Branch Flow Result =====
        from_nodes = np.zeros(self.num_branches, dtype=int)
        to_nodes = np.zeros(self.num_branches, dtype=int)
        for branch_idx, (parent, child) in self.branch_to_node.items():
            from_nodes[branch_idx] = self.idx_to_node[parent]
            to_nodes[branch_idx] = self.idx_to_node[child]
        
        branch_flow_result = BranchFlowResult(
            from_node=from_nodes,
            to_node=to_nodes,
            p_flow=branch_p_flow,
            q_flow=branch_q_flow,
            i_mag=branch_i_mag,
            p_loss=branch_p_loss
        )
        
        # ===== Step 8: Store State =====
        # Combine loads for backward compatibility
        all_p_loads = p_loads.copy()
        for fcs_idx, pdn_node in enumerate(self.fcs_pdn_nodes):
            if pdn_node in self.node_to_idx:
                node_idx = self.node_to_idx[pdn_node]
                if node_idx < len(all_p_loads):
                    all_p_loads[node_idx] += ev_loads[fcs_idx]
        
        self.current_state = PowerFlowState(
            voltage=voltage,
            p_gen=p_gen / self.system_config.base_mva,
            q_gen=q_gen / self.system_config.base_mva,
            p_load=all_p_loads / self.system_config.base_mva,
            q_load=q_loads / self.system_config.base_mva,
            p_loss=total_p_loss / self.system_config.base_mva,
            gen_cost=gen_cost,
            p_grid_purchase=p_grid_purchase,
            grid_purchase_cost=grid_purchase_cost,
            grid_carbon_emission=grid_carbon_emission,
            voltage_violation=voltage_violation,
            branch_flow=branch_flow_result,
            branch_violation=branch_violation,
            voltage_raw=voltage_raw
        )

    def _pandapower_ac_power_flow(self, ev_loads: np.ndarray,
                                   p_loads: np.ndarray, q_loads: np.ndarray) -> None:
        """
        Pandapower AC power flow (Newton-Raphson exact solution).
        
        Uses the same economic dispatch as DistFlow, then solves the exact AC
        power flow using Pandapower's Newton-Raphson solver. This gives accurate
        node voltages and branch power flows for visualization/analysis.
        
        Falls back to DistFlow if Pandapower is unavailable or solver fails.
        
        Args:
            ev_loads: EV charging loads at FCS nodes P^{ch} (MW)
            p_loads: Household active power loads P^h at all nodes (MW)
            q_loads: Household reactive power loads Q^h at all nodes (MVar)
        """
        if not PANDAPOWER_AVAILABLE or self.net is None:
            print("Warning: Pandapower not available, falling back to DistFlow.")
            self._distflow_power_flow(ev_loads, p_loads, q_loads)
            return
        
        gen_data = self.data_loader.generator_data
        
        # ===== Step 1: Same economic dispatch as DistFlow =====
        
        # Get renewable generation
        renewable_gen = self._get_renewable_generation()  # MW
        
        # Compute total demand P^d at each node
        p_demand = np.zeros(self.num_nodes)
        q_demand = np.zeros(self.num_nodes)
        
        for i in range(self.num_nodes):
            p_demand[i] = p_loads[i]
            q_demand[i] = q_loads[i]
        
        # Add EV charging loads
        for fcs_idx, pdn_node in enumerate(self.fcs_pdn_nodes):
            if pdn_node in self.node_to_idx:
                node_idx = self.node_to_idx[pdn_node]
                p_demand[node_idx] += ev_loads[fcs_idx]
        
        # Subtract renewable generation
        for i, pv_node in enumerate(self.pv_nodes):
            if pv_node in self.node_to_idx and i < len(renewable_gen):
                node_idx = self.node_to_idx[pv_node]
                p_demand[node_idx] -= renewable_gen[i]
        
        total_p_demand = np.sum(p_demand)
        
        # Economic dispatch (identical to DistFlow)
        market_price = self._get_market_price(self.current_time_step)
        p_gen = np.zeros(self.num_generators)
        q_gen = np.zeros(self.num_generators)
        remaining_p_demand = max(0, total_p_demand)
        
        gen_order = np.argsort(gen_data.cost_b)
        for i in gen_order:
            if remaining_p_demand <= 0:
                break
            p_max_mw = gen_data.p_max[i] * self.system_config.base_mva
            q_max_mvar = gen_data.q_max[i] * self.system_config.base_mva
            ai = gen_data.cost_a[i]
            bi = gen_data.cost_b[i]
            if bi >= market_price:
                continue
            if ai > 0:
                p_economic_max = (market_price - bi) / (2 * ai)
            else:
                p_economic_max = p_max_mw
            p_gen[i] = min(remaining_p_demand, p_max_mw, p_economic_max)
            p_gen[i] = max(p_gen[i], gen_data.p_min[i] * self.system_config.base_mva)
            if p_max_mw > 0:
                q_gen[i] = min(max(0, np.sum(q_demand)), q_max_mvar * (p_gen[i] / p_max_mw))
            remaining_p_demand -= p_gen[i]
        
        p_grid_purchase = max(0, remaining_p_demand)
        
        # ===== Step 2: Update Pandapower network =====
        
        # Clear all existing loads and recreate
        self.net.load.drop(self.net.load.index, inplace=True)
        
        # Add loads at each node (net demand = household + EV - renewable)
        node_list = sorted(list(self.node_to_idx.keys()))
        for node in node_list:
            if node in self.node_to_idx:
                bus_idx = self.node_to_idx[node]
                p_mw = p_demand[bus_idx] if bus_idx < len(p_demand) else 0.0
                q_mvar = q_demand[bus_idx] if bus_idx < len(q_demand) else 0.0
                # Only add load if it's non-zero (or very small)
                pp.create_load(self.net, bus=bus_idx, p_mw=p_mw, q_mvar=q_mvar,
                              name=f"Load_{node}")
        
        # Update generators with dispatch results
        self.net.gen.drop(self.net.gen.index, inplace=True)
        for i in range(self.num_generators):
            node = gen_data.node[i]
            if node in self.node_to_idx and p_gen[i] > 0:
                bus_idx = self.node_to_idx[node]
                pp.create_gen(self.net, bus=bus_idx,
                             p_mw=p_gen[i],
                             vm_pu=1.0,
                             name=f"Gen_{node}",
                             slack=False)
        
        # Clear and recreate sgen (static generators for renewable)
        self.net.sgen.drop(self.net.sgen.index, inplace=True)
        # Note: renewable is already subtracted from p_demand, so no sgen needed
        
        # ===== Step 3: Run AC Power Flow =====
        try:
            pp.runpp(self.net, algorithm='nr', init='flat', max_iteration=100,
                     tolerance_mva=1e-6, enforce_q_lims=False)
            
            if not self.net.converged:
                print("Warning: Pandapower AC power flow did not converge, falling back to DistFlow.")
                self._distflow_power_flow(ev_loads, p_loads, q_loads)
                return
        except Exception as e:
            print(f"Pandapower error: {e}. Falling back to DistFlow.")
            self._distflow_power_flow(ev_loads, p_loads, q_loads)
            return
        
        # ===== Step 4: Extract results from Pandapower =====
        
        # Voltage at all nodes (p.u.)
        voltage = np.ones(self.num_nodes)
        if hasattr(self.net, 'res_bus') and not self.net.res_bus.empty:
            for bus_idx in range(min(len(self.net.res_bus), self.num_nodes)):
                voltage[bus_idx] = self.net.res_bus.vm_pu.iloc[bus_idx]
        
        voltage_raw = voltage.copy()
        voltage = np.clip(voltage, self.v_min, self.v_max)
        
        # Branch power flow from Pandapower line results
        branch_p_flow = np.zeros(self.num_branches)
        branch_q_flow = np.zeros(self.num_branches)
        branch_i_mag = np.zeros(self.num_branches)
        branch_p_loss = np.zeros(self.num_branches)
        
        if hasattr(self.net, 'res_line') and not self.net.res_line.empty:
            for line_idx in range(min(len(self.net.res_line), self.num_branches)):
                # p_from_mw: power flowing into the line from "from" bus
                branch_p_flow[line_idx] = self.net.res_line.p_from_mw.iloc[line_idx]
                branch_q_flow[line_idx] = self.net.res_line.q_from_mvar.iloc[line_idx]
                branch_i_mag[line_idx] = self.net.res_line.i_ka.iloc[line_idx]
                branch_p_loss[line_idx] = self.net.res_line.pl_mw.iloc[line_idx]
        
        total_p_loss = np.sum(branch_p_loss)
        
        # ===== Step 5: Compute costs and violations =====
        voltage_violation = self._compute_voltage_violation(voltage_raw)
        
        # Branch violation
        branch_violation = 0.0
        for branch_idx in range(self.num_branches):
            p_over = max(0, abs(branch_p_flow[branch_idx]) - self._branch_p_limit(branch_idx))
            q_over = max(0, abs(branch_q_flow[branch_idx]) - self._branch_q_limit(branch_idx))
            branch_violation += (p_over**2 + q_over**2)
        branch_violation *= 100.0
        
        # Generation cost
        gen_cost = 0.0
        for i in range(self.num_generators):
            ai = gen_data.cost_a[i]
            bi = gen_data.cost_b[i]
            gen_cost += ai * (p_gen[i] ** 2) + bi * p_gen[i]
        
        grid_purchase_cost = p_grid_purchase * market_price
        grid_carbon_intensity = self._get_grid_carbon_intensity(self.current_time_step)
        grid_carbon_emission = p_grid_purchase * grid_carbon_intensity
        
        # ===== Step 6: Create Branch Flow Result =====
        from_nodes = np.zeros(self.num_branches, dtype=int)
        to_nodes = np.zeros(self.num_branches, dtype=int)
        for branch_idx, (parent, child) in self.branch_to_node.items():
            from_nodes[branch_idx] = self.idx_to_node[parent]
            to_nodes[branch_idx] = self.idx_to_node[child]
        
        branch_flow_result = BranchFlowResult(
            from_node=from_nodes,
            to_node=to_nodes,
            p_flow=branch_p_flow,
            q_flow=branch_q_flow,
            i_mag=branch_i_mag,
            p_loss=branch_p_loss
        )
        
        # ===== Step 7: Store State =====
        all_p_loads = p_loads.copy()
        for fcs_idx, pdn_node in enumerate(self.fcs_pdn_nodes):
            if pdn_node in self.node_to_idx:
                node_idx = self.node_to_idx[pdn_node]
                if node_idx < len(all_p_loads):
                    all_p_loads[node_idx] += ev_loads[fcs_idx]
        
        self.current_state = PowerFlowState(
            voltage=voltage,
            p_gen=p_gen / self.system_config.base_mva,
            q_gen=q_gen / self.system_config.base_mva,
            p_load=all_p_loads / self.system_config.base_mva,
            q_load=q_loads / self.system_config.base_mva,
            p_loss=total_p_loss / self.system_config.base_mva,
            gen_cost=gen_cost,
            p_grid_purchase=p_grid_purchase,
            grid_purchase_cost=grid_purchase_cost,
            grid_carbon_emission=grid_carbon_emission,
            voltage_violation=voltage_violation,
            branch_flow=branch_flow_result,
            branch_violation=branch_violation
        )
    
    def _pandapower_opf_power_flow(self, ev_loads: np.ndarray,
                                    p_loads: np.ndarray, q_loads: np.ndarray) -> None:
        """
        Pandapower Optimal Power Flow with branch power constraints.
        
        Uses pp.runopp() to solve OPF with:
        - Branch thermal limits (max power flow per branch)
        - Voltage constraints (0.95 - 1.05 p.u.)
        - Generator cost functions (quadratic: ai*P^2 + bi*P)
        - Grid purchase cost (market price)
        
        The OPF optimizer determines the optimal dispatch while respecting
        all constraints, instead of using manual economic dispatch.
        
        Falls back to Pandapower AC power flow if OPF fails.
        
        Args:
            ev_loads: EV charging loads at FCS nodes P^{ch} (MW)
            p_loads: Household active power loads P^h at all nodes (MW)
            q_loads: Household reactive power loads Q^h at all nodes (MVar)
        """
        if not PANDAPOWER_AVAILABLE or self.net is None:
            print("Warning: Pandapower not available, falling back to DistFlow.")
            self._distflow_power_flow(ev_loads, p_loads, q_loads)
            return
        
        gen_data = self.data_loader.generator_data
        
        # ===== Step 1: Compute node demands =====
        renewable_gen = self._get_renewable_generation()  # MW
        
        p_demand = np.zeros(self.num_nodes)
        q_demand = np.zeros(self.num_nodes)
        
        for i in range(self.num_nodes):
            p_demand[i] = p_loads[i]
            q_demand[i] = q_loads[i]
        
        # Add EV charging loads
        for fcs_idx, pdn_node in enumerate(self.fcs_pdn_nodes):
            if pdn_node in self.node_to_idx:
                node_idx = self.node_to_idx[pdn_node]
                p_demand[node_idx] += ev_loads[fcs_idx]
        
        # Subtract renewable generation
        for i, pv_node in enumerate(self.pv_nodes):
            if pv_node in self.node_to_idx and i < len(renewable_gen):
                node_idx = self.node_to_idx[pv_node]
                p_demand[node_idx] -= renewable_gen[i]
        
        # ===== Step 2: Rebuild Pandapower network for OPF =====
        # Create a fresh network each time for OPF to avoid stale cost data
        import copy
        net = copy.deepcopy(self.net)
        
        # Clear loads and recreate
        net.load.drop(net.load.index, inplace=True)
        node_list = sorted(list(self.node_to_idx.keys()))
        for node in node_list:
            if node in self.node_to_idx:
                bus_idx = self.node_to_idx[node]
                p_mw = p_demand[bus_idx] if bus_idx < len(p_demand) else 0.0
                q_mvar = q_demand[bus_idx] if bus_idx < len(q_demand) else 0.0
                pp.create_load(net, bus=bus_idx, p_mw=max(0, p_mw), q_mvar=max(0, q_mvar),
                              name=f"Load_{node}")
        
        # Clear generators and recreate with controllable=True
        net.gen.drop(net.gen.index, inplace=True)
        for i in range(self.num_generators):
            node = gen_data.node[i]
            if node in self.node_to_idx:
                bus_idx = self.node_to_idx[node]
                p_max_mw = gen_data.p_max[i] * self.system_config.base_mva
                p_min_mw = gen_data.p_min[i] * self.system_config.base_mva
                q_max_mvar = gen_data.q_max[i] * self.system_config.base_mva
                
                gen_idx = pp.create_gen(
                    net, bus=bus_idx,
                    p_mw=p_max_mw * 0.5,  # Initial guess
                    min_p_mw=p_min_mw,
                    max_p_mw=p_max_mw,
                    min_q_mvar=0.0,
                    max_q_mvar=q_max_mvar,
                    vm_pu=1.0,
                    controllable=True,
                    name=f"Gen_{node}"
                )
                
                # Add generator cost function: C(P) = ai * P^2 + bi * P
                ai = gen_data.cost_a[i]
                bi = gen_data.cost_b[i]
                pp.create_poly_cost(net, element=gen_idx, et='gen',
                                   cp2_eur_per_mw2=ai, cp1_eur_per_mw=bi, cp0_eur=0.0)
        
        # Add cost for external grid (market price)
        market_price = self._get_market_price(self.current_time_step)
        ext_grid_idx = net.ext_grid.index[0]
        pp.create_poly_cost(net, element=ext_grid_idx, et='ext_grid',
                           cp2_eur_per_mw2=0.0, cp1_eur_per_mw=market_price, cp0_eur=0.0)
        
        # Set ext_grid constraints
        net.ext_grid['min_p_mw'] = -999.0  # Can absorb excess generation
        net.ext_grid['max_p_mw'] = 999.0   # Can supply large amounts
        net.ext_grid['min_q_mvar'] = -999.0
        net.ext_grid['max_q_mvar'] = 999.0
        
        # Set bus voltage constraints for OPF
        net.bus['min_vm_pu'] = self.v_min  # 0.95 p.u.
        net.bus['max_vm_pu'] = self.v_max  # 1.05 p.u.
        
        # Set branch thermal limits
        branch_limit = self.branch_limit_mw if self.branch_limit_mw else 10.0
        max_i_ka = branch_limit / (np.sqrt(3) * self.system_config.base_kv)
        net.line['max_i_ka'] = max_i_ka
        
        # ===== Step 3: Run OPF =====
        try:
            pp.runopp(net, verbose=False, delta=1e-10,
                      OPF_VIOLATION=1e-1, PDIPM_MAX_IT=150)
            
            if not net.converged:
                print("Warning: OPF did not converge, falling back to Pandapower AC power flow.")
                self._pandapower_ac_power_flow(ev_loads, p_loads, q_loads)
                return
        except Exception as e:
            print(f"OPF error: {e}. Falling back to Pandapower AC power flow.")
            self._pandapower_ac_power_flow(ev_loads, p_loads, q_loads)
            return
        
        # ===== Step 4: Extract results =====
        
        # Voltage at all nodes (p.u.)
        voltage = np.ones(self.num_nodes)
        if hasattr(net, 'res_bus') and not net.res_bus.empty:
            for bus_idx in range(min(len(net.res_bus), self.num_nodes)):
                voltage[bus_idx] = net.res_bus.vm_pu.iloc[bus_idx]
        
        voltage_raw = voltage.copy()
        voltage = np.clip(voltage, self.v_min, self.v_max)
        
        # Branch power flow
        branch_p_flow = np.zeros(self.num_branches)
        branch_q_flow = np.zeros(self.num_branches)
        branch_i_mag = np.zeros(self.num_branches)
        branch_p_loss = np.zeros(self.num_branches)
        
        if hasattr(net, 'res_line') and not net.res_line.empty:
            for line_idx in range(min(len(net.res_line), self.num_branches)):
                branch_p_flow[line_idx] = net.res_line.p_from_mw.iloc[line_idx]
                branch_q_flow[line_idx] = net.res_line.q_from_mvar.iloc[line_idx]
                branch_i_mag[line_idx] = net.res_line.i_ka.iloc[line_idx]
                branch_p_loss[line_idx] = net.res_line.pl_mw.iloc[line_idx]
        
        total_p_loss = np.sum(branch_p_loss)
        
        # Generator dispatch from OPF results
        p_gen = np.zeros(self.num_generators)
        q_gen = np.zeros(self.num_generators)
        if hasattr(net, 'res_gen') and not net.res_gen.empty:
            for i in range(min(len(net.res_gen), self.num_generators)):
                p_gen[i] = net.res_gen.p_mw.iloc[i]
                q_gen[i] = net.res_gen.q_mvar.iloc[i]
        
        # Grid purchase from ext_grid results
        p_grid_purchase = 0.0
        if hasattr(net, 'res_ext_grid') and not net.res_ext_grid.empty:
            p_grid_purchase = max(0, net.res_ext_grid.p_mw.iloc[0])
        
        # ===== Step 5: Compute costs and violations =====
        voltage_violation = self._compute_voltage_violation(voltage_raw)
        
        branch_violation = 0.0
        for branch_idx in range(self.num_branches):
            p_over = max(0, abs(branch_p_flow[branch_idx]) - self._branch_p_limit(branch_idx))
            q_over = max(0, abs(branch_q_flow[branch_idx]) - self._branch_q_limit(branch_idx))
            branch_violation += (p_over**2 + q_over**2)
        branch_violation *= 100.0
        
        # Generation cost from OPF
        gen_cost = 0.0
        for i in range(self.num_generators):
            ai = gen_data.cost_a[i]
            bi = gen_data.cost_b[i]
            gen_cost += ai * (p_gen[i] ** 2) + bi * p_gen[i]
        
        grid_purchase_cost = p_grid_purchase * market_price
        grid_carbon_intensity = self._get_grid_carbon_intensity(self.current_time_step)
        grid_carbon_emission = p_grid_purchase * grid_carbon_intensity
        
        # ===== Step 6: Create Branch Flow Result =====
        from_nodes = np.zeros(self.num_branches, dtype=int)
        to_nodes = np.zeros(self.num_branches, dtype=int)
        for branch_idx, (parent, child) in self.branch_to_node.items():
            from_nodes[branch_idx] = self.idx_to_node[parent]
            to_nodes[branch_idx] = self.idx_to_node[child]
        
        branch_flow_result = BranchFlowResult(
            from_node=from_nodes,
            to_node=to_nodes,
            p_flow=branch_p_flow,
            q_flow=branch_q_flow,
            i_mag=branch_i_mag,
            p_loss=branch_p_loss
        )
        
        # ===== Step 7: Store State =====
        all_p_loads = p_loads.copy()
        for fcs_idx, pdn_node in enumerate(self.fcs_pdn_nodes):
            if pdn_node in self.node_to_idx:
                node_idx = self.node_to_idx[pdn_node]
                if node_idx < len(all_p_loads):
                    all_p_loads[node_idx] += ev_loads[fcs_idx]
        
        self.current_state = PowerFlowState(
            voltage=voltage,
            p_gen=p_gen / self.system_config.base_mva,
            q_gen=q_gen / self.system_config.base_mva,
            p_load=all_p_loads / self.system_config.base_mva,
            q_load=q_loads / self.system_config.base_mva,
            p_loss=total_p_loss / self.system_config.base_mva,
            gen_cost=gen_cost,
            p_grid_purchase=p_grid_purchase,
            grid_purchase_cost=grid_purchase_cost,
            grid_carbon_emission=grid_carbon_emission,
            voltage_violation=voltage_violation,
            branch_flow=branch_flow_result,
            branch_violation=branch_violation
        )
    
    def _simplified_power_flow_fast(self, ev_loads: np.ndarray,
                                    p_loads: np.ndarray, q_loads: np.ndarray) -> None:
        """
        Fast simplified power flow model (original implementation).
        
        Uses simplified voltage calculation and fixed 4% power loss.
        Faster but less accurate than complete DistFlow model.
        No branch power flow results available.
        
        Args:
            ev_loads: EV charging loads at FCS nodes (MW)
            p_loads: Active power loads at all nodes (MW)
            q_loads: Reactive power loads at all nodes (MVar)
        """
        gen_data = self.data_loader.generator_data
        branch_data = self.data_loader.branch_data
        
        # Total loads
        total_ev_load = np.sum(ev_loads)
        total_p_load = np.sum(p_loads) + total_ev_load
        total_q_load = np.sum(q_loads)
        
        # Get renewable generation
        renewable_gen = self._get_renewable_generation()
        total_renewable = np.sum(renewable_gen)
        
        # Required generation = total load - renewable
        required_gen = max(0, total_p_load - total_renewable)
        
        # Get market price for economic dispatch comparison
        market_price = self._get_market_price(self.current_time_step)
        
        # Economic Dispatch
        p_gen = np.zeros(self.num_generators)
        remaining_demand = required_gen
        
        # Sort generators by initial marginal cost (bi) - cheapest first
        gen_order = np.argsort(gen_data.cost_b)
        
        for i in gen_order:
            if remaining_demand <= 0:
                break
                
            p_max_mw = gen_data.p_max[i] * self.system_config.base_mva
            ai = gen_data.cost_a[i]
            bi = gen_data.cost_b[i]
            
            if bi >= market_price:
                continue
            
            # Maximum economic generation (where MC = market_price)
            if ai > 0:
                p_economic_max = (market_price - bi) / (2 * ai)
            else:
                p_economic_max = p_max_mw
            
            p_gen[i] = min(remaining_demand, p_max_mw, p_economic_max)
            p_gen[i] = max(p_gen[i], 0)
            remaining_demand -= p_gen[i]
        
        # Power from main grid (slack bus)
        p_grid_purchase = max(0, remaining_demand)
        
        # Compute generation cost
        gen_cost = 0.0
        for i in range(self.num_generators):
            ai = gen_data.cost_a[i]
            bi = gen_data.cost_b[i]
            gen_cost += ai * (p_gen[i] ** 2) + bi * p_gen[i]
        
        # Grid purchase cost and carbon
        grid_purchase_cost = p_grid_purchase * market_price
        grid_carbon_intensity = self._get_grid_carbon_intensity(self.current_time_step)
        grid_carbon_emission = p_grid_purchase * grid_carbon_intensity
        
        # Simplified voltage calculation (approximate)
        voltage = self._compute_simplified_voltage(p_loads, q_loads, ev_loads, p_gen, renewable_gen)
        
        # Voltage violation penalty
        voltage_violation = self._compute_voltage_violation(voltage)
        
        # Fixed power loss estimate (4% of total load)
        p_loss = 0.04 * total_p_load
        
        # Combine loads for state
        all_p_loads = p_loads.copy()
        for fcs_idx, pdn_node in enumerate(self.fcs_pdn_nodes):
            if pdn_node in self.node_to_idx:
                node_idx = self.node_to_idx[pdn_node]
                if node_idx < len(all_p_loads):
                    all_p_loads[node_idx] += ev_loads[fcs_idx]
        
        # Store state (no branch flow results in simplified model)
        self.current_state = PowerFlowState(
            voltage=voltage,
            p_gen=p_gen / self.system_config.base_mva,
            q_gen=np.zeros(self.num_generators),
            p_load=all_p_loads / self.system_config.base_mva,
            q_load=q_loads / self.system_config.base_mva,
            p_loss=p_loss / self.system_config.base_mva,
            gen_cost=gen_cost,
            p_grid_purchase=p_grid_purchase,
            grid_purchase_cost=grid_purchase_cost,
            grid_carbon_emission=grid_carbon_emission,
            voltage_violation=voltage_violation,
            branch_flow=None,  # No branch flow in simplified model
            branch_violation=0.0
        )
    
    def _compute_simplified_voltage(self, p_loads: np.ndarray, q_loads: np.ndarray,
                                    ev_loads: np.ndarray, p_gen: np.ndarray,
                                    renewable_gen: np.ndarray) -> np.ndarray:
        """
        Simplified voltage calculation using single-node injection approximation.
        
        V_j = V_i - (r_ij * P_j + x_ij * Q_j) / V_0
        
        Note: This uses only the local node injection, not accumulated downstream power.
        """
        branch_data = self.data_loader.branch_data
        gen_data = self.data_loader.generator_data
        
        # Initialize voltage at 1.0 p.u.
        voltage = np.ones(self.num_nodes)
        V0 = 1.0
        
        # Build adjacency for BFS traversal
        adj = {i: [] for i in range(self.num_nodes)}
        branch_params = {}
        
        for i in range(branch_data.num_branches):
            from_node = branch_data.from_node[i]
            to_node = branch_data.to_node[i]
            r_pu = branch_data.r_pu[i]
            x_pu = branch_data.x_pu[i]
            
            if from_node in self.node_to_idx and to_node in self.node_to_idx:
                from_idx = self.node_to_idx[from_node]
                to_idx = self.node_to_idx[to_node]
                adj[from_idx].append(to_idx)
                adj[to_idx].append(from_idx)
                branch_params[(from_idx, to_idx)] = (r_pu, x_pu)
                branch_params[(to_idx, from_idx)] = (r_pu, x_pu)
        
        # Net injection at each node (generation - load) in p.u.
        p_injection = np.zeros(self.num_nodes)
        q_injection = np.zeros(self.num_nodes)
        
        # Add loads (negative injection)
        for i in range(self.num_nodes):
            p_injection[i] -= p_loads[i] / self.system_config.base_mva
            q_injection[i] -= q_loads[i] / self.system_config.base_mva
        
        # Add EV loads
        for fcs_idx, pdn_node in enumerate(self.fcs_pdn_nodes):
            if pdn_node in self.node_to_idx:
                node_idx = self.node_to_idx[pdn_node]
                p_injection[node_idx] -= ev_loads[fcs_idx] / self.system_config.base_mva
        
        # Add generator outputs
        for i, node in enumerate(gen_data.node):
            if node in self.node_to_idx:
                node_idx = self.node_to_idx[node]
                p_injection[node_idx] += p_gen[i] / self.system_config.base_mva
        
        # Add renewable generation
        for i, pv_node in enumerate(self.pv_nodes):
            if pv_node in self.node_to_idx and i < len(renewable_gen):
                node_idx = self.node_to_idx[pv_node]
                p_injection[node_idx] += renewable_gen[i] / self.system_config.base_mva
        
        # BFS from slack bus to compute voltages
        slack_idx = 0
        visited = {slack_idx}
        queue = [slack_idx]
        
        while queue:
            current = queue.pop(0)
            for neighbor in adj[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
                    
                    if (current, neighbor) in branch_params:
                        r_pu, x_pu = branch_params[(current, neighbor)]
                        
                        # Approximate: use only downstream node injection
                        P_ij = -p_injection[neighbor]
                        Q_ij = -q_injection[neighbor]
                        
                        voltage[neighbor] = voltage[current] - (r_pu * P_ij + x_pu * Q_ij) / V0
        
        # Apply voltage constraints
        voltage = np.clip(voltage, self.v_min, self.v_max)
        
        return voltage
    
    def _compute_voltage_violation(self, voltage: np.ndarray) -> float:
        """Compute total voltage violation penalty"""
        violation = 0.0
        for v in voltage:
            if v < self.v_min:
                violation += (self.v_min - v) ** 2
            elif v > self.v_max:
                violation += (v - self.v_max) ** 2
        return violation * self.voltage_penalty_coef
    
    def _extract_power_flow_results(self, ev_loads: np.ndarray,
                                    residential_loads: np.ndarray) -> None:
        """Extract results from Pandapower network"""
        gen_data = self.data_loader.generator_data
        
        # Voltage
        voltage = self.net.res_bus.vm_pu.values if hasattr(self.net, 'res_bus') else np.ones(self.num_nodes)
        
        # Apply hard constraint: clip voltage to [v_min, v_max]
        voltage = np.clip(voltage, self.v_min, self.v_max)
        
        # Generator power
        if hasattr(self.net, 'res_gen') and not self.net.res_gen.empty:
            p_gen = self.net.res_gen.p_mw.values
            q_gen = self.net.res_gen.q_mvar.values if 'q_mvar' in self.net.res_gen.columns else np.zeros(len(p_gen))
        else:
            p_gen = np.zeros(self.num_generators)
            q_gen = np.zeros(self.num_generators)
        
        # Power loss
        if hasattr(self.net, 'res_line') and not self.net.res_line.empty:
            p_loss = np.sum(self.net.res_line.pl_mw.values) if 'pl_mw' in self.net.res_line.columns else 0.0
        else:
            p_loss = 0.0
        
        # Generation cost: C(P) = ai * P^2 + bi * P
        # cost_a = ai (quadratic), cost_b = bi (linear)
        gen_cost = 0.0
        for i in range(min(len(p_gen), self.num_generators)):
            ai = gen_data.cost_a[i]  # Quadratic coefficient ($/MW^2)
            bi = gen_data.cost_b[i]  # Linear coefficient ($/MW)
            gen_cost += ai * (p_gen[i] ** 2) + bi * p_gen[i]
        
        # Store state
        self.current_state = PowerFlowState(
            voltage=voltage,
            p_gen=p_gen / self.system_config.base_mva,
            q_gen=q_gen / self.system_config.base_mva,
            p_load=np.concatenate([residential_loads, ev_loads]) / self.system_config.base_mva,
            q_load=np.zeros(len(residential_loads) + len(ev_loads)),
            p_loss=p_loss / self.system_config.base_mva,
            gen_cost=gen_cost
        )
    
    def _update_renewable_generation(self) -> None:
        """Update renewable generation in the network"""
        if self.net is None or not PANDAPOWER_AVAILABLE:
            return
        
        renewable_gen = self._get_renewable_generation()
        
        # Create or update static generators for PV
        for i, (pv_node, gen_mw) in enumerate(zip(self.pv_nodes, renewable_gen)):
            if pv_node in self.node_to_idx:
                bus_idx = self.node_to_idx[pv_node]
                
                # Check if sgen exists
                sgen_at_bus = self.net.sgen[self.net.sgen.bus == bus_idx]
                if sgen_at_bus.empty:
                    pp.create_sgen(
                        self.net, bus=bus_idx,
                        p_mw=gen_mw,
                        q_mvar=0,
                        name=f"PV_{pv_node}"
                    )
                else:
                    sgen_idx = sgen_at_bus.index[0]
                    self.net.sgen.at[sgen_idx, 'p_mw'] = gen_mw
    
    def _get_renewable_generation(self) -> np.ndarray:
        """
        Get renewable generation for current time step (MW).
        Applies weather uncertainty if enabled.
        """
        renewable_data = self.data_loader.renewable_data
        if renewable_data is None:
            return np.zeros(len(self.pv_nodes))
        
        t = self.current_time_step % 96  # Time step of day (15-min resolution)
        
        # Get generation directly in MW (data is already in MW)
        generation_mw = renewable_data.generation[:, t]
        
        # Apply weather uncertainty
        if hasattr(self, 'current_weather_factor'):
            generation_mw = generation_mw * self.current_weather_factor

        # Scenario PV drop: per-source remaining factor (neutral == 1.0).
        # Note: generation[:, t] is a view into the loaded data; the
        # multiplication above already produced a fresh array, so in-place
        # factor application here cannot pollute the data.
        if self._pv_drop_factors:
            factors = np.array(
                [self._pv_drop_factors.get(i, 1.0)
                 for i in range(generation_mw.size)])
            generation_mw = generation_mw * factors

        return generation_mw
    
    def _get_residential_load(self, time_step: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get residential load profile for current time step from household data.
        
        Args:
            time_step: Time step of day (0-95, 15-min resolution)
            
        Returns:
            Tuple of (P_load, Q_load) arrays in MW/MVar for each node
        """
        t = time_step % 96
        
        household_data = self.data_loader.household_load_data
        if household_data is not None:
            # Get loads from actual data
            p_loads = np.zeros(self.num_nodes)
            q_loads = np.zeros(self.num_nodes)
            
            for i, bus_idx in enumerate(household_data.bus_indices):
                if bus_idx in self.node_to_idx:
                    node_idx = self.node_to_idx[bus_idx]
                    if node_idx < self.num_nodes:
                        # Scenario load spike: per-bus multiplier on the base
                        # load (neutral == 1.0), layered under the episode
                        # day multipliers below.
                        spike = self._load_spike_factors.get(int(bus_idx), 1.0)
                        p_loads[node_idx] = household_data.p_load[i, t] * spike
                        q_loads[node_idx] = household_data.q_load[i, t] * spike
            
            # Apply load uncertainty if available
            if self.current_load_multipliers is not None:
                p_loads = p_loads * self.current_load_multipliers
                q_loads = q_loads * self.current_load_multipliers

            # Network design load scaling (see self.load_scale).
            p_loads = p_loads * self.load_scale
            q_loads = q_loads * self.load_scale
            return p_loads, q_loads
        else:
            # Fallback to default load curve
            load_curve = np.array([
                0.6, 0.55, 0.5, 0.48, 0.5, 0.55,
                0.65, 0.8, 0.9, 0.85, 0.8, 0.75,
                0.7, 0.72, 0.75, 0.8, 0.85, 0.95,
                1.0, 0.98, 0.9, 0.8, 0.7, 0.65
            ])
            load_factor = load_curve[t]
            base_load = 0.2  # 200 kW base
            p_loads = np.ones(self.num_nodes) * base_load * load_factor
            q_loads = p_loads * 0.3  # Power factor ~0.95
            
            return p_loads, q_loads
    
    def _get_market_price(self, time_step: int) -> float:
        """Get wholesale market electricity price for current time step"""
        t = time_step % 96  # 15-min resolution
        market_data = self.data_loader.market_price_data
        if market_data is not None:
            return market_data.price[t]
        return 50.0  # Default price $/MWh
    
    def _get_grid_carbon_intensity(self, time_step: int) -> float:
        """Get main grid carbon intensity for current time step"""
        t = time_step % 96  # 15-min resolution
        carbon_data = self.data_loader.main_grid_carbon_data
        if carbon_data is not None:
            return carbon_data.intensity[t]
        return 0.5  # Default intensity ton/MWh
    
    def _compute_carbon_emission(self) -> float:
        """
        Compute carbon emission from local DG generation.

        Emission = sum(emission_quad * P_g^2 + emission_linear * P_g)

        Unit note: emission_quad/emission_linear are taken as kg/kWh and
        kg/kWh per MW respectively, so with P in MW the returned value is
        numerically equal to tons/hour (0.897 kg/kWh x P MW = 897*P kg/h =
        0.897*P ton/h). This makes it directly addable to
        grid_carbon_emission (tons/h) in step() — they are NOT kg and tons
        mixed.

        Returns:
            Total local DG carbon emission (ton/hour, numerically)
        """
        if self.current_state is None:
            return 0.0
        
        total_emission = 0.0
        for p_gen in self.current_state.p_gen:
            p_mw = p_gen * self.system_config.base_mva
            emission = self.emission_quad * (p_mw ** 2) + self.emission_linear * p_mw
            total_emission += emission
        
        return total_emission
    
    def get_observation(self) -> np.ndarray:
        """
        Get current observation [t, P_dg, P_res, P_ev, P_h].
        
        Returns:
            Power grid state observation
        """
        # current_time_step is a decision-step index (0..95 for a 15-minute
        # day), not an hour.  Normalize by the episode length so all actors and
        # critic feature bounds consistently see time in [0, 1).
        episode_length = float(
            self.config.get('environment', {}).get('episode_length', 96)
        )
        t = self.current_time_step / max(episode_length, 1.0)
        
        # Distributed generation (total conventional generation)
        p_dg = np.sum(self.current_state.p_gen) if self.current_state else 0.0
        
        # Renewable generation
        renewable_gen = self._get_renewable_generation()
        p_res = np.sum(renewable_gen) / self.system_config.base_mva
        
        # EV load. Computed from the per-FCS loads cached in step() (current
        # state stores a single merged p_load array, so slicing it cannot
        # separate EV from household). The old branch sliced p_load[num_nodes:]
        # and, being dead code, left p_ev permanently 0.
        p_ev = np.sum(self.current_ev_loads_mw) / self.system_config.base_mva

        # Residential load. p_load includes the EV portion (merged at the FCS
        # nodes), so subtract it to expose pure household load.
        if self.current_state:
            p_h = (
                np.sum(self.current_state.p_load)
                - np.sum(self.current_ev_loads_mw) / self.system_config.base_mva
            )
        else:
            p_h = 0.0

        aggregate = np.array([t, p_dg, p_res, p_ev, p_h], dtype=np.float32)
        if not self.station_observations:
            return aggregate

        # Per-station block: [EV_load_MW, voltage, price_offset, (margin),
        # (queue)] per FCS, laid out station-major and flattened after the 5
        # aggregates.
        station_features = np.zeros(
            (self.num_fcs, self.station_feature_dim), dtype=np.float32
        )
        queues = self.current_station_queues
        for fcs_idx, pdn_node in enumerate(self.fcs_pdn_nodes):
            station_features[fcs_idx, 0] = self.current_ev_loads_mw[fcs_idx]
            if (self.current_state is not None
                    and pdn_node in self.node_to_idx):
                node_idx = self.node_to_idx[pdn_node]
                voltages = (
                    self.current_state.voltage_raw
                    if getattr(self.current_state, 'voltage_raw', None) is not None
                    else self.current_state.voltage
                )
                station_features[fcs_idx, 1] = voltages[node_idx]
            else:
                station_features[fcs_idx, 1] = 1.0
            station_features[fcs_idx, 2] = (
                self.current_charging_prices[fcs_idx] - self.base_price
            ) / max(self.base_price, 1e-6)
            if self.station_feature_dim >= 4:
                voltage = station_features[fcs_idx, 1]
                station_features[fcs_idx, 3] = min(
                    voltage - self.v_min, self.v_max - voltage
                )
            if self.station_feature_dim >= 5 and queues is not None:
                station_features[fcs_idx, 4] = float(queues[fcs_idx])
        return np.concatenate([aggregate, station_features.reshape(-1)])

    def get_observation_dim(self) -> int:
        """Get dimension of observation space"""
        if self.station_observations:
            return 5 + self.station_feature_dim * self.num_fcs
        return 5  # [t, P_dg, P_res, P_ev, P_h]
    
    def get_action_dim(self) -> int:
        """Get dimension of action space (number of FCS)"""
        return self.num_fcs
    
    def get_generation_cost(self) -> float:
        """Get current generation cost"""
        return self.current_state.gen_cost if self.current_state else 0.0
    
    def get_charging_revenue(self, ev_demand: np.ndarray) -> float:
        """
        Compute charging revenue.
        
        Revenue = sum(price_s * e_bar * N_s)
        
        Args:
            ev_demand: Number of vehicles charging at each FCS
            
        Returns:
            Total charging revenue ($)
        """
        # Energy per vehicle * number of vehicles * price
        revenue = 0.0
        for i in range(self.num_fcs):
            energy = self.coupling_constant * ev_demand[i]  # MWh
            price = self.current_charging_prices[i]  # $/MWh
            revenue += energy * price
        
        return revenue
    
    def get_carbon_cost(self) -> float:
        """
        Compute carbon emission cost.
        
        Returns:
            Carbon cost ($)
        """
        carbon_price = self.config.get('reward', {}).get('carbon_price', 100.0)  # $/ton
        # _compute_carbon_emission is numerically tons/hour (see its docstring).
        emission = self._compute_carbon_emission()  # ton/h

        return emission * carbon_price
    
    def get_branch_flow_results(self) -> Optional[BranchFlowResult]:
        """
        Get current branch power flow results.
        
        Returns:
            BranchFlowResult containing:
            - from_node: Branch from node indices
            - to_node: Branch to node indices  
            - p_flow: Active power flow P^l_{ij} (MW)
            - q_flow: Reactive power flow Q^l_{ij} (MVar)
            - i_mag: Current magnitude (kA)
            - p_loss: Power loss on each branch (MW)
        """
        if self.current_state is None:
            return None
        return self.current_state.branch_flow
    
    def get_voltage_profile(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get current voltage profile.
        
        Returns:
            Tuple of (node_ids, voltages) where:
            - node_ids: Original node IDs
            - voltages: Voltage magnitudes in per-unit
        """
        if self.current_state is None:
            return np.array([]), np.array([])
        
        node_ids = np.array([self.idx_to_node[i] for i in range(self.num_nodes)])
        return node_ids, self.current_state.voltage.copy()
    
    def get_power_flow_summary(self) -> dict:
        """
        Get a summary of current power flow results.
        
        Returns:
            Dictionary containing comprehensive power flow results
        """
        if self.current_state is None:
            return {}
        
        branch_flow = self.current_state.branch_flow
        
        summary = {
            # Node voltage statistics
            'voltage': {
                'values': self.current_state.voltage.tolist(),
                'min': float(np.min(self.current_state.voltage)),
                'max': float(np.max(self.current_state.voltage)),
                'avg': float(np.mean(self.current_state.voltage)),
                'violation': float(self.current_state.voltage_violation),
            },
            # Generation
            'generation': {
                'p_gen_mw': (self.current_state.p_gen * self.system_config.base_mva).tolist(),
                'q_gen_mvar': (self.current_state.q_gen * self.system_config.base_mva).tolist(),
                'total_p_gen_mw': float(np.sum(self.current_state.p_gen) * self.system_config.base_mva),
                'total_q_gen_mvar': float(np.sum(self.current_state.q_gen) * self.system_config.base_mva),
                'gen_cost': float(self.current_state.gen_cost),
            },
            # Grid purchase
            'grid': {
                'p_purchase_mw': float(self.current_state.p_grid_purchase),
                'purchase_cost': float(self.current_state.grid_purchase_cost),
                'carbon_emission_ton': float(self.current_state.grid_carbon_emission),
            },
            # Losses
            'losses': {
                'total_p_loss_mw': float(self.current_state.p_loss * self.system_config.base_mva),
            },
        }
        
        # Branch flow results
        if branch_flow is not None:
            summary['branch_flow'] = {
                'from_node': branch_flow.from_node.tolist(),
                'to_node': branch_flow.to_node.tolist(),
                'p_flow_mw': branch_flow.p_flow.tolist(),
                'q_flow_mvar': branch_flow.q_flow.tolist(),
                'i_mag_ka': branch_flow.i_mag.tolist(),
                'p_loss_mw': branch_flow.p_loss.tolist(),
                'max_p_flow_mw': float(np.max(np.abs(branch_flow.p_flow))),
                'max_i_ka': float(np.max(branch_flow.i_mag)),
                'total_loss_mw': float(np.sum(branch_flow.p_loss)),
                'violation': float(self.current_state.branch_violation),
            }
        
        return summary
