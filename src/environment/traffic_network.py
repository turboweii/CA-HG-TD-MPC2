"""
Traffic Network Environment
Implements the extended traffic network with Regular/Charging/Bypass links.
Handles path enumeration, flow assignment, and travel time computation.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import warnings

from ..utils.data_loader import DataLoader, ExtendedLink


@dataclass
class PathInfo:
    """Information about a path"""
    link_ids: List[int]
    nodes: List[int]
    free_flow_time: float
    has_charging: bool
    charging_link_id: Optional[int] = None
    fcs_id: Optional[int] = None


@dataclass
class FlowState:
    """Current flow state in the traffic network"""
    link_flows: np.ndarray  # Flow on each extended link (GV + EV)
    charging_link_flows: np.ndarray  # Flow on charging links
    regular_link_flows: np.ndarray  # Flow on regular links
    link_times: np.ndarray  # Travel time on each link
    link_costs: np.ndarray  # Monetary cost on each link
    gv_link_flows: np.ndarray = None  # GV-only flow on each extended link


class TrafficNetwork:
    """
    Traffic Network Environment.
    
    Implements:
    - Extended graph with Regular/Charging/Bypass links
    - Path enumeration using k-shortest paths
    - Softmin/logit path flow assignment
    - BPR function for travel time
    - M/G/K approximation for charging station queuing
    """
    
    def __init__(self, data_loader: DataLoader, config: Optional[dict] = None):
        """
        Initialize traffic network environment.
        
        Args:
            data_loader: Loaded data from DataLoader
            config: Configuration dictionary
        """
        self.data_loader = data_loader
        self.config = config or {}
        
        # Load configuration parameters
        self._load_config()
        
        # Network structure
        self.graph = data_loader.extended_graph
        self.links = data_loader.extended_links
        self.num_links = len(self.links)
        # Cached per-link free-flow time (hours). For regular links this is the
        # BPR t0; for charging links it is the rated-power, no-queue service
        # time; for bypass/return the traversal time. Used as the UNCONTROLLABLE
        # travel-time baseline: actual link time minus free-flow time is the
        # delay a controller can affect (BPR congestion, voltage derating,
        # queue waiting). Built once here, reused every step.
        self._link_free_flow_times = np.array(
            [lk.free_flow_time for lk in self.links], dtype=np.float64)
        
        # Link indices
        self.regular_link_ids = data_loader.regular_link_ids
        self.charging_link_ids = data_loader.charging_link_ids
        self.bypass_link_ids = data_loader.bypass_link_ids
        self.toll_link_ids = data_loader.toll_link_ids
        
        # Apply capacity scaling to regular links
        if self.capacity_scale != 1.0:
            for link_id in self.regular_link_ids:
                self.links[link_id].capacity *= self.capacity_scale
        
        # Precompute paths for all OD pairs
        self.od_paths: Dict[Tuple[int, int, str], List[PathInfo]] = {}
        self._enumerate_paths()
        
        # State variables
        self.current_flows = None
        self.current_tolls = None
        self.current_charging_prices = None
        
        # Initialize flow state
        self.reset()
    
    def _load_config(self) -> None:
        """Load configuration parameters"""
        traffic_config = self.config.get('traffic', {})
        
        # Softmin/logit parameters
        self.lambda_cost = traffic_config.get('lambda_cost', 0.1)
        self.lambda_time = traffic_config.get('lambda_time', 0.1)
        self.eta_cost = traffic_config.get('eta_cost', 0.4)
        self.eta_time = traffic_config.get('eta_time', 0.4)
        self.eta_random = traffic_config.get('eta_random', 0.2)
        
        # BPR parameters
        self.bpr_alpha = traffic_config.get('bpr_alpha', 0.15)
        self.bpr_beta = traffic_config.get('bpr_beta', 4)
        
        # Path enumeration
        self.k_paths = traffic_config.get('k_paths', 5)
        
        # Road capacity scaling factor (default 1.0 = no change)
        # Increase to reduce congestion and move EF out of saturation zone
        self.capacity_scale = traffic_config.get('capacity_scale', 1.0)

        # EV demand scaling. The raw OD EV demand (~7 veh/h -> ~0.35 MW charging
        # load) is far below the ~10 MW household load, so EV charging could not
        # perturb the grid. Scaling EV demand makes charging load a meaningful
        # share of total load (~20-40%), so EV charging can stress the grid and
        # the PDN service-cap coupling can engage.
        self.ev_demand_scale = float(traffic_config.get('ev_demand_scale', 1.0))

        # Amplifier for EV path-choice monetary cost (tolls + charging price).
        # Tolls sit on regular links that EVs partially use; with the default
        # softmin mixture the toll signal is diluted, so a TN toll barely moves
        # the EV charging-load distribution. Weighing EV path cost by >1 makes
        # the TN action materially change which stations EVs choose, which is
        # the TN->PDN (load spatial distribution) coupling channel.
        self.ev_cost_weight = float(traffic_config.get('ev_cost_weight', 1.0))

        # Dynamic finite-capacity FCS queues. Under price action there is no
        # capacity-allocation multiplier (m_s == 1): service rate is the fixed
        # installed plug capacity (plugs * station_capacity_scale / service_time).
        # The PDN influences queues only indirectly via charging price -> EV
        # arrivals (softmin route choice + elasticity).
        self.dynamic_station_queues = bool(
            traffic_config.get('dynamic_station_queues', False)
        )
        self.station_capacity_scale = float(
            traffic_config.get('station_capacity_scale', 1.0)
        )
        self.queue_observations = bool(
            traffic_config.get('queue_observations', False)
        )
        # Deprecated compatibility field. Queue observations are now always
        # returned in vehicles; scaling belongs in the learner normalizer.
        self.queue_observation_scale = 1.0
        # Method of Successive Averages iterations for the stochastic user
        # equilibrium (flow <-> travel-time fixed point). 1 = legacy one-shot
        # assignment on lagged times; >=6 approximates a proper equilibrium.
        self.msa_iterations = int(traffic_config.get('msa_iterations', 6))
        # BPR travel-time cap as a multiple of free-flow time (roads queue past
        # saturation instead of giving unbounded time). 0 = no cap.
        self.bpr_time_cap_mult = float(traffic_config.get('bpr_time_cap_mult', 10.0))
        # Hours per decision step (shared with coupled_env); needed by the
        # finite-capacity queue update.
        self.time_resolution = float(
            self.config.get('environment', {}).get('time_resolution', 0.25)
        )

        # --- Individual-EV charging-need model (SOC-based decision) ---
        # "Should this EV charge?" is decided per virtual vehicle: initial SOC
        # (uniform draw), trip consumption (free-flow distance x energy rate),
        # remaining SOC on arrival; charge if below the safety floor, charging
        # amount = (target - remaining) * battery. Aggregated per OD into a
        # charge ratio (replaces the old trip-length omega heuristic) and a
        # mean charge energy (replaces the fixed e_bar).
        self.ev_battery_kwh = float(traffic_config.get('ev_battery_kwh', 50.0))
        self.ev_soc_init_min = float(traffic_config.get('ev_soc_init_min', 0.3))
        self.ev_soc_init_max = float(traffic_config.get('ev_soc_init_max', 1.0))
        self.ev_energy_per_km = float(
            traffic_config.get('ev_energy_per_km', 0.2)
        )
        self.ev_free_flow_speed_kmh = float(
            traffic_config.get('ev_free_flow_speed_kmh', 50.0)
        )
        self.ev_min_remaining_soc = float(
            traffic_config.get('ev_min_remaining_soc', 0.15)
        )
        self.ev_target_soc = float(traffic_config.get('ev_target_soc', 0.9))
        self.ev_sample_size = int(traffic_config.get('ev_sample_size', 20))
        # Demand-side response: charge energy shrinks as price rises above
        # base (driver charges only what is strictly needed and defers the
        # rest). beta=2: +6.7% price -> -13% charge energy. This gives the
        # price instrument real leverage over charge energy (otherwise a
        # monopoly PDN just raises all prices: inelastic charging demand).
        self.ev_price_response_beta = float(
            traffic_config.get('ev_price_response_beta', 2.0)
        )
        # Fixed sampling base seed -> identical virtual EVs every run.
        self._sample_base_seed = int(
            traffic_config.get('ev_sample_seed', 12345)
        )
        self._episode_sample_seed = self._sample_base_seed
        # Stations whose demand is price-INELASTIC (mandatory long-trip
        # charging, e.g. the corridor/service-area stations). See
        # get_station_price_factors.
        self.ev_price_inelastic_stations = [
            int(s) for s in traffic_config.get(
                'ev_price_inelastic_stations', [])
        ]

        # --- EV vehicle types (heterogeneous charging behaviour) ---
        # Each type: {name, share, soc_min, soc_max, battery_kwh (opt),
        # energy_per_km (opt)}. Per-type SOC distributions produce genuinely
        # different "must I charge?" outcomes: ride-hailing/logistics start
        # nearly depleted, long-trip starts full, shopping is mid-range, etc.
        # Shares are normalized; per-OD samples are split across types.
        raw_types = traffic_config.get('ev_types', None)
        if raw_types:
            shares = np.array([float(t.get('share', 0.0)) for t in raw_types])
            shares = shares / max(shares.sum(), 1e-9)
            self.ev_types = [
                dict(t, share=float(s)) for t, s in zip(raw_types, shares)
            ]
        else:
            self.ev_types = [{
                'name': 'default', 'share': 1.0,
                'soc_min': self.ev_soc_init_min, 'soc_max': self.ev_soc_init_max,
            }]

        # --- Time-of-day traffic baseline (demand curve) ---
        # demand_curve: [[hour, multiplier], ...] sorted by hour, last entry
        # closes the day (e.g. [[0,0.3],[7,1.8],[10,1.0],[17,1.6],[20,0.6],[24,0.3]]:
        # night 30%, morning rush 180%, day 100%, evening rush 160%, late 60%).
        # Applied to every OD pair's demand in the assignment.
        self.demand_profile = np.ones(96, dtype=np.float64)
        curve = traffic_config.get('demand_curve', None)
        if curve:
            profile = np.ones(96, dtype=np.float64)
            hours = [float(c[0]) for c in curve]
            for i in range(96):
                hour = i * 0.25
                for seg in range(len(curve) - 1):
                    if hours[seg] <= hour < hours[seg + 1]:
                        profile[i] = float(curve[seg][1])
                        break
            self.demand_profile = profile

        # --- Deterministic special-congestion events (accident / event) ---
        # congestion_events: list of
        #   {step, duration, link: orig_link_idx, capacity_factor}   (accident:
        #    link capacity drops) or
        #   {step, duration, od: od_index, demand_factor}            (special
        #    event: one OD's demand spikes). Deterministic (config-driven).
        self._event_link_factors: dict = {}
        self._event_od_factors: dict = {}
        self._congestion_events = traffic_config.get('congestion_events', [])
        self.episode_congestion_events = list(self._congestion_events)
        # This step's per-OD charge ratio and mean charge energy (MWh/vehicle).
        self._od_charge_ratio: dict = {}
        self._od_avg_energy_kwh: dict = {}
        self.current_avg_energy_mwh: float = float(
            self.config.get('environment', {}).get('coupling_constant', 0.05)
        )
        # Episode-level exogenous OD demand used only for the fixed free-flow
        # welfare reference. CoupledEnvironment refreshes it after sampling
        # demand uncertainty and before any action-dependent elasticity.
        self.reference_od_demand = None

        # Scenario (EventEngine) per-step modifiers.  Empty until
        # set_scenario_modifiers is called each step; scenario factors are
        # layered ON TOP of the config-driven congestion events (scenario
        # wins on a collision).  Never mutated by the network itself, so a
        # step without active scenario events is byte-identical to the
        # no-scenario baseline.
        self._scenario_link_factors: dict = {}
        self._scenario_od_factors: dict = {}
        self._scenario_station_power: dict = {}
        self._scenario_station_online: dict = {}
        # Effective service time (h) of an offline station: large but finite
        # so M/G/k and BPR numerics stay bounded while route choice learns to
        # avoid the dead station.
        self._outage_service_time_h = 24.0
    
    def _enumerate_paths(self) -> None:
        """
        Enumerate k-shortest paths for all OD pairs.
        Creates separate paths for GV (no charging) and EV (with charging options).
        
        For GV: Use bypass links, not charging links
        For EV: May use charging links (exactly one per path, per assumption)
        """
        od_data = self.data_loader.od_pair_data
        if od_data is None:
            print("Warning: No OD pair data available")
            return
        
        # Get unique OD pairs
        unique_ods = set()
        for i in range(od_data.num_pairs):
            unique_ods.add((od_data.origin[i], od_data.destination[i]))
        
        print(f"Enumerating paths for {len(unique_ods)} unique OD pairs...")
        
        total_gv_paths = 0
        total_ev_paths = 0
        
        for origin, destination in unique_ods:
            # Paths for GV (use bypass, not charging)
            gv_paths = self._find_paths(origin, destination, include_charging=False)
            self.od_paths[(origin, destination, 'GV')] = gv_paths
            total_gv_paths += len(gv_paths)
            
            # Paths for EV (may include charging links)
            ev_paths = self._find_paths(origin, destination, include_charging=True)
            self.od_paths[(origin, destination, 'EV')] = ev_paths
            total_ev_paths += len(ev_paths)
        
        print(f"Path enumeration complete: {total_gv_paths} GV paths, {total_ev_paths} EV paths")
    
    def _find_paths(self, origin: int, destination: int,
                    include_charging: bool) -> List[PathInfo]:
        """
        Find k-shortest paths between origin and destination.

        Uses the extended graph with node splitting. For FCS nodes,
        paths can go through either bypass or charging links.

        For EV paths (include_charging=True), we generate both:
        - Paths with charging (using charging links at first FCS encountered)
        - Paths without charging (using bypass links everywhere)

        Uses Yen's k-shortest-path algorithm (polynomial) instead of
        nx.shortest_simple_paths, which enumerates ALL simple paths by length
        and is exponential on larger networks (62 nodes / 192 edges hangs).

        Args:
            origin: Original origin node (will be mapped to extended graph)
            destination: Original destination node
            include_charging: Whether to use charging links (True for EV, False for GV)

        Returns:
            List of PathInfo objects
        """
        paths = []

        # Map to extended graph nodes
        # Origin: start from 'out' port, Destination: arrive at 'in' port
        origin_mapped = self.data_loader.get_mapped_node(origin, 'out')
        dest_mapped = self.data_loader.get_mapped_node(destination, 'in')

        try:
            if include_charging:
                # For EV: Find paths with charging
                simple_graph_charging = self._create_path_finding_graph(include_charging=True)
                all_node_paths_charging = self._yen_k_shortest(
                    simple_graph_charging, origin_mapped, dest_mapped,
                    'free_flow_time', self.k_paths * 2,
                )

                for node_path in all_node_paths_charging:
                    if len(paths) >= self.k_paths:
                        break

                    # Convert with charging enabled (will charge at first FCS)
                    path_info = self._convert_node_path_to_link_path(node_path, include_charging=True)
                    if path_info is not None and path_info.has_charging:
                        paths.append(path_info)

                # Also add some non-charging paths for EV (bypass all FCS)
                simple_graph_bypass = self._create_path_finding_graph(include_charging=False)
                all_node_paths_bypass = self._yen_k_shortest(
                    simple_graph_bypass, origin_mapped, dest_mapped,
                    'free_flow_time', self.k_paths,
                )

                for node_path in all_node_paths_bypass:
                    if len(paths) >= self.k_paths * 2:  # Allow more paths for EV
                        break

                    # Convert without charging (all bypass)
                    path_info = self._convert_node_path_to_link_path(node_path, include_charging=False)
                    if path_info is not None:
                        paths.append(path_info)
            else:
                # For GV: Only bypass paths
                simple_graph = self._create_path_finding_graph(include_charging=False)
                all_node_paths = self._yen_k_shortest(
                    simple_graph, origin_mapped, dest_mapped,
                    'free_flow_time', self.k_paths * 3,
                )

                for node_path in all_node_paths:
                    if len(paths) >= self.k_paths:
                        break

                    path_info = self._convert_node_path_to_link_path(node_path, include_charging=False)
                    if path_info is not None:
                        paths.append(path_info)

        except nx.NetworkXNoPath:
            pass
        except nx.NodeNotFound as e:
            pass  # Silent - some OD pairs may not have valid paths

        return paths

    @staticmethod
    def _yen_k_shortest(graph: nx.DiGraph, source, target, weight: str,
                        K: int) -> List[list]:
        """Yen's k-shortest simple paths (polynomial, K <= ~20 safe).

        Classic implementation: repeatedly find the shortest spur path that
        deviates from an already-found path, keeping the K shortest distinct
        simple paths. Returns node paths (list of lists); empty if no path.
        """
        try:
            first = nx.shortest_path(graph, source, target, weight=weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []
        A = [first]
        B = []
        for _ in range(1, K):
            prev = A[-1]
            for i in range(len(prev) - 1):
                spur = prev[i]
                root = prev[:i + 1]
                # Subgraph excluding: the spur edge (prev[i]->prev[i+1]) and
                # all root nodes before the spur (no path may reuse the root
                # prefix). Then shortest spur->target path.
                sub = graph.copy()
                if sub.has_edge(prev[i], prev[i + 1]):
                    sub.remove_edge(prev[i], prev[i + 1])
                for n in root[:-1]:
                    sub.remove_node(n)
                try:
                    spur_path = nx.shortest_path(sub, spur, target,
                                                 weight=weight)
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue
                total = root[:-1] + spur_path
                if total not in A and total not in B:
                    B.append(total)
            if not B:
                break
            B.sort(key=lambda p: sum(
                graph[u][v].get(weight, 0.0) for u, v in zip(p, p[1:])
            ))
            A.append(B.pop(0))
        return A
    
    def _create_path_finding_graph(self, include_charging: bool) -> nx.DiGraph:
        """
        Create a simple DiGraph for path finding.
        
        For MultiDiGraph, select one edge per node pair:
        - For GV (include_charging=False): Use bypass links
        - For EV (include_charging=True): Use charging links
        
        Args:
            include_charging: Whether to prefer charging over bypass
            
        Returns:
            Simple DiGraph for path finding
        """
        simple_graph = nx.DiGraph()
        
        # Add all nodes
        simple_graph.add_nodes_from(self.graph.nodes())
        
        # Add edges, selecting the appropriate one for parallel edges
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            link_type = data.get('link_type', '')
            
            # Check if edge already exists (parallel edge case)
            if simple_graph.has_edge(u, v):
                existing_type = simple_graph[u][v].get('link_type', '')
                
                # Decide which edge to keep
                if include_charging:
                    # For EV: prefer charging over bypass
                    if link_type == 'charging':
                        simple_graph[u][v].update(data)
                else:
                    # For GV: prefer bypass over charging
                    if link_type == 'bypass':
                        simple_graph[u][v].update(data)
            else:
                # No existing edge, add this one
                # But skip charging links for GV paths
                if not include_charging and link_type == 'charging':
                    continue
                simple_graph.add_edge(u, v, **data)
        
        return simple_graph
    
    def _convert_node_path_to_link_path(self, node_path: List, 
                                         include_charging: bool) -> Optional[PathInfo]:
        """
        Convert a node path to a link path, selecting appropriate edges.
        
        For MultiDiGraph, there can be multiple edges between nodes.
        - For GV (include_charging=False): Use bypass links
        - For EV (include_charging=True): Use charging at FIRST FCS only, bypass for others
        
        Args:
            node_path: List of nodes in the path
            include_charging: Whether to prefer charging over bypass
            
        Returns:
            PathInfo or None if path is invalid
        """
        link_ids = []
        total_time = 0.0
        has_charging = False
        charging_link_id = None
        fcs_id = None
        already_charged = False  # Track if we've already used a charging link
        
        for i in range(len(node_path) - 1):
            u, v = node_path[i], node_path[i+1]
            
            # For MultiDiGraph, get_edge_data returns dict of {key: data}
            edge_dict = self.graph.get_edge_data(u, v)
            
            if edge_dict is None:
                return None
            
            # Select the appropriate edge
            selected_data = None
            selected_key = None
            
            for key, data in edge_dict.items():
                link_type = data.get('link_type', '')
                
                if link_type == 'regular':
                    # Regular links are always valid
                    selected_data = data
                    selected_key = key
                    break
                
                elif link_type == 'bypass':
                    # For GV: use bypass
                    # For EV: use bypass as fallback, or if already charged
                    if not include_charging or already_charged:
                        selected_data = data
                        selected_key = key
                        break
                    else:
                        # Save as fallback
                        if selected_data is None:
                            selected_data = data
                            selected_key = key
                
                elif link_type == 'charging':
                    # For EV: use charging ONLY if haven't charged yet
                    # For GV: skip
                    if include_charging and not already_charged:
                        selected_data = data
                        selected_key = key
                        has_charging = True
                        charging_link_id = data.get('link_id')
                        fcs_id = data.get('fcs_id')
                        already_charged = True  # Mark that we've charged
                        break
            
            if selected_data is None:
                return None
            
            link_id = selected_data['link_id']
            link_ids.append(link_id)
            total_time += selected_data.get('free_flow_time', 0.0)
        
        if not link_ids:
            return None
        
        return PathInfo(
            link_ids=link_ids,
            nodes=list(node_path),
            free_flow_time=total_time,
            has_charging=has_charging,
            charging_link_id=charging_link_id,
            fcs_id=fcs_id
        )
    
    def reset(self) -> np.ndarray:
        """
        Reset the traffic network to initial state.
        
        Returns:
            Initial observation [X_C, X_R]
        """
        self.current_flows = FlowState(
            link_flows=np.zeros(self.num_links, dtype=np.float32),
            charging_link_flows=np.zeros(len(self.charging_link_ids), dtype=np.float32),
            regular_link_flows=np.zeros(len(self.regular_link_ids), dtype=np.float32),
            link_times=np.array([self.links[i].free_flow_time 
                                 for i in range(self.num_links)], dtype=np.float32),
            link_costs=np.zeros(self.num_links, dtype=np.float32),
            gv_link_flows=np.zeros(self.num_links, dtype=np.float32)
        )
        
        self.current_tolls = np.zeros(len(self.toll_link_ids), dtype=np.float32)
        self.current_charging_prices = np.zeros(
            self.data_loader.fcs_data.num_stations, dtype=np.float32
        )
        # Episode-local SOC aggregates must not leak from the previous day into
        # the first step's charging-link cost and route choice.
        self._od_charge_ratio = {}
        self._od_avg_energy_kwh = {}
        self.current_avg_energy_mwh = float(
            self.config.get('environment', {}).get(
                'coupling_constant', 0.05))

        # Dynamic FCS queue state (only used when dynamic_station_queues is on).
        num_stations = self.data_loader.fcs_data.num_stations
        self.station_queue_vehicles = np.zeros(num_stations, dtype=np.float64)
        self.station_arrival_rate = np.zeros(num_stations, dtype=np.float64)
        self.station_served_rate = np.zeros(num_stations, dtype=np.float64)
        self.station_waiting_hours = np.zeros(num_stations, dtype=np.float64)
        self.station_service_capacity_rate = np.zeros(num_stations, dtype=np.float64)
        # Price action: no capacity multiplier, so m_s is identically 1.
        self.current_station_service_multipliers = np.ones(
            num_stations, dtype=np.float64
        )
        self.current_required_charging_demand = 0.0
        self.current_pdn_refused_rate = np.zeros(num_stations, dtype=np.float64)
        # PDN voltage derating: per-station charging-power factor in [0,1]
        # set from node voltage (0.95->1.0, 0.90->0.0). Derated power means
        # longer charge times -> longer plug occupancy -> queueing. This is the
        # physical PDN->TN coupling: voltage -> power -> duration -> occupancy.
        self.station_power_factors = np.ones(num_stations, dtype=np.float64)
        # Start-of-step queue snapshot; the serve pass may be re-run after the
        # PDN derating factors are updated (see _serve_queues).
        self.station_queue_before = np.zeros(num_stations, dtype=np.float64)

        # Scenario modifiers must not leak from a previous episode (scenario
        # or not): each step's factors are (re)set by set_scenario_modifiers
        # before use, and a fresh episode starts with no scenario events.
        self._scenario_link_factors = {}
        self._scenario_od_factors = {}
        self._scenario_station_power = {}
        self._scenario_station_online = {}

        return self.get_observation()

    def set_episode_seed(self, episode_seed: int) -> None:
        """Select a reproducible virtual-EV population for this episode."""
        self._episode_sample_seed = (
            self._sample_base_seed + int(episode_seed)
        ) % (2**32 - 1)
    
    def step(self, tolls: np.ndarray, charging_prices: np.ndarray, 
             time_step: int) -> Tuple[np.ndarray, dict]:
        """
        Execute one time step in the traffic network.
        
        Args:
            tolls: Congestion tolls for toll links ($/pass)
            charging_prices: Charging prices at FCS ($/MWh)
            time_step: Current time step (hour)
            
        Returns:
            observation: [X_C, X_R] - charging and regular link flows
            info: Additional information dict
        """
        self.current_tolls = tolls
        self.current_charging_prices = charging_prices

        # Update deterministic congestion events for this step (accident /
        # special event -> effective link capacity or OD demand factors).
        self._update_events(time_step)

        # Link costs (tolls, charging prices) first: the individual EV charge
        # samples use toll-aware trip lengths (a toll makes EVs detour, the
        # longer trip consumes more energy -> more must charge).
        self._update_link_costs()

        # Sample this step's individual EV charging decisions (SOC-based) —
        # MUST be before assignment so the charge ratio and mean energy are
        # available and consistent within the step.
        self._sample_ev_individuals(time_step, charging_prices)
        
        # Compute flow assignment
        self._compute_flow_assignment(time_step)

        # Update link times based on flows
        self._update_link_times()

        # Advance finite-capacity FCS queues (price action: m_s == 1, so the
        # service cap is the fixed installed plug capacity). This determines
        # actually-served EVs vs queued/unserved, which feeds the PDN load and
        # the unserved/queue reward terms. Split into arrival accumulation (once
        # per step) and the serve pass (re-runnable after the PDN updates the
        # voltage-derating factors).
        if self.dynamic_station_queues:
            self._accumulate_arrivals()
            self.station_queue_before = self.station_queue_vehicles.copy()
            self._serve_queues()

        # Get observation
        obs = self.get_observation()

        # Compute additional info
        info = {
            'total_flow': np.sum(self.current_flows.link_flows),
            'avg_travel_time': np.mean(self.current_flows.link_times),
            # Total system travel time = sum_link flow * travel_time (ITSO objective).
            'total_travel_time': float(np.sum(
                self.current_flows.link_flows * self.current_flows.link_times)),
            # Controller-independent reference: exogenous OD demand on its
            # shortest free-flow paths.  Do NOT use the policy-induced link
            # flows here; doing so moves the baseline when tolls cause reroutes
            # and lets the controller change its own reward origin.
            'total_free_flow_travel_time': self._reference_free_flow_time(
                time_step),
            'congestion_index': self._compute_congestion_index(),
            'charging_flows': self.current_flows.charging_link_flows.copy(),
            'toll_revenue': self._compute_toll_revenue() * self.time_resolution,
            'required_charging_demand': float(
                getattr(self, 'current_required_charging_demand', 0.0)
            ),
            'charging_arrival_rate': float(np.sum(
                self.station_arrival_rate
                if self.dynamic_station_queues
                else self.current_flows.charging_link_flows
            )),
            'served_charging_demand': float(np.sum(
                self.station_served_rate
                if self.dynamic_station_queues
                else self.current_flows.charging_link_flows
            )),
            'station_queue_vehicles': self.station_queue_vehicles.copy(),
            'total_queue_vehicles': float(np.sum(self.station_queue_vehicles)),
        }

        return obs, info
    
    def set_scenario_modifiers(self, mods: dict) -> None:
        """Store THIS STEP's scenario modifiers (computed by the EventEngine).

        Only the traffic-side keys are consumed here (road_capacity,
        od_demand, station_power, station_online); power-grid keys are
        ignored.  Called by CoupledEnvironment.step before the traffic step
        so _update_events / assignment / serve all see the same factors.
        """
        self._scenario_link_factors = dict(mods.get('road_capacity', {}))
        self._scenario_od_factors = dict(mods.get('od_demand', {}))
        self._scenario_station_power = dict(mods.get('station_power', {}))
        self._scenario_station_online = dict(mods.get('station_online', {}))

    def _update_events(self, time_step: int) -> None:
        """Activate deterministic congestion events for the current step.

        Accident: effective link capacity x=capacity_factor on the given
        original link (BPR time and congestion metrics see the reduced
        capacity). Special event: OD demand x=demand_factor (assignment).

        Scenario events (EventEngine) are layered on top afterwards: same
        factor semantics, scenario wins on a collision, and empty scenario
        dicts keep the step identical to the no-scenario baseline.
        """
        self._event_link_factors = {}
        self._event_od_factors = {}
        for ev in self.episode_congestion_events:
            step = int(ev.get('step', 0))
            duration = int(ev.get('duration', 1))
            if step <= time_step < step + duration:
                if 'link' in ev:
                    self._event_link_factors[int(ev['link'])] = float(
                        ev.get('capacity_factor', 0.5)
                    )
                if 'od' in ev:
                    self._event_od_factors[int(ev['od'])] = float(
                        ev.get('demand_factor', 2.0)
                    )
        self._event_link_factors.update(self._scenario_link_factors)
        self._event_od_factors.update(self._scenario_od_factors)

    def _reference_charging_ratio(self, od_index: int, origin: int,
                                  destination: int, time_step: int) -> float:
        """Action-independent SOC charging ratio for the welfare reference.

        Uses the same deterministic virtual vehicles as the operational model,
        but evaluates their trip energy on the shortest untolled free-flow EV
        path.  Hence the reference changes with exogenous scenario/time, never
        with the learned price or toll action.
        """
        paths = self.od_paths.get((origin, destination, 'EV'), [])
        trip_h = min((p.free_flow_time for p in paths), default=0.0)
        trip_km = trip_h * self.ev_free_flow_speed_kmh
        rng = np.random.default_rng(
            self._episode_sample_seed + time_step * 131 + od_index * 17
        )
        needs = []
        assigned = 0
        for ti, vehicle_type in enumerate(self.ev_types):
            if ti == len(self.ev_types) - 1:
                n_type = max(0, self.ev_sample_size - assigned)
            else:
                n_type = max(
                    1, int(round(vehicle_type['share'] * self.ev_sample_size))
                )
                assigned += n_type
            if n_type == 0:
                continue
            battery = float(vehicle_type.get(
                'battery_kwh', self.ev_battery_kwh
            ))
            energy_per_km = float(vehicle_type.get(
                'energy_per_km', self.ev_energy_per_km
            ))
            soc0 = rng.uniform(
                float(vehicle_type['soc_min']),
                float(vehicle_type['soc_max']),
                size=n_type,
            )
            remaining = soc0 - trip_km * energy_per_km / battery
            needs.append(remaining < self.ev_min_remaining_soc)
        if not needs:
            return 0.0
        return float(np.mean(np.concatenate(needs)))

    def _reference_free_flow_time(self, time_step: int) -> float:
        """Fixed per-step free-flow reference in flow-rate x hour units.

        The reference uses episode demand sampled at reset, the exogenous
        time-of-day/event multipliers, and shortest free-flow paths. It is
        therefore comparable across policies within the same scenario.
        """
        od = self.data_loader.od_pair_data
        if od is None:
            return 0.0
        demand_ref = self.reference_od_demand
        if demand_ref is None or len(demand_ref) != od.num_pairs:
            demand_ref = od.base_demand
        tod = self.demand_profile[time_step % 96]
        total = 0.0
        for i in range(od.num_pairs):
            origin = int(od.origin[i])
            destination = int(od.destination[i])
            demand = (float(demand_ref[i]) * tod
                      * self._event_od_factors.get(i, 1.0))
            if od.is_ev[i] == 0:
                paths = self.od_paths.get((origin, destination, 'GV'), [])
                t_ref = min((p.free_flow_time for p in paths), default=0.0)
                total += demand * t_ref
                continue

            demand *= self.ev_demand_scale
            paths = self.od_paths.get((origin, destination, 'EV'), [])
            charging = [p.free_flow_time for p in paths if p.has_charging]
            bypass = [p.free_flow_time for p in paths if not p.has_charging]
            t_charge = min(charging, default=min(bypass, default=0.0))
            t_bypass = min(bypass, default=t_charge)
            omega = self._reference_charging_ratio(
                i, origin, destination, time_step
            )
            total += demand * (omega * t_charge + (1.0 - omega) * t_bypass)
        return float(total)

    def _effective_link_capacity(self, link_id: int) -> float:
        """Link capacity including any active accident event."""
        orig = self.links[link_id].original_link_id
        if orig is not None and orig in self._event_link_factors:
            return self.links[link_id].capacity * self._event_link_factors[orig]
        return self.links[link_id].capacity

    def _accumulate_arrivals(self) -> None:
        """Sum charging-link flows into per-station arrival rates (veh/h).

        Called once per step, before the serve pass.
        """
        arrivals = np.zeros_like(self.station_queue_vehicles)
        for charging_link_id in self.charging_link_ids:
            link = self.links[charging_link_id]
            if link.fcs_id is not None:
                arrivals[int(link.fcs_id)] += float(
                    self.current_flows.link_flows[charging_link_id]
                )
        self.station_arrival_rate = arrivals

    def _station_service_time(self, station_id: int) -> float:
        """Effective service time (h) per EV at a station.

        time = mean charge energy / charging power. Charging power is the
        FIXED rated plug power (nominal energy per nominal service time, i.e.
        0.05 MWh / 20 min = 150 kW) times the PDN voltage-derating factor:
        if voltage forces 50% power, each EV occupies a plug twice as long;
        and a heavier mean charge (SOC-dependent individuals) charges longer.
        """
        avg_e = getattr(self, 'current_avg_energy_mwh', None)
        base = float(self.data_loader.fcs_data.service_time[station_id])
        if avg_e is None or avg_e <= 0:
            avg_e = float(
                self.config.get('environment', {}).get('coupling_constant', 0.05)
            )
        e_bar_nominal = float(
            self.config.get('environment', {}).get('coupling_constant', 0.05)
        )
        rated_power_mw = e_bar_nominal / max(base, 1e-9)  # fixed 150 kW
        if not self._scenario_station_online.get(station_id, True):
            # Scenario outage: zero charging power.  Return the finite large
            # service time so M/G/k stays bounded while the station becomes
            # effectively unusable for route choice (EVs route elsewhere).
            return self._outage_service_time_h
        pf = float(self.station_power_factors[station_id])
        pf *= self._scenario_station_power.get(station_id, 1.0)
        return avg_e / max(rated_power_mw * pf, 1e-6)

    def _serve_queues(self) -> None:
        """Serve the station queues with the CURRENT voltage-derating factors.

        Re-runnable: uses ``station_queue_before`` (the start-of-step backlog)
        and ``station_arrival_rate``, both frozen for the step, so calling it
        again after the PDN updates the derating factors re-computes the same
        step's service with physically consistent power levels.
        """
        arrivals = self.station_arrival_rate
        dt = self.time_resolution
        served = np.zeros_like(arrivals)
        waiting = np.zeros_like(arrivals)
        for station_id in range(arrivals.size):
            if not self._scenario_station_online.get(station_id, True):
                # Scenario outage: nothing can be served; all arrivals (and the
                # backlog) keep waiting.  The queue growth is the unserved
                # signal; the waiting estimate is only an internal diagnostic.
                self.station_service_capacity_rate[station_id] = 0.0
                queue_before = float(self.station_queue_before[station_id])
                available = queue_before + arrivals[station_id] * dt
                self.station_queue_vehicles[station_id] = available
                served[station_id] = 0.0
                waiting[station_id] = (
                    queue_before / max(arrivals[station_id] * dt, 1e-9) + dt)
                continue
            service_time = self._station_service_time(station_id)
            plugs = max(
                float(self.data_loader.fcs_data.capacity[station_id])
                * self.station_capacity_scale,
                1.0,
            )
            # Installed plug capacity (price action: m_s == 1), degraded by
            # the longer effective service time under derated power.
            service_rate = plugs / max(service_time, 1.0e-9)
            self.station_service_capacity_rate[station_id] = service_rate
            queue_before = float(self.station_queue_before[station_id])
            available = queue_before + arrivals[station_id] * dt
            served_count = min(available, service_rate * dt)
            self.station_queue_vehicles[station_id] = max(
                0.0, available - served_count
            )
            served[station_id] = served_count / dt
            waiting[station_id] = (
                queue_before / max(service_rate, 1.0e-9)
                + self._mgk_waiting_time(
                    arrivals[station_id], service_time,
                    int(max(round(plugs), 1))
                )
            )

        self.station_served_rate = served
        self.station_waiting_hours = waiting

    def apply_pdn_power_factors(self, factors: np.ndarray) -> None:
        """Set per-station charging-power factors from PDN voltage headroom.

        Voltage below the limit does NOT refuse service (as the old cap did);
        physically it derates the station's charging power, so each EV takes
        longer (see _station_service_time), plugs are occupied longer and a
        queue builds. The serve pass is re-run with the new factors so this
        step's served rate and queue reflect the actual power level. This is
        the PDN->TN half of the bidirectional EV-charging coupling.
        """
        if not self.dynamic_station_queues:
            return
        factors = np.asarray(factors, dtype=np.float64)
        self.station_power_factors = factors
        # Re-run the serve pass: same arrivals, same start-of-step backlog,
        # but with physically derated service rates.
        self._serve_queues()
        # Charging-link service/waiting times must describe this same PDN-
        # derated step, not the previous step's voltage factor.
        self._update_link_times()

    def _update_link_costs(self) -> None:
        """Update link monetary costs based on current tolls"""
        self.current_flows.link_costs = np.zeros(self.num_links, dtype=np.float32)
        
        # Set toll costs
        for i, toll_link_id in enumerate(self.toll_link_ids):
            self.current_flows.link_costs[toll_link_id] = self.current_tolls[i]
        
        # Set charging costs (based on charging price and THIS STEP's mean
        # charge energy per EV — individual SOC-dependent, not fixed e_bar)
        avg_e = getattr(self, 'current_avg_energy_mwh',
                        self.config.get('environment', {}).get('coupling_constant', 0.05))
        for i, charging_link_id in enumerate(self.charging_link_ids):
            link = self.links[charging_link_id]
            if link.fcs_id is not None:
                price = self.current_charging_prices[link.fcs_id]
                self.current_flows.link_costs[charging_link_id] = price * avg_e
    
    def _compute_flow_assignment(self, time_step: int) -> None:
        """Stochastic user equilibrium via Method of Successive Averages.

        Iterates {stochastic assignment on current travel times -> BPR time
        update -> MSA averaging of flows} so flow and travel times converge to
        a fixed point (a proper network equilibrium), instead of a one-shot
        assignment on lagged times. ``msa_iterations`` controls the count.
        """
        od_data = self.data_loader.od_pair_data
        if od_data is None:
            return
        K = max(1, int(self.msa_iterations))
        acc_link = np.zeros(self.num_links, dtype=np.float64)
        acc_gv = np.zeros(self.num_links, dtype=np.float64)
        for _ in range(K):
            self._assignment_pass(time_step)
            acc_link += self.current_flows.link_flows
            acc_gv += self.current_flows.gv_link_flows
            # Refresh travel times from this assignment for the next pass.
            self._update_link_times()
        self.current_flows.link_flows = (acc_link / K).astype(np.float32)
        self.current_flows.gv_link_flows = (acc_gv / K).astype(np.float32)
        # current_required_charging_demand is set inside _assignment_pass and is
        # flow-independent (omega depends only on time), so the last pass value
        # is the correct total.
        self.current_flows.charging_link_flows = np.array([
            self.current_flows.link_flows[lid] for lid in self.charging_link_ids
        ], dtype=np.float32)
        self.current_flows.regular_link_flows = np.array([
            self.current_flows.link_flows[lid] for lid in self.regular_link_ids
        ], dtype=np.float32)

    def _assignment_pass(self, time_step: int) -> None:
        """One stochastic (softmin) assignment pass on the current link times."""
        od_data = self.data_loader.od_pair_data
        # Reset flows
        self.current_flows.link_flows = np.zeros(self.num_links, dtype=np.float32)
        self.current_flows.gv_link_flows = np.zeros(self.num_links, dtype=np.float32)
        # Required charging demand = sum of omega * EV demand over OD pairs
        # (the inelastic mandatory charging need). Used for the unserved reward.
        self.current_required_charging_demand = 0.0

        # Process each OD pair
        tod = self.demand_profile[time_step % 96]  # time-of-day baseline
        for i in range(od_data.num_pairs):
            origin = od_data.origin[i]
            destination = od_data.destination[i]
            demand = od_data.demand[i] * tod * self._event_od_factors.get(i, 1.0)
            is_ev = od_data.is_ev[i]
            if is_ev:
                demand = demand * self.ev_demand_scale

            vehicle_type = 'EV' if is_ev else 'GV'
            paths_key = (origin, destination, vehicle_type)

            if paths_key not in self.od_paths or not self.od_paths[paths_key]:
                continue

            paths = self.od_paths[paths_key]

            # EV flow splitting (if EV)
            if is_ev:
                omega = self._compute_charging_need_ratio(origin, destination, time_step)
                charging_demand = omega * demand
                self.current_required_charging_demand += float(charging_demand)
                non_charging_demand = (1 - omega) * demand

                # Assign charging demand to paths with charging
                charging_paths = [p for p in paths if p.has_charging]
                if charging_paths:
                    self._assign_flow_to_paths(charging_paths, charging_demand)

                # Assign non-charging demand to paths without charging
                non_charging_paths = [p for p in paths if not p.has_charging]
                if non_charging_paths:
                    self._assign_flow_to_paths(non_charging_paths, non_charging_demand)
                elif charging_paths:
                    # If no non-charging paths, use charging paths
                    self._assign_flow_to_paths(charging_paths, non_charging_demand)
            else:
                # GV: use all available paths, and track GV flow separately
                self._assign_flow_to_paths(paths, demand, is_gv=True)
    
    def _sample_ev_individuals(self, time_step: int,
                               charging_prices: np.ndarray = None) -> None:
        """Deterministically sample this step's individual EV charge decisions.

        Per EV OD pair, draws ``ev_sample_size`` virtual vehicles (fixed seed
        -> reproducible): initial SOC ~ U[soc_min, soc_max], trip consumption
        from the free-flow trip length, remaining SOC on arrival. An EV must
        charge iff remaining SOC < safety floor; charge amount =
        (target_soc - remaining) * battery, reduced by a price response:
        expensive charging -> the driver charges less (charges only what is
        needed, defers the rest) — the demand-side response that gives the
        price instrument real leverage over charge energy. Aggregates into:
          - self._od_charge_ratio[(o,d)] : share of EVs that must charge
            (this replaces the old trip-length omega heuristic — the "should
            I charge?" decision is now an explicit SOC logic per vehicle)
          - self._od_avg_energy_kwh[(o,d)]: mean charge energy of those EVs
          - self.current_avg_energy_mwh : global mean charge energy, used for
            charging costs, service times and grid load (replaces fixed e_bar)
        """
        od = self.data_loader.od_pair_data
        if od is None:
            return
        # NOTE: the price response on charge energy is applied PER STATION
        # (see get_station_price_factors) — an EV that chose station s charges
        # less when s is expensive. A global mean-price factor here would
        # cancel out under differential pricing (mean stays at base).
        ratio: dict = {}
        avg_e: dict = {}
        for i in range(od.num_pairs):
            if od.is_ev[i] != 1:
                continue
            o, d = int(od.origin[i]), int(od.destination[i])
            rng = np.random.default_rng(
                self._episode_sample_seed + time_step * 131 + i * 17
            )
            paths = self.od_paths.get((o, d, 'EV'), [])
            # Toll-aware trip length: a toll raises the cost of toll-road paths,
            # EVs detour, and the LONGER detour trip consumes more energy —
            # more EVs must charge and each charges more. This is the aggregate
            # TN->PDN coupling channel (toll -> charge demand -> grid load ->
            # voltage), independent of station-shift effects. Expected free-flow
            # trip time under the softmin choice probabilities.
            if len(paths) > 1:
                costs = np.array([
                    sum(float(self.current_flows.link_costs[l]) for l in p.link_ids)
                    for p in paths
                ])
                times = np.array([p.free_flow_time for p in paths])
                logits = -self.lambda_cost * costs - self.lambda_time * times
                logits = logits - np.max(logits)
                probs = np.exp(logits) / np.sum(np.exp(logits))
                trip_min = float(np.sum(probs * times)) * 60.0
            else:
                trip_min = min(
                    (p.free_flow_time for p in paths), default=0.0
                ) * 60.0
            # Per-type sampling: SOC / battery / consumption differ by type.
            soc0_parts, batt_parts, cons_parts, need_parts, chg_parts = \
                [], [], [], [], []
            for ti, t in enumerate(self.ev_types):
                nt = max(1, int(round(t['share'] * self.ev_sample_size)))
                if ti == len(self.ev_types) - 1:
                    nt = self.ev_sample_size - sum(
                        max(1, int(round(x['share'] * self.ev_sample_size)))
                        for x in self.ev_types[:-1]
                    )
                battery = float(t.get('battery_kwh', self.ev_battery_kwh))
                energy = float(t.get('energy_per_km', self.ev_energy_per_km))
                soc0 = rng.uniform(
                    float(t['soc_min']), float(t['soc_max']), size=nt
                )
                trip_km = trip_min / 60.0 * self.ev_free_flow_speed_kmh
                consume = trip_km * energy
                remaining = soc0 - consume / battery
                need = remaining < self.ev_min_remaining_soc
                charge = np.clip(
                    (self.ev_target_soc - remaining) * battery, 0.0,
                    battery * 0.9,
                )
                soc0_parts.append(soc0); batt_parts.extend([battery]*nt)
                cons_parts.extend([consume]*nt)
                need_parts.append(need); chg_parts.append(charge)
            need = np.concatenate(need_parts)
            charge_kwh = np.concatenate(chg_parts)
            ratio[(o, d)] = float(np.mean(need))
            avg_e[(o, d)] = (
                float(np.mean(charge_kwh[need])) if np.any(need) else 0.0
            )
        self._od_charge_ratio = ratio
        self._od_avg_energy_kwh = avg_e
        nonzero = [v for v in avg_e.values() if v > 0]
        self.current_avg_energy_mwh = (
            float(np.mean(nonzero)) / 1000.0 if nonzero
            else self.current_avg_energy_mwh
        )

    def _compute_charging_need_ratio(self, origin: int, destination: int,
                                     time_step: int) -> float:
        """
        Ratio of EVs that need charging for this OD this step.

        Now returns the per-OD charge ratio from the individual SOC sampling
        (_sample_ev_individuals) — the "should I charge?" decision is an
        explicit state-of-charge logic per virtual vehicle, not a heuristic.
        Falls back to a trip-length heuristic if no sample is cached.
        """
        cached = getattr(self, '_od_charge_ratio', None)
        if cached and (origin, destination) in cached:
            return cached[(origin, destination)]

        # Fallback (no samples yet): trip-length heuristic.
        paths = self.od_paths.get((origin, destination, 'EV'), [])
        trip_min = (
            min((p.free_flow_time for p in paths), default=0.0) * 60.0
        )
        omega = 0.25 + 0.006 * trip_min
        return min(max(omega, 0.20), 0.85)
    
    def _assign_flow_to_paths(self, paths: List[PathInfo], demand: float,
                              is_gv: bool = False) -> None:
        """
        Assign flow to paths using softmin/logit model.
        
        Combines three user groups:
        - Cost-oriented: softmin based on monetary cost
        - Time-oriented: softmin based on travel time
        - Random: uniform distribution
        
        Args:
            paths: List of available paths
            demand: Total demand to assign
            is_gv: If True, also accumulate flow into gv_link_flows
        """
        if not paths or demand <= 0:
            return
        
        num_paths = len(paths)
        
        # Compute path costs and times
        path_costs = np.array([self._compute_path_cost(p) for p in paths])
        # EVs: amplify monetary cost (tolls + charging price) so TN/PDN price
        # signals materially change station choice (see self.ev_cost_weight).
        if not is_gv and self.ev_cost_weight != 1.0:
            path_costs = path_costs * self.ev_cost_weight
        path_times = np.array([self._compute_path_time(p) for p in paths])
        
        # Cost-oriented probability (softmin)
        if np.max(path_costs) - np.min(path_costs) > 1e-6:
            cost_logits = -self.lambda_cost * path_costs
            cost_logits = cost_logits - np.max(cost_logits)  # Numerical stability
            cost_probs = np.exp(cost_logits) / np.sum(np.exp(cost_logits))
        else:
            cost_probs = np.ones(num_paths) / num_paths
        
        # Time-oriented probability (softmin)
        if np.max(path_times) - np.min(path_times) > 1e-6:
            time_logits = -self.lambda_time * path_times
            time_logits = time_logits - np.max(time_logits)  # Numerical stability
            time_probs = np.exp(time_logits) / np.sum(np.exp(time_logits))
        else:
            time_probs = np.ones(num_paths) / num_paths
        
        # Random probability (uniform)
        random_probs = np.ones(num_paths) / num_paths
        
        # Combined probability
        combined_probs = (self.eta_cost * cost_probs + 
                         self.eta_time * time_probs + 
                         self.eta_random * random_probs)
        
        # Normalize
        combined_probs = combined_probs / np.sum(combined_probs)
        
        # Assign flow to links
        for k, path in enumerate(paths):
            path_flow = demand * combined_probs[k]
            for link_id in path.link_ids:
                self.current_flows.link_flows[link_id] += path_flow
                if is_gv:
                    self.current_flows.gv_link_flows[link_id] += path_flow
    
    def _compute_path_cost(self, path: PathInfo) -> float:
        """Compute total monetary cost of a path"""
        total_cost = 0.0
        for link_id in path.link_ids:
            total_cost += self.current_flows.link_costs[link_id]
        return total_cost
    
    def _compute_path_time(self, path: PathInfo) -> float:
        """Compute total travel time of a path"""
        total_time = 0.0
        for link_id in path.link_ids:
            total_time += self.current_flows.link_times[link_id]
        return total_time
    
    def _update_link_times(self) -> None:
        """
        Update link travel times based on current flows.
        Uses BPR function for regular links and M/G/K for charging links.
        """
        for link_id in range(self.num_links):
            link = self.links[link_id]
            flow = self.current_flows.link_flows[link_id]
            
            if link.link_type == 'regular':
                # BPR function: t = t0 * (1 + alpha * (x/c)^beta)
                self.current_flows.link_times[link_id] = self._bpr_time(
                    link.free_flow_time, flow,
                    self._effective_link_capacity(link_id)
                )
            
            elif link.link_type == 'charging':
                # M/G/K queuing model for service time. The effective service
                # time reflects PDN voltage derating (lower power -> longer
                # charge -> longer occupancy), so route choice sees it too.
                service_time = link.free_flow_time
                if link.fcs_id is not None and self.dynamic_station_queues:
                    service_time = self._station_service_time(int(link.fcs_id))
                num_servers = int(link.capacity) if link.capacity > 0 else 1

                # Total time = service time + waiting time
                waiting_time = self._mgk_waiting_time(flow, service_time, num_servers)
                # Queue-aware path choice: also include the BACKLOG waiting time
                # (vehicles already queued from previous steps). Without this,
                # station choice only sees this step's flow, so EVs keep
                # flocking to an already-congested station (all time-shortest
                # path) and the queue explodes. With it, a congested station
                # becomes slow and EVs distribute across stations.
                if link.fcs_id is not None and self.dynamic_station_queues:
                    station_id = int(link.fcs_id)
                    backlog = float(self.station_queue_vehicles[station_id])
                    service_rate = float(
                        self.station_service_capacity_rate[station_id]
                    )
                    if service_rate > 1e-9:
                        waiting_time += backlog / service_rate
                self.current_flows.link_times[link_id] = service_time + waiting_time
            
            else:
                # Other link types (bypass, return): use free flow time
                self.current_flows.link_times[link_id] = link.free_flow_time
    
    def _bpr_time(self, t0: float, flow: float, capacity: float) -> float:
        """
        Compute BPR (Bureau of Public Roads) travel time.
        
        t = t0 * (1 + alpha * (flow/capacity)^beta)
        
        Args:
            t0: Free flow time
            flow: Current flow
            capacity: Link capacity
            
        Returns:
            Travel time
        """
        if capacity <= 0:
            return t0
        
        ratio = flow / capacity
        t = t0 * (1 + self.bpr_alpha * (ratio ** self.bpr_beta))
        # Cap at a multiple of free-flow time. Beyond saturation a road
        # queues / spills back rather than yielding unbounded travel time; the
        # raw (flow/cap)^4 term would otherwise explode under extreme demand.
        if self.bpr_time_cap_mult > 0:
            t = min(t, t0 * self.bpr_time_cap_mult)
        return t
    
    def _mgk_waiting_time(self, arrival_rate: float, service_time: float, 
                          num_servers: int) -> float:
        """
        Approximate waiting time using M/G/K queuing model.
        
        Uses the approximation: W ≈ (ρ / (k * (1 - ρ/k))) * service_time
        where ρ = λ * service_time is the traffic intensity
        
        Args:
            arrival_rate: λ - arrival rate (vehicles/hour)
            service_time: Average service time (hours)
            num_servers: k - number of servers (chargers)
            
        Returns:
            Expected waiting time (hours)
        """
        if num_servers <= 0 or service_time <= 0:
            return 0.0
        
        # Traffic intensity
        rho = arrival_rate * service_time
        
        # Utilization per server
        utilization = rho / num_servers
        
        # If utilization >= 1, system is overloaded
        if utilization >= 0.95:
            # Cap waiting time at a maximum
            return service_time * 5  # Max 5x service time
        
        # M/G/K approximation (simplified Pollaczek-Khinchine formula extension)
        # For M/M/k: W_q ≈ (C(k,ρ) * service_time) / (k * (1 - ρ/k))
        # Simplified approximation:
        try:
            waiting_time = (utilization / (1 - utilization)) * service_time / num_servers
        except:
            waiting_time = 0.0
        
        return max(0.0, waiting_time)
    
    def _compute_congestion_index(self) -> float:
        """
        Compute overall congestion index.
        
        CL_i = 1 + 0.15 * (x_i / Q_i)^4
        
        Returns:
            Average congestion index across all regular links
        """
        total_cl = 0.0
        count = 0
        
        for i, link_id in enumerate(self.regular_link_ids):
            link = self.links[link_id]
            flow = self.current_flows.link_flows[link_id]
            
            cap_eff = self._effective_link_capacity(link_id)
            if cap_eff > 0:
                ratio = flow / cap_eff
                cl = 1 + 0.15 * (ratio ** 4)
                total_cl += cl
                count += 1
        
        return total_cl / count if count > 0 else 1.0
    
    def _compute_toll_revenue(self) -> float:
        """Compute total toll revenue"""
        revenue = 0.0
        for i, toll_link_id in enumerate(self.toll_link_ids):
            toll = self.current_tolls[i]
            flow = self.current_flows.link_flows[toll_link_id]
            revenue += toll * flow
        return revenue
    
    def get_observation(self) -> np.ndarray:
        """
        Get current observation [X_C, X_R] (+ per-station queue block if
        queue_observations is enabled — the queue is a cross-step backlog the
        agents must see for the state to be Markov). All observation channels
        remain in physical units; neural-network scaling belongs in the
        running normalizer, not in the environment state.

        Returns:
            Concatenated charging/regular link flows and queue vehicles
        """
        obs = [
            self.current_flows.charging_link_flows,
            self.current_flows.regular_link_flows,
        ]
        if self.queue_observations:
            obs.append(self.station_queue_vehicles.astype(np.float32))
        return np.concatenate(obs)

    def get_observation_dim(self) -> int:
        """Get dimension of observation space"""
        dim = len(self.charging_link_ids) + len(self.regular_link_ids)
        if self.queue_observations:
            dim += len(self.station_queue_vehicles)
        return dim
    
    def get_action_dim(self) -> int:
        """Get dimension of action space (number of toll links)"""
        return len(self.toll_link_ids)
    
    def get_station_price_factors(self) -> np.ndarray:
        """Per-station charge-energy factor from that station's price.

        Demand-side response: at an expensive station the EV charges only the
        strictly needed amount (deferring the rest), at a cheap station it
        charges fully. factor = clip(1 - beta*(p - base)/base, 0.2, 1.0).
        Used by the coupled env to scale station energy (grid load) and
        charging revenue; station choice itself already reacts to price via
        the softmin path cost.

        Per-station beta: stations on the corridor (mandatory long-trip
        charging) are price-INELASTIC (beta ~0 — those EVs must charge to
        finish their trip), while urban stations respond to price. This makes
        the instruments complementary: a uniform price cannot relieve
        corridor congestion (mandatory demand), only the TN toll can divert
        EVs to spare-capacity stations — so coordination genuinely requires
        both agents.
        """
        base_price = float(
            self.config.get('system', {}).get('base_price', 150.0)
        )
        beta = getattr(self, 'ev_price_response_beta', 0.0)
        corridor = set(getattr(self, 'ev_price_inelastic_stations', []))
        prices = np.asarray(self.current_charging_prices, dtype=np.float64)
        if len(prices) == 0:
            return np.ones(1)
        factors = np.ones_like(prices)
        for s in range(len(prices)):
            b = 0.1 if s in corridor else beta
            factors[s] = 1.0 - b * (prices[s] - base_price) / base_price
        return np.clip(factors, 0.2, 1.0)

    def get_charging_demand(self) -> np.ndarray:
        """
        Get charging demand at each FCS (for coupling with power grid).

        With dynamic queues, this returns the actually-served vehicle rate
        (capped by per-station plug capacity), so the PDN load reflects real
        charging, not all arrivals. Without queues it returns raw arrivals.
        """
        if self.dynamic_station_queues:
            return np.asarray(
                self.station_served_rate, dtype=np.float32
            ).copy()

        fcs_data = self.data_loader.fcs_data
        num_fcs = fcs_data.num_stations

        charging_demand = np.zeros(num_fcs, dtype=np.float32)

        for i, charging_link_id in enumerate(self.charging_link_ids):
            link = self.links[charging_link_id]
            if link.fcs_id is not None:
                charging_demand[link.fcs_id] += self.current_flows.link_flows[charging_link_id]

        return charging_demand
    
    def get_congestion_costs(self) -> Tuple[np.ndarray, float]:
        """
        Get congestion costs for reward computation.
        
        Congestion cost = Σ (congestion_delay_i × free_flow_time_i)
        where congestion_delay = 0.15 * (flow/capacity)^4 (BPR delay factor)
        
        Note: We compute only the EXTRA delay due to congestion, not the total travel time.
        Standard BPR: travel_time = ta0 × [1 + 0.15 × (v/c)^4]
        Congestion delay: delay = ta0 × [0.15 × (v/c)^4]  (removing baseline 1.0)
        
        Returns:
            link_congestion_cost: Congestion delay (hours) for each regular link
            total_congestion_cost: Sum of congestion delays (hours)
        """
        link_congestion_cost = np.zeros(len(self.regular_link_ids), dtype=np.float32)
        
        for i, link_id in enumerate(self.regular_link_ids):
            link = self.links[link_id]
            flow = self.current_flows.link_flows[link_id]
            ta0 = link.free_flow_time  # Already in hours
            
            cap_eff = self._effective_link_capacity(link_id)
            if cap_eff > 0:
                ratio = flow / cap_eff
                # Only compute the EXTRA delay due to congestion (remove baseline 1.0)
                congestion_delay_factor = 0.15 * (ratio ** 4)
            else:
                congestion_delay_factor = 0.0
            
            # Congestion cost = delay_factor × free_flow_time
            # Unit: (dimensionless) × (hours) = hours
            link_congestion_cost[i] = congestion_delay_factor * ta0
        
        # Total congestion cost (hours)
        # Will be multiplied by μ ($/hour) in reward computation
        total_congestion_cost = np.sum(link_congestion_cost)
        
        return link_congestion_cost, total_congestion_cost
    
    def get_gv_carbon_emission(self) -> float:
        """
        Compute carbon emission from gasoline vehicles (GV) on regular links.
        
        For each regular link:
        1. Congestion Level: CL = 1 + 0.15 * (total_flow/capacity)^4
           (all vehicles—GV and EV—contribute to congestion)
        2. Actual Speed: v = free_flow_speed / CL  (km/h)
        3. Emission Factor: EF = (-0.3*v + 17.9) / (0.1*v + 3.7)  (kg CO2/km)
        4. Link Distance: d = free_flow_speed * free_flow_time  (km)
        5. Link Emission: gv_flow * EF * d  (kg CO2)
           (only GV vehicles produce tailpipe emissions; EVs are zero-emission)
        
        Free-flow speeds by road type:
        - Type 1, 2, 3: 50 km/h
        - Type 4: 35 km/h
        
        Returns:
            Total GV carbon emission (tons CO2)
        """
        # Free-flow speed by road type (km/h)
        free_flow_speeds = {1: 50.0, 2: 50.0, 3: 50.0, 4: 35.0}
        
        total_emission_g = 0.0  # g CO2
        
        for link_id in self.regular_link_ids:
            link = self.links[link_id]
            total_flow = self.current_flows.link_flows[link_id]  # GV + EV
            gv_flow = self.current_flows.gv_link_flows[link_id]  # GV only
            
            # Skip if no GV flow on this link
            if gv_flow <= 0:
                continue
            
            # Get road type from original link data
            if link.original_link_id is not None:
                road_type = int(self.data_loader.tn_link_data.road_type[link.original_link_id])
            else:
                road_type = 1  # Default
            
            # Free-flow speed (km/h)
            v0 = free_flow_speeds.get(road_type, 50.0)
            
            # Congestion level: CL uses TOTAL flow (all vehicles cause congestion)
            cap_eff = self._effective_link_capacity(link_id)
            if cap_eff > 0:
                cl = 1.0 + 0.15 * (total_flow / cap_eff) ** 4
            else:
                cl = 1.0
            
            # Actual speed: v = v0 / CL
            v = v0 / cl
            
            # Emission factor: EF = (-0.3*v + 17.9) / (0.1*v + 3.7)  (kg CO2/km)
            # Note: The formula gives kg/km, convert to g/km by multiplying 1000
            ef_kg = (-0.3 * v + 17.9) / (0.1 * v + 3.7)
            ef_g = ef_kg * 1000  # Convert kg/km to g/km
            
            # Link distance: d = v0 * t0  (km)
            # free_flow_time is in hours
            distance = v0 * link.free_flow_time
            
            # Emission for this link: GV_flow * EF * distance
            # Only GV vehicles produce tailpipe CO2 emissions
            link_emission = gv_flow * ef_g * distance
            
            total_emission_g += link_emission
        
        # Convert from g to tons (1 ton = 1,000,000 g)
        total_emission_tons = total_emission_g / 1_000_000.0
        
        return total_emission_tons
