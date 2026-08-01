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
        self.queue_observation_scale = float(
            traffic_config.get('queue_observation_scale', 20.0)
        )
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
                all_node_paths_charging = list(nx.shortest_simple_paths(
                    simple_graph_charging, origin_mapped, dest_mapped, weight='free_flow_time'
                ))[:self.k_paths * 2]
                
                for node_path in all_node_paths_charging:
                    if len(paths) >= self.k_paths:
                        break
                    
                    # Convert with charging enabled (will charge at first FCS)
                    path_info = self._convert_node_path_to_link_path(node_path, include_charging=True)
                    if path_info is not None and path_info.has_charging:
                        paths.append(path_info)
                
                # Also add some non-charging paths for EV (bypass all FCS)
                simple_graph_bypass = self._create_path_finding_graph(include_charging=False)
                all_node_paths_bypass = list(nx.shortest_simple_paths(
                    simple_graph_bypass, origin_mapped, dest_mapped, weight='free_flow_time'
                ))[:self.k_paths]
                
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
                all_node_paths = list(nx.shortest_simple_paths(
                    simple_graph, origin_mapped, dest_mapped, weight='free_flow_time'
                ))[:self.k_paths * 3]
                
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

        return self.get_observation()
    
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
        
        # Update link costs based on tolls
        self._update_link_costs()
        
        # Compute flow assignment
        self._compute_flow_assignment(time_step)

        # Update link times based on flows
        self._update_link_times()

        # Advance finite-capacity FCS queues (price action: m_s == 1, so the
        # service cap is the fixed installed plug capacity). This determines
        # actually-served EVs vs queued/unserved, which feeds the PDN load and
        # the unserved/queue reward terms.
        if self.dynamic_station_queues:
            self._update_station_queues()

        # Get observation
        obs = self.get_observation()

        # Compute additional info
        info = {
            'total_flow': np.sum(self.current_flows.link_flows),
            'avg_travel_time': np.mean(self.current_flows.link_times),
            # Total system travel time = sum_link flow * travel_time (ITSO objective).
            'total_travel_time': float(np.sum(
                self.current_flows.link_flows * self.current_flows.link_times)),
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
    
    def _update_station_queues(self) -> None:
        """Advance finite-capacity FCS queues by one decision interval.

        Charging-link flow is an arrival rate (vehicle/hour). Each station with
        ``plugs`` (scaled) and service time ``s`` has service rate ``plugs/s``.
        Under price action there is no PDN capacity multiplier, so the cap is
        the fixed installed plug capacity. Power demand is based on the
        actually-served rate, not all arriving or deferred EVs.
        """
        arrivals = np.zeros_like(self.station_queue_vehicles)
        for charging_link_id in self.charging_link_ids:
            link = self.links[charging_link_id]
            if link.fcs_id is not None:
                arrivals[int(link.fcs_id)] += float(
                    self.current_flows.link_flows[charging_link_id]
                )

        dt = self.time_resolution
        served = np.zeros_like(arrivals)
        waiting = np.zeros_like(arrivals)
        for station_id in range(arrivals.size):
            service_time = float(
                self.data_loader.fcs_data.service_time[station_id]
            )
            plugs = max(
                float(self.data_loader.fcs_data.capacity[station_id])
                * self.station_capacity_scale,
                1.0,
            )
            # Fixed installed capacity (price action: m_s == 1).
            service_rate = plugs / max(service_time, 1.0e-9)
            self.station_service_capacity_rate[station_id] = service_rate
            queue_before = float(self.station_queue_vehicles[station_id])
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

        self.station_arrival_rate = arrivals
        self.station_served_rate = served
        self.station_waiting_hours = waiting

    def apply_pdn_service_caps(self, caps_veh_h: np.ndarray) -> None:
        """Impose per-station service caps derived from PDN voltage headroom.

        When the grid cannot support a station's charging load (node voltage
        below limit), the PDN restricts how many EVs that station may serve.
        The refused EVs return to the station queue (carry to the next step or
        become unserved). This is the PDN->TN half of the bidirectional EV-
        charging coupling. Only active with dynamic_station_queues.
        """
        if not self.dynamic_station_queues:
            return
        caps = np.asarray(caps_veh_h, dtype=np.float64)
        refused = np.maximum(self.station_served_rate - caps, 0.0)
        self.station_served_rate = np.minimum(self.station_served_rate, caps)
        # Refused EVs go back into the queue (stateful debt -> future serving
        # or terminal unserved).
        self.station_queue_vehicles = (
            self.station_queue_vehicles + refused * self.time_resolution
        )
        self.current_pdn_refused_rate = refused

    def _update_link_costs(self) -> None:
        """Update link monetary costs based on current tolls"""
        self.current_flows.link_costs = np.zeros(self.num_links, dtype=np.float32)
        
        # Set toll costs
        for i, toll_link_id in enumerate(self.toll_link_ids):
            self.current_flows.link_costs[toll_link_id] = self.current_tolls[i]
        
        # Set charging costs (based on charging price and fixed energy consumption)
        e_bar = self.config.get('environment', {}).get('coupling_constant', 0.05)  # MWh
        for i, charging_link_id in enumerate(self.charging_link_ids):
            link = self.links[charging_link_id]
            if link.fcs_id is not None:
                price = self.current_charging_prices[link.fcs_id]
                self.current_flows.link_costs[charging_link_id] = price * e_bar
    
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
        for i in range(od_data.num_pairs):
            origin = od_data.origin[i]
            destination = od_data.destination[i]
            demand = od_data.demand[i]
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
    
    def _compute_charging_need_ratio(self, origin: int, destination: int, 
                                     time_step: int) -> float:
        """
        Compute the ratio of EVs that need charging.
        
        This is a simplified model - in reality would depend on SOC distribution.
        
        Args:
            origin: Origin node
            destination: Destination node
            time_step: Current time step
            
        Returns:
            omega: Ratio of EVs needing charging [0, 1]
        """
        # Trip-length-based charging need: the longer the trip, the larger the
        # share of EVs whose state-of-charge requires a fast-charging stop.
        # Uses the OD's shortest free-flow path time as the distance proxy.
        paths = self.od_paths.get((origin, destination, 'EV'), [])
        trip_min = (
            min((p.free_flow_time for p in paths), default=0.0) * 60.0
        )
        omega = 0.15 + 0.004 * trip_min  # base 15% + scales with trip length
        omega = min(max(omega, 0.10), 0.70)
        # Mild commute-peak uplift (more charging demand in rush hours).
        hour = (time_step // 4) % 24
        if hour in (7, 8, 17, 18):
            omega *= 1.2
        return min(omega, 0.95)
    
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
                    link.free_flow_time, flow, link.capacity
                )
            
            elif link.link_type == 'charging':
                # M/G/K queuing model for service time
                service_time = link.free_flow_time
                num_servers = int(link.capacity) if link.capacity > 0 else 1
                
                # Total time = service time + waiting time
                waiting_time = self._mgk_waiting_time(flow, service_time, num_servers)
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
            
            if link.capacity > 0:
                ratio = flow / link.capacity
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
        Get current observation [X_C, X_R].
        
        Returns:
            Concatenated charging and regular link flows
        """
        return np.concatenate([
            self.current_flows.charging_link_flows,
            self.current_flows.regular_link_flows
        ])
    
    def get_observation_dim(self) -> int:
        """Get dimension of observation space"""
        return len(self.charging_link_ids) + len(self.regular_link_ids)
    
    def get_action_dim(self) -> int:
        """Get dimension of action space (number of toll links)"""
        return len(self.toll_link_ids)
    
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
            
            if link.capacity > 0:
                ratio = flow / link.capacity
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
            if link.capacity > 0:
                cl = 1.0 + 0.15 * (total_flow / link.capacity) ** 4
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
