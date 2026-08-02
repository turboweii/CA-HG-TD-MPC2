"""
Data Loader Module
Handles loading and preprocessing of all CSV data files.
Builds the extended traffic network graph with Regular/Charging/Bypass links.
"""

import pandas as pd
import numpy as np
import networkx as nx
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class SystemConfig:
    """System configuration for per-unit conversion"""
    base_mva: float = 10.0  # MVA
    base_kv: float = 12.66  # kV
    base_price: float = 150.0  # $/MWh
    
    @property
    def base_impedance(self) -> float:
        """Base impedance in ohms"""
        return (self.base_kv ** 2) / self.base_mva
    
    @property
    def base_current(self) -> float:
        """Base current in kA"""
        return self.base_mva / (np.sqrt(3) * self.base_kv)


@dataclass
class BranchData:
    """Power grid branch data"""
    from_node: np.ndarray
    to_node: np.ndarray
    r_pu: np.ndarray  # resistance in per-unit
    x_pu: np.ndarray  # reactance in per-unit
    num_branches: int = 0
    
    def __post_init__(self):
        self.num_branches = len(self.from_node)


@dataclass
class GeneratorData:
    """Generator data"""
    node: np.ndarray
    p_min: np.ndarray  # MW -> per-unit
    p_max: np.ndarray  # MW -> per-unit
    q_min: np.ndarray  # MVar -> per-unit
    q_max: np.ndarray  # MVar -> per-unit
    cost_a: np.ndarray  # quadratic cost coefficient
    cost_b: np.ndarray  # linear cost coefficient
    num_generators: int = 0
    
    def __post_init__(self):
        self.num_generators = len(self.node)


@dataclass
class FCSData:
    """Fast Charging Station data"""
    tn_node: np.ndarray  # traffic network node
    pdn_node: np.ndarray  # power distribution network node
    service_time: np.ndarray  # hours (converted from minutes)
    capacity: np.ndarray  # number of chargers
    num_stations: int = 0
    
    def __post_init__(self):
        self.num_stations = len(self.tn_node)


@dataclass
class ODPairData:
    """OD pair demand data"""
    origin: np.ndarray
    destination: np.ndarray
    demand: np.ndarray  # number of vehicles (base demand)
    is_ev: np.ndarray  # 1 for EV, 0 for GV
    num_pairs: int = 0
    base_demand: np.ndarray = None  # Store original base demand
    
    def __post_init__(self):
        self.num_pairs = len(self.origin)
        if self.base_demand is None:
            self.base_demand = self.demand.copy()  # Keep original
    
    def get_ev_pairs(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get EV OD pairs"""
        mask = self.is_ev == 1
        return self.origin[mask], self.destination[mask], self.demand[mask]
    
    def get_gv_pairs(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get GV OD pairs"""
        mask = self.is_ev == 0
        return self.origin[mask], self.destination[mask], self.demand[mask]


@dataclass
class TNLinkData:
    """Traffic network link data"""
    from_node: np.ndarray
    to_node: np.ndarray
    capacity: np.ndarray  # vehicles per hour
    free_flow_time: np.ndarray  # hours (converted from minutes)
    road_type: np.ndarray  # 1-4
    num_links: int = 0
    
    def __post_init__(self):
        self.num_links = len(self.from_node)


@dataclass
class RenewableData:
    """Renewable (PV/WT) generation data"""
    node: List[int]  # PDN nodes with renewable sources
    generation: np.ndarray  # 96-step generation profile in MW (15-min resolution)
    source_names: List[str] = field(default_factory=list)  # Names like 'WT1', 'PV1', etc.
    num_sources: int = 0
    wt_indices: List[int] = field(default_factory=list)  # Indices of wind turbines
    pv_indices: List[int] = field(default_factory=list)  # Indices of PV systems
    
    def __post_init__(self):
        self.num_sources = len(self.node)
        # Identify WT and PV indices if not already set
        if not self.wt_indices and not self.pv_indices and self.source_names:
            for i, name in enumerate(self.source_names):
                if name.upper().startswith('WT'):
                    self.wt_indices.append(i)
                elif name.upper().startswith('PV'):
                    self.pv_indices.append(i)


@dataclass
class MarketPriceData:
    """Wholesale market electricity price data"""
    price: np.ndarray  # 96-step price profile ($/MWh, 15-min resolution)


@dataclass
class HouseholdLoadData:
    """Household load data for all buses"""
    bus_indices: np.ndarray  # Bus indices
    p_load: np.ndarray  # Active power load (num_buses x 96) in MW (15-min resolution)
    q_load: np.ndarray  # Reactive power load (num_buses x 96) in MVar (15-min resolution)
    num_buses: int = 0
    
    def __post_init__(self):
        self.num_buses = len(self.bus_indices)


@dataclass
class MainGridCarbonData:
    """Main grid carbon intensity data"""
    intensity: np.ndarray  # 96-step carbon intensity (ton/MWh, 15-min resolution)


@dataclass
class ExtendedLink:
    """Extended link in traffic network"""
    from_node: any  # Can be int or str (e.g., "4_in", "4_out")
    to_node: any    # Can be int or str
    link_type: str  # 'regular', 'charging', 'bypass'
    free_flow_time: float  # hours
    capacity: float  # vehicles per hour
    fcs_id: Optional[int] = None  # FCS ID if charging link
    original_link_id: Optional[int] = None
    edge_key: int = 0  # Key for MultiDiGraph parallel edges


class DataLoader:
    """
    Data Loader for FL-SAC project.
    Loads and preprocesses all CSV data files.
    """
    
    def __init__(self, data_dir: str, config: Optional[SystemConfig] = None, 
                 env_config: Optional[dict] = None):
        """
        Initialize data loader.
        
        Args:
            data_dir: Path to data directory
            config: System configuration for per-unit conversion
            env_config: Environment configuration dict (for PV/WT node assignments)
        """
        self.data_dir = Path(data_dir)
        self.config = config or SystemConfig()
        self.env_config = env_config or {}  # Store environment config for node assignments
        
        # Data containers
        self.branch_data: Optional[BranchData] = None
        self.generator_data: Optional[GeneratorData] = None
        self.fcs_data: Optional[FCSData] = None
        self.od_pair_data: Optional[ODPairData] = None
        self.tn_link_data: Optional[TNLinkData] = None
        self.renewable_data: Optional[RenewableData] = None
        self.market_price_data: Optional[MarketPriceData] = None
        self.household_load_data: Optional[HouseholdLoadData] = None
        self.main_grid_carbon_data: Optional[MainGridCarbonData] = None
        
        # Extended traffic network
        self.extended_graph: Optional[nx.MultiDiGraph] = None
        self.extended_links: List[ExtendedLink] = []
        self.charging_link_ids: List[int] = []
        self.bypass_link_ids: List[int] = []
        self.regular_link_ids: List[int] = []
        self.toll_link_ids: List[int] = []  # Links with congestion toll
        
        # Node mapping for extended graph
        # For FCS nodes: node -> {'in': 'node_in', 'out': 'node_out'}
        # For non-FCS nodes: node -> {'in': node, 'out': node}
        self.node_map: Dict[int, Dict[str, any]] = {}
        
        # Mappings
        self.fcs_tn_to_pdn: Dict[int, int] = {}  # TN node -> PDN node
        self.pdn_to_fcs: Dict[int, int] = {}  # PDN node -> FCS index
    
    def load_all(self) -> None:
        """Load all data files"""
        self.load_branch_data()
        self.load_generator_data()
        self.load_fcs_data()
        self.load_od_pair_data()
        self.load_tn_link_data()
        self.load_renewable_data()
        self.load_market_price_data()
        self.load_household_load_data()
        self.load_main_grid_carbon_data()
        self.build_extended_graph()
        # Allow top_k toll links to be configured via env_config
        toll_top_k = self.env_config.get('traffic', {}).get('toll_top_k', 5)
        toll_symmetric = self.env_config.get('traffic', {}).get('toll_symmetric', False)
        self.identify_toll_links(top_k=toll_top_k, symmetric=toll_symmetric)
    
    def load_branch_data(self) -> BranchData:
        """Load power grid branch data from branch.csv"""
        df = pd.read_csv(self.data_dir / 'branch.csv')
        
        # Column names: line1, line2, r, x
        from_node = df['line1'].values.astype(int)
        to_node = df['line2'].values.astype(int)
        r = df['r'].values.astype(float)
        x = df['x'].values.astype(float)

        # Convert to per-unit on the base_mva used by the power-flow solver.
        # branch.csv values (e.g. branch 1-2 r=0.000922) are ~10x too small for
        # the 10 MVA / 12.66 kV base used here (standard IEEE-33 r=0.00922 on a
        # 10 MVA base). Without this correction the voltage drop is negligible
        # (~0.005 pu) and the [0.95, 1.05] voltage constraint can never bind.
        # Configurable per dataset: the 141-bus data has ~4x smaller r than
        # 33-bus, which makes voltage insensitive to load and kills the
        # coordination value (no station is voltage-fragile); a larger scale
        # models long suburban feeder runs (physically: weak-end nodes).
        branch_scale = float(
            self.env_config.get('power_grid', {}).get('branch_scale', 10.0)
        )
        r_pu = r * branch_scale
        x_pu = x * branch_scale
        
        self.branch_data = BranchData(
            from_node=from_node,
            to_node=to_node,
            r_pu=r_pu,
            x_pu=x_pu
        )
        return self.branch_data
    
    def load_generator_data(self) -> GeneratorData:
        """Load generator data from generator.csv"""
        df = pd.read_csv(self.data_dir / 'generator.csv')
        
        # Column names: NO, node, pmin, pmax, qmin, qmax, ai, bi
        node = df['node'].values.astype(int)
        p_min = df['pmin'].values.astype(float)
        p_max = df['pmax'].values.astype(float)
        q_min = df['qmin'].values.astype(float)
        q_max = df['qmax'].values.astype(float)
        cost_a = df['ai'].values.astype(float)
        cost_b = df['bi'].values.astype(float)
        
        # Convert power to per-unit
        p_min_pu = p_min / self.config.base_mva
        p_max_pu = p_max / self.config.base_mva
        q_min_pu = q_min / self.config.base_mva
        q_max_pu = q_max / self.config.base_mva
        
        self.generator_data = GeneratorData(
            node=node,
            p_min=p_min_pu,
            p_max=p_max_pu,
            q_min=q_min_pu,
            q_max=q_max_pu,
            cost_a=cost_a,
            cost_b=cost_b
        )
        return self.generator_data
    
    def load_fcs_data(self) -> FCSData:
        """Load fast charging station data from FCS.csv"""
        df = pd.read_csv(self.data_dir / 'FCS.csv')
        
        # Column names: TN_node, time, capcity, PDN_node
        tn_node = df['TN_node'].values.astype(int)
        service_time_min = df['time'].values.astype(float)
        capacity = df['capcity'].values.astype(int)  # Note: typo in CSV
        pdn_node = df['PDN_node'].values.astype(int)

        # Optional override of the FCS -> PDN node attachment. By default the
        # CSV attaches stations near the substation (strong nodes), which
        # weakens the EV-load -> voltage coupling. Overriding to weak (high
        # cumulative resistance) nodes makes the same charging load produce a
        # much larger voltage drop, activating the PDN service-cap coupling.
        override = self.env_config.get('power_grid', {}).get(
            'fcs_pdn_nodes_override')
        if override:
            override = [int(n) for n in override]
            if len(override) != len(pdn_node):
                raise ValueError(
                    f"fcs_pdn_nodes_override length {len(override)} != "
                    f"num stations {len(pdn_node)}")
            pdn_node = np.asarray(override, dtype=int)
        
        # Convert time from minutes to hours
        service_time_hours = service_time_min / 60.0
        
        self.fcs_data = FCSData(
            tn_node=tn_node,
            pdn_node=pdn_node,
            service_time=service_time_hours,
            capacity=capacity
        )
        
        # Build mappings (uses the possibly-overridden pdn_node; FCSData above
        # was already constructed with it).
        for i, (tn, pdn) in enumerate(zip(tn_node, pdn_node)):
            self.fcs_tn_to_pdn[tn] = pdn
            self.pdn_to_fcs[pdn] = i
        
        return self.fcs_data
    
    def load_od_pair_data(self) -> ODPairData:
        """Load OD pair demand data from OD_pair.csv"""
        df = pd.read_csv(self.data_dir / 'OD_pair.csv')
        
        # Column names: O, D, qrs, GV0/EV1
        origin = df['O'].values.astype(int)
        destination = df['D'].values.astype(int)
        demand = df['qrs'].values.astype(float)
        is_ev = df['GV0/EV1'].values.astype(int)
        
        self.od_pair_data = ODPairData(
            origin=origin,
            destination=destination,
            demand=demand,
            is_ev=is_ev
        )
        return self.od_pair_data
    
    def load_tn_link_data(self) -> TNLinkData:
        """Load traffic network link data from TN_link.csv"""
        df = pd.read_csv(self.data_dir / 'TN_link.csv')
        
        # Column names: link1, link2, ca, ta0, road_type
        from_node = df['link1'].values.astype(int)
        to_node = df['link2'].values.astype(int)
        capacity = df['ca'].values.astype(float)
        free_flow_time_min = df['ta0'].values.astype(float)
        road_type = df['road_type'].values.astype(int)
        
        # Convert time from minutes to hours
        free_flow_time_hours = free_flow_time_min / 60.0
        
        self.tn_link_data = TNLinkData(
            from_node=from_node,
            to_node=to_node,
            capacity=capacity,
            free_flow_time=free_flow_time_hours,
            road_type=road_type
        )
        return self.tn_link_data
    
    def load_renewable_data(self) -> RenewableData:
        """Load renewable (PV/WT) generation data from renewable.csv
        
        Supports both original format (2 PV only) and scalability format (WT + PV).
        Node assignments come from env_config['power_grid']['pv_nodes'] and 
        env_config['power_grid']['wt_nodes'], or use defaults.
        """
        df = pd.read_csv(self.data_dir / 'renewable.csv')
        
        # Detect renewable source names from the first column
        # Skip header row (index 0) which contains 'time' or similar
        source_names = []
        source_indices = []  # Row indices in DataFrame for data extraction
        
        for i in range(1, len(df)):
            name = str(df.iloc[i, 0]).strip()
            # Check if it's a valid source name (WT* or PV*)
            if name.upper().startswith(('WT', 'PV')):
                source_names.append(name)
                source_indices.append(i)
        
        num_sources = len(source_names)
        
        if num_sources == 0:
            print("Warning: No renewable sources found in renewable.csv. Using defaults.")
            # Fallback to original hardcoded values
            pv_nodes = [9, 12]
            generation_mw = df.iloc[1:3, 1:97].values.astype(float)
            self.renewable_data = RenewableData(
                node=pv_nodes,
                generation=generation_mw,
                source_names=['PV1', 'PV2']
            )
            return self.renewable_data
        
        # Extract generation profiles for detected sources
        generation_mw = df.iloc[source_indices, 1:97].values.astype(float)
        
        # Identify WT and PV indices
        wt_indices = []
        pv_indices = []
        for i, name in enumerate(source_names):
            if name.upper().startswith('WT'):
                wt_indices.append(i)
            elif name.upper().startswith('PV'):
                pv_indices.append(i)
        
        # Get node assignments from config
        power_config = self.env_config.get('power_grid', {})
        wt_nodes = power_config.get('wt_nodes', [])
        pv_nodes = power_config.get('pv_nodes', [])
        
        # Build node list matching the order of sources
        # If no config provided, use defaults or generator nodes
        nodes = []
        wt_idx = 0
        pv_idx = 0
        
        for i, name in enumerate(source_names):
            if name.upper().startswith('WT'):
                if wt_idx < len(wt_nodes):
                    nodes.append(wt_nodes[wt_idx])
                    wt_idx += 1
                else:
                    # Default: use node index + some offset
                    nodes.append(10 + i)
            elif name.upper().startswith('PV'):
                if pv_idx < len(pv_nodes):
                    nodes.append(pv_nodes[pv_idx])
                    pv_idx += 1
                else:
                    # Default: use original defaults [9, 12] or generic
                    default_pv = [9, 12]
                    if pv_idx < len(default_pv):
                        nodes.append(default_pv[pv_idx])
                    else:
                        nodes.append(10 + i)
                    pv_idx += 1
        
        print(f"Loaded {num_sources} renewable sources: {source_names}")
        print(f"  WT count: {len(wt_indices)}, PV count: {len(pv_indices)}")
        print(f"  Node assignments: {nodes}")
        
        self.renewable_data = RenewableData(
            node=nodes,
            generation=generation_mw,
            source_names=source_names,
            wt_indices=wt_indices,
            pv_indices=pv_indices
        )
        return self.renewable_data
    
    def load_market_price_data(self) -> MarketPriceData:
        """Load wholesale market electricity price from market_price.csv"""
        try:
            df = pd.read_csv(self.data_dir / 'market_price.csv')
            # Second row contains the price data (96 time steps, 15-min resolution)
            price = df.iloc[0, 1:97].values.astype(float)
            self.market_price_data = MarketPriceData(price=price)
        except FileNotFoundError:
            print("Warning: market_price.csv not found. Using default price.")
            # Default price: constant 50 $/MWh for 96 time steps
            self.market_price_data = MarketPriceData(price=np.ones(96) * 50.0)
        return self.market_price_data
    
    def load_household_load_data(self) -> HouseholdLoadData:
        """Load household P and Q load data from household_P.csv and household_Q.csv
        
        Unit conversion is controlled by env_config['power_grid']['load_data_unit']:
        - 'KW': Data is in KW, will be converted to MW (default, for original data)
        - 'MW': Data is already in MW, no conversion (for scalability data)
        """
        try:
            df_p = pd.read_csv(self.data_dir / 'household_P.csv')
            df_q = pd.read_csv(self.data_dir / 'household_Q.csv')
            
            # First column is bus index, columns 1-96 are 15-min data
            bus_indices = df_p.iloc[:, 0].values.astype(int)
            
            # Get raw load data
            p_load_raw = df_p.iloc[:, 1:97].values.astype(float)
            q_load_raw = df_q.iloc[:, 1:97].values.astype(float)
            
            # Check unit configuration
            power_config = self.env_config.get('power_grid', {})
            load_unit = power_config.get('load_data_unit', 'KW').upper()
            
            if load_unit == 'MW':
                # Data is already in MW, no conversion needed
                p_load_mw = p_load_raw
                q_load_mw = q_load_raw
                print(f"Household load data loaded in MW (no conversion)")
            else:
                # Data is in KW, convert to MW (default behavior)
                p_load_mw = p_load_raw / 1000.0
                q_load_mw = q_load_raw / 1000.0
                print(f"Household load data loaded in KW, converted to MW")
            
            print(f"  Total P load range: {p_load_mw.sum(axis=0).min():.3f} - {p_load_mw.sum(axis=0).max():.3f} MW")
            
            self.household_load_data = HouseholdLoadData(
                bus_indices=bus_indices,
                p_load=p_load_mw,
                q_load=q_load_mw
            )
        except FileNotFoundError:
            print("Warning: household_P.csv or household_Q.csv not found. Using default load.")
            # Default: 20 buses with 0.1 MW base load for 96 time steps
            bus_indices = np.arange(1, 21)
            p_load_mw = np.ones((20, 96)) * 0.1
            q_load_mw = np.ones((20, 96)) * 0.05
            self.household_load_data = HouseholdLoadData(
                bus_indices=bus_indices,
                p_load=p_load_mw,
                q_load=q_load_mw
            )
        return self.household_load_data
    
    def load_main_grid_carbon_data(self) -> MainGridCarbonData:
        """Load main grid carbon intensity from main_grid_carbon.csv"""
        try:
            df = pd.read_csv(self.data_dir / 'main_grid_carbon.csv')
            # Second row contains the carbon intensity data (96 time steps, 15-min resolution)
            intensity = df.iloc[0, 1:97].values.astype(float)
            self.main_grid_carbon_data = MainGridCarbonData(intensity=intensity)
        except FileNotFoundError:
            print("Warning: main_grid_carbon.csv not found. Using default carbon intensity.")
            # Default: constant 0.5 ton/MWh for 96 time steps
            self.main_grid_carbon_data = MainGridCarbonData(intensity=np.ones(96) * 0.5)
        return self.main_grid_carbon_data
    
    def build_extended_graph(self) -> nx.MultiDiGraph:
        """
        Build extended traffic network graph with node splitting for FCS nodes.
        
        Following the paper's approach:
        1. Split each FCS node n into n_in and n_out
        2. Redirect incoming edges to n_in, outgoing edges from n_out
        3. Add Bypass Link (n_in -> n_out, cost=0)
        4. Add Charging Link (n_in -> n_out, cost=charging_time)
        
        Uses MultiDiGraph to support parallel edges (bypass and charging).
        """
        if self.tn_link_data is None or self.fcs_data is None:
            raise ValueError("Must load TN link and FCS data first")
        
        # Use MultiDiGraph to support parallel edges
        self.extended_graph = nx.MultiDiGraph()
        self.extended_links = []
        self.charging_link_ids = []
        self.bypass_link_ids = []
        self.regular_link_ids = []
        link_id = 0
        
        # Get FCS node set
        fcs_nodes = set(self.fcs_data.tn_node)
        
        # Get all unique nodes from the original network
        all_nodes = set(self.tn_link_data.from_node) | set(self.tn_link_data.to_node)
        
        # Step 1: Create node mapping (node splitting)
        self.node_map = {}
        for node in all_nodes:
            if node in fcs_nodes:
                # FCS node: split into in and out
                node_in = f"{node}_in"
                node_out = f"{node}_out"
                self.node_map[node] = {'in': node_in, 'out': node_out}
                # Add nodes to graph
                self.extended_graph.add_node(node_in, original_node=node, node_type='fcs_in')
                self.extended_graph.add_node(node_out, original_node=node, node_type='fcs_out')
            else:
                # Non-FCS node: in and out are the same
                self.node_map[node] = {'in': node, 'out': node}
                self.extended_graph.add_node(node, original_node=node, node_type='regular')
        
        # Step 2: Add regular links with proper redirection
        # Note: The CSV file may already contain bidirectional links
        # We add only one direction per row
        for i in range(self.tn_link_data.num_links):
            orig_from = self.tn_link_data.from_node[i]
            orig_to = self.tn_link_data.to_node[i]
            free_flow_time = self.tn_link_data.free_flow_time[i]
            capacity = self.tn_link_data.capacity[i]
            
            # Direction: from_out -> to_in
            from_node = self.node_map[orig_from]['out']
            to_node = self.node_map[orig_to]['in']
            
            link = ExtendedLink(
                from_node=from_node,
                to_node=to_node,
                link_type='regular',
                free_flow_time=free_flow_time,
                capacity=capacity,
                original_link_id=i,
                edge_key=0
            )
            self.extended_links.append(link)
            self.regular_link_ids.append(link_id)
            self.extended_graph.add_edge(
                from_node, to_node,
                key=0,
                link_id=link_id,
                link_type='regular',
                free_flow_time=free_flow_time,
                capacity=capacity
            )
            link_id += 1
        
        # Step 3: Add bypass and charging links for FCS nodes
        for fcs_idx in range(self.fcs_data.num_stations):
            tn_node = self.fcs_data.tn_node[fcs_idx]
            service_time = self.fcs_data.service_time[fcs_idx]
            fcs_capacity = self.fcs_data.capacity[fcs_idx]
            
            node_in = self.node_map[tn_node]['in']
            node_out = self.node_map[tn_node]['out']
            
            # Bypass Link: n_in -> n_out with cost=0 (key=0)
            link = ExtendedLink(
                from_node=node_in,
                to_node=node_out,
                link_type='bypass',
                free_flow_time=0.0,  # Zero cost for bypass
                capacity=float('inf'),
                fcs_id=fcs_idx,
                edge_key=0
            )
            self.extended_links.append(link)
            self.bypass_link_ids.append(link_id)
            self.extended_graph.add_edge(
                node_in, node_out,
                key=0,
                link_id=link_id,
                link_type='bypass',
                free_flow_time=0.0,
                capacity=float('inf'),
                fcs_id=fcs_idx
            )
            link_id += 1
            
            # Charging Link: n_in -> n_out with cost=service_time (key=1)
            link = ExtendedLink(
                from_node=node_in,
                to_node=node_out,
                link_type='charging',
                free_flow_time=service_time,
                capacity=fcs_capacity,
                fcs_id=fcs_idx,
                edge_key=1
            )
            self.extended_links.append(link)
            self.charging_link_ids.append(link_id)
            self.extended_graph.add_edge(
                node_in, node_out,
                key=1,
                link_id=link_id,
                link_type='charging',
                free_flow_time=service_time,
                capacity=fcs_capacity,
                fcs_id=fcs_idx
            )
            link_id += 1
        
        print(f"Extended network built: {self.extended_graph.number_of_nodes()} nodes, "
              f"{self.extended_graph.number_of_edges()} edges")
        print(f"  Regular links: {len(self.regular_link_ids)}")
        print(f"  Bypass links: {len(self.bypass_link_ids)}")
        print(f"  Charging links: {len(self.charging_link_ids)}")
        
        return self.extended_graph
    
    def identify_toll_links(self, top_k: int = 5,
                            symmetric: bool = False) -> List[int]:
        """
        Identify key congested links for toll collection.
        
        Uses road type and capacity to identify potentially congested links.
        Type 3 and 4 roads are typically more congested (lower capacity).
        
        Args:
            top_k: Number of top congested links (or undirected edges if
                   *symmetric* is True) to select.
            symmetric: If True, select top_k *undirected* edges and include
                       both directions, guaranteeing symmetric toll coverage.
                       If False (default, backward-compatible), select top_k
                       directed links as before.
            
        Returns:
            List of toll link IDs (indices into extended_links)
        """
        if self.tn_link_data is None:
            raise ValueError("Must load TN link data first")

        tn = self.tn_link_data

        # Optional explicit toll-link selection (original TN_link.csv indices).
        # Used for the hub-congestion (cordon) design: charging every link into
        # the hub node 5 forces EVs to route around it, structurally coupling
        # the TN toll to which stations EVs reach (service-area vs city).
        override = self.env_config.get('traffic', {}).get('toll_links_override')
        if override:
            selected_original_ids = [int(i) for i in override]
        elif symmetric:
            # ---- Score per *undirected* edge, then add both directions ----
            edge_scores = {}  # (min_node, max_node) -> (best_score, [orig_ids])
            for i in range(tn.num_links):
                u, v = int(tn.from_node[i]), int(tn.to_node[i])
                key = (min(u, v), max(u, v))
                score = tn.road_type[i] / tn.capacity[i]
                if key not in edge_scores:
                    edge_scores[key] = (score, [i])
                else:
                    old_score, ids = edge_scores[key]
                    edge_scores[key] = (max(old_score, score), ids + [i])
            
            # Sort undirected edges by score descending
            ranked = sorted(edge_scores.items(),
                            key=lambda x: x[1][0], reverse=True)
            
            # Select top_k undirected edges, collect ALL original link IDs
            selected_original_ids = []
            for _, (_, ids) in ranked[:top_k]:
                selected_original_ids.extend(ids)
        else:
            # ---- Original behaviour: score per directed link ----
            scores = []
            for i in range(tn.num_links):
                score = tn.road_type[i] / tn.capacity[i]
                scores.append((i, score))
            scores.sort(key=lambda x: x[1], reverse=True)
            selected_original_ids = [s[0] for s in scores[:top_k]]
        
        # Map selected original link IDs to extended link IDs
        selected_set = set(selected_original_ids)
        self.toll_link_ids = []
        for ext_link_id, link in enumerate(self.extended_links):
            if (link.link_type == 'regular' and 
                link.original_link_id in selected_set):
                self.toll_link_ids.append(ext_link_id)
        
        return self.toll_link_ids
    
    def get_mapped_node(self, node: int, node_type: str = 'out') -> any:
        """
        Get the mapped node in the extended graph.
        
        Args:
            node: Original node ID
            node_type: 'in' or 'out'
            
        Returns:
            Mapped node ID (could be int or str like "4_in")
        """
        if node in self.node_map:
            return self.node_map[node][node_type]
        return node
    
    def get_paths_for_od(self, origin: int, destination: int, 
                         k: int = 5, include_charging: bool = False) -> List[List[int]]:
        """
        Get k-shortest paths for an OD pair.
        
        Args:
            origin: Original origin node
            destination: Original destination node
            k: Number of paths to return
            include_charging: Whether to include paths through charging links
            
        Returns:
            List of paths (each path is a list of link IDs)
        """
        if self.extended_graph is None:
            raise ValueError("Must build extended graph first")
        
        # Map to extended graph nodes
        # Origin: start from the 'out' port (we're leaving the origin)
        # Destination: arrive at the 'in' port (we're entering the destination)
        origin_mapped = self.get_mapped_node(origin, 'out')
        dest_mapped = self.get_mapped_node(destination, 'in')
        
        try:
            # Use NetworkX to find k-shortest paths
            paths = list(nx.shortest_simple_paths(
                self.extended_graph, origin_mapped, dest_mapped, weight='free_flow_time'
            ))[:k * 2]  # Get more to filter
            
            # Convert node paths to link ID paths
            link_paths = []
            for path in paths:
                if len(link_paths) >= k:
                    break
                    
                link_path = []
                valid_path = True
                
                for i in range(len(path) - 1):
                    u, v = path[i], path[i+1]
                    # For MultiDiGraph, get_edge_data returns dict of {key: data}
                    edge_dict = self.extended_graph.get_edge_data(u, v)
                    
                    if edge_dict is None:
                        valid_path = False
                        break
                    
                    # Find the appropriate edge
                    selected_edge = None
                    for key, data in edge_dict.items():
                        link_type = data.get('link_type', '')
                        
                        # If not including charging, skip charging links
                        if not include_charging and link_type == 'charging':
                            continue
                        
                        # If including charging, prefer charging over bypass for FCS internal
                        if include_charging and link_type == 'charging':
                            selected_edge = data
                            break
                        
                        # Default: use bypass or regular
                        if link_type in ['regular', 'bypass']:
                            selected_edge = data
                            # Don't break, might find charging link
                            if not include_charging:
                                break
                    
                    if selected_edge is None:
                        valid_path = False
                        break
                    
                    link_id = selected_edge['link_id']
                    link_path.append(link_id)
                
                if valid_path and link_path:
                    link_paths.append(link_path)
            
            return link_paths
        except nx.NetworkXNoPath:
            return []
        except nx.NodeNotFound:
            return []
    
    def get_link_path_incidence(self, paths: List[List[int]]) -> np.ndarray:
        """
        Create link-path incidence matrix.
        
        Args:
            paths: List of paths (each path is a list of link IDs)
            
        Returns:
            Binary matrix where delta[i,k] = 1 if link i is in path k
        """
        num_links = len(self.extended_links)
        num_paths = len(paths)
        
        delta = np.zeros((num_links, num_paths), dtype=np.float32)
        
        for k, path in enumerate(paths):
            for link_id in path:
                delta[link_id, k] = 1.0
        
        return delta
    
    def get_tn_node_count(self) -> int:
        """Get the number of traffic network nodes"""
        if self.tn_link_data is None:
            return 0
        nodes = set(self.tn_link_data.from_node) | set(self.tn_link_data.to_node)
        return len(nodes)
    
    def get_pdn_node_count(self) -> int:
        """Get the number of power distribution network nodes"""
        if self.branch_data is None:
            return 0
        nodes = set(self.branch_data.from_node) | set(self.branch_data.to_node)
        return len(nodes)
    
    def get_num_regular_links(self) -> int:
        """Get number of regular links"""
        return len(self.regular_link_ids)
    
    def get_num_charging_links(self) -> int:
        """Get number of charging links"""
        return len(self.charging_link_ids)
    
    def get_num_toll_links(self) -> int:
        """Get number of toll links"""
        return len(self.toll_link_ids)
    
    def get_fcs_pdn_nodes(self) -> List[int]:
        """Get PDN nodes that have FCS connected"""
        if self.fcs_data is None:
            return []
        return list(self.fcs_data.pdn_node)
    
    def summary(self) -> str:
        """Return a summary of loaded data"""
        lines = [
            "=" * 50,
            "FL-SAC Data Loader Summary",
            "=" * 50,
            f"Data directory: {self.data_dir}",
            f"Base MVA: {self.config.base_mva}",
            f"Base kV: {self.config.base_kv}",
            "",
            "Power Grid:",
            f"  - Branches: {self.branch_data.num_branches if self.branch_data else 0}",
            f"  - Generators: {self.generator_data.num_generators if self.generator_data else 0}",
            f"  - PDN Nodes: {self.get_pdn_node_count()}",
            "",
            "Traffic Network:",
            f"  - Original Links: {self.tn_link_data.num_links if self.tn_link_data else 0}",
            f"  - Extended Links: {len(self.extended_links)}",
            f"  - Regular Links: {len(self.regular_link_ids)}",
            f"  - Charging Links: {len(self.charging_link_ids)}",
            f"  - Toll Links: {len(self.toll_link_ids)}",
            f"  - TN Nodes: {self.get_tn_node_count()}",
            "",
            "Fast Charging Stations:",
            f"  - Number of FCS: {self.fcs_data.num_stations if self.fcs_data else 0}",
            "",
            "OD Pairs:",
            f"  - Total OD pairs: {self.od_pair_data.num_pairs if self.od_pair_data else 0}",
            "",
            "Renewable Energy:",
            f"  - Total sources: {self.renewable_data.num_sources if self.renewable_data else 0}",
            f"  - WT sources: {len(self.renewable_data.wt_indices) if self.renewable_data else 0}",
            f"  - PV sources: {len(self.renewable_data.pv_indices) if self.renewable_data else 0}",
            "=" * 50,
        ]
        return "\n".join(lines)


if __name__ == "__main__":
    # Test data loader
    loader = DataLoader("data")
    loader.load_all()
    print(loader.summary())
