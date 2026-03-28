"""
Supply Chain Models
Defines all data structures used in the optimization problem.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
import math


@dataclass
class Supplier:
    id: str
    name: str
    location: tuple  # (lat, lon) or (x, y)
    capacity: float  # max units per period
    unit_cost: float  # cost per unit
    lead_time: int  # days
    reliability: float  # 0.0 - 1.0 (probability of on-time delivery)

    def __repr__(self):
        return f"Supplier({self.id}, cap={self.capacity}, cost={self.unit_cost})"


@dataclass
class Warehouse:
    id: str
    name: str
    location: tuple
    capacity: float  # max storage units
    fixed_cost: float  # per period operating cost
    handling_cost: float  # per unit handled
    open: bool = True  # whether this warehouse is active

    def __repr__(self):
        return f"Warehouse({self.id}, cap={self.capacity}, fixed={self.fixed_cost})"


@dataclass
class Customer:
    id: str
    name: str
    location: tuple
    demand: float  # units per period
    demand_variability: float = 0.0  # std dev as % of demand
    service_level: float = 0.95  # required fill rate

    def __repr__(self):
        return f"Customer({self.id}, demand={self.demand})"


@dataclass
class Route:
    from_id: str
    to_id: str
    distance: float
    transport_cost_per_unit: float
    transit_time: int  # days
    capacity: float = float('inf')


@dataclass
class SupplyChainNetwork:
    """Represents the full supply chain network."""
    suppliers: List[Supplier]
    warehouses: List[Warehouse]
    customers: List[Customer]
    routes: Dict[tuple, Route] = field(default_factory=dict)

    def get_route(self, from_id: str, to_id: str) -> Optional[Route]:
        return self.routes.get((from_id, to_id))

    def compute_distance(self, loc1: tuple, loc2: tuple) -> float:
        """Euclidean distance between two locations."""
        return math.sqrt((loc1[0] - loc2[0])**2 + (loc1[1] - loc2[1])**2)

    def build_routes(self, cost_per_unit_per_km: float = 0.1, speed_km_per_day: float = 500.0):
        """Auto-generate routes between all valid node pairs."""
        all_nodes = (
            [(s.id, s.location) for s in self.suppliers] +
            [(w.id, w.location) for w in self.warehouses] +
            [(c.id, c.location) for c in self.customers]
        )
        supplier_ids = {s.id for s in self.suppliers}
        warehouse_ids = {w.id for w in self.warehouses}
        customer_ids = {c.id for c in self.customers}

        for from_id, from_loc in all_nodes:
            for to_id, to_loc in all_nodes:
                if from_id == to_id:
                    continue
                # Suppliers → Warehouses
                if from_id in supplier_ids and to_id in warehouse_ids:
                    dist = self.compute_distance(from_loc, to_loc)
                    self.routes[(from_id, to_id)] = Route(
                        from_id=from_id,
                        to_id=to_id,
                        distance=dist,
                        transport_cost_per_unit=cost_per_unit_per_km * dist,
                        transit_time=max(1, int(dist / speed_km_per_day))
                    )
                # Warehouses → Customers
                elif from_id in warehouse_ids and to_id in customer_ids:
                    dist = self.compute_distance(from_loc, to_loc)
                    self.routes[(from_id, to_id)] = Route(
                        from_id=from_id,
                        to_id=to_id,
                        distance=dist,
                        transport_cost_per_unit=cost_per_unit_per_km * dist,
                        transit_time=max(1, int(dist / speed_km_per_day))
                    )

    def total_demand(self) -> float:
        return sum(c.demand for c in self.customers)

    def total_supply_capacity(self) -> float:
        return sum(s.capacity for s in self.suppliers)

    def total_warehouse_capacity(self) -> float:
        return sum(w.capacity for w in self.warehouses if w.open)

    def summary(self) -> str:
        lines = [
            "=" * 50,
            "SUPPLY CHAIN NETWORK SUMMARY",
            "=" * 50,
            f"  Suppliers  : {len(self.suppliers)}",
            f"  Warehouses : {len(self.warehouses)}",
            f"  Customers  : {len(self.customers)}",
            f"  Routes     : {len(self.routes)}",
            f"  Total Demand   : {self.total_demand():.1f} units",
            f"  Supply Cap     : {self.total_supply_capacity():.1f} units",
            f"  Warehouse Cap  : {self.total_warehouse_capacity():.1f} units",
            "=" * 50,
        ]
        return "\n".join(lines)


@dataclass
class AllocationPlan:
    """
    Represents a complete supply chain allocation decision:
    - supplier_alloc[supplier_id][warehouse_id] = units shipped
    - warehouse_alloc[warehouse_id][customer_id] = units shipped
    - open_warehouses: list of active warehouse IDs
    """
    supplier_alloc: Dict[str, Dict[str, float]]
    warehouse_alloc: Dict[str, Dict[str, float]]
    open_warehouses: List[str]

    def total_cost(self, network: SupplyChainNetwork) -> float:
        cost = 0.0
        for s in network.suppliers:
            for w in network.warehouses:
                qty = self.supplier_alloc.get(s.id, {}).get(w.id, 0)
                if qty > 0:
                    cost += qty * s.unit_cost
                    route = network.get_route(s.id, w.id)
                    if route:
                        cost += qty * route.transport_cost_per_unit
        for w in network.warehouses:
            if w.id in self.open_warehouses:
                cost += w.fixed_cost
            for c in network.customers:
                qty = self.warehouse_alloc.get(w.id, {}).get(c.id, 0)
                if qty > 0:
                    cost += qty * w.handling_cost
                    route = network.get_route(w.id, c.id)
                    if route:
                        cost += qty * route.transport_cost_per_unit
        return cost