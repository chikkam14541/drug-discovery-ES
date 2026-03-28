"""
Scenario Builder
================
Pre-built supply chain networks for testing and benchmarking.
All magic numbers are named constants defined at the top of each function
or as module-level values so they can be overridden programmatically.
"""

import math
from models import Supplier, Warehouse, Customer, SupplyChainNetwork

# ── Module-level route-building defaults ──────────────────────────────────────
DEFAULT_COST_PER_UNIT_PER_KM: float = 0.10
DEFAULT_SPEED_KM_PER_DAY: float = 500.0


def scenario_small(
    cost_per_unit_per_km: float = DEFAULT_COST_PER_UNIT_PER_KM,
    speed_km_per_day: float = DEFAULT_SPEED_KM_PER_DAY,
) -> SupplyChainNetwork:
    """Small network: 2 suppliers, 3 warehouses, 4 customers."""
    suppliers = [
        Supplier("S1", "Supplier Alpha", (10, 10), capacity=500, unit_cost=8.0, lead_time=2, reliability=0.95),
        Supplier("S2", "Supplier Beta",  (80, 20), capacity=400, unit_cost=7.5, lead_time=3, reliability=0.90),
    ]
    warehouses = [
        Warehouse("W1", "North Hub",   (20, 70), capacity=400, fixed_cost=2000, handling_cost=1.2),
        Warehouse("W2", "Central Hub", (50, 50), capacity=500, fixed_cost=2500, handling_cost=1.0),
        Warehouse("W3", "South Hub",   (70, 30), capacity=350, fixed_cost=1800, handling_cost=1.3),
    ]
    customers = [
        Customer("C1", "Customer A", (10, 90), demand=150),
        Customer("C2", "Customer B", (30, 60), demand=200),
        Customer("C3", "Customer C", (70, 80), demand=180),
        Customer("C4", "Customer D", (90, 10), demand=120),
    ]
    net = SupplyChainNetwork(suppliers, warehouses, customers)
    net.build_routes(cost_per_unit_per_km=cost_per_unit_per_km, speed_km_per_day=speed_km_per_day)
    return net


def scenario_medium(
    cost_per_unit_per_km: float = DEFAULT_COST_PER_UNIT_PER_KM,
    speed_km_per_day: float = DEFAULT_SPEED_KM_PER_DAY,
) -> SupplyChainNetwork:
    """Medium network: 4 suppliers, 6 warehouses, 8 customers."""
    suppliers = [
        Supplier("S1", "Factory North",  ( 5, 95), capacity=800, unit_cost=9.0, lead_time=1, reliability=0.98),
        Supplier("S2", "Factory East",   (95, 70), capacity=600, unit_cost=7.0, lead_time=4, reliability=0.85),
        Supplier("S3", "Factory West",   ( 5, 30), capacity=700, unit_cost=8.0, lead_time=2, reliability=0.92),
        Supplier("S4", "Factory South",  (50,  5), capacity=500, unit_cost=6.5, lead_time=5, reliability=0.80),
    ]
    warehouses = [
        Warehouse("W1", "Northwest DC", (15, 80), capacity=600, fixed_cost=3000, handling_cost=1.0),
        Warehouse("W2", "Northeast DC", (85, 85), capacity=500, fixed_cost=3500, handling_cost=1.1),
        Warehouse("W3", "Central DC",   (50, 50), capacity=800, fixed_cost=4000, handling_cost=0.9),
        Warehouse("W4", "Southwest DC", (15, 20), capacity=550, fixed_cost=2800, handling_cost=1.2),
        Warehouse("W5", "Southeast DC", (85, 15), capacity=450, fixed_cost=2500, handling_cost=1.3),
        Warehouse("W6", "Mid DC",       (50, 70), capacity=400, fixed_cost=2200, handling_cost=1.0),
    ]
    customers = [
        Customer("C1", "City A", (10, 90), demand=200, service_level=0.95),
        Customer("C2", "City B", (30, 75), demand=150, service_level=0.90),
        Customer("C3", "City C", (70, 85), demand=180, service_level=0.95),
        Customer("C4", "City D", (90, 60), demand=220, service_level=0.98),
        Customer("C5", "City E", (10, 40), demand=160, service_level=0.90),
        Customer("C6", "City F", (90, 30), demand=190, service_level=0.92),
        Customer("C7", "City G", (30, 15), demand=130, service_level=0.88),
        Customer("C8", "City H", (65, 10), demand=170, service_level=0.90),
    ]
    net = SupplyChainNetwork(suppliers, warehouses, customers)
    net.build_routes(cost_per_unit_per_km=cost_per_unit_per_km, speed_km_per_day=speed_km_per_day)
    return net


def _ring(n: int, radius: float, cx: float, cy: float, offset: float = 0.0):
    """Return n evenly-spaced (x,y) points on a circle."""
    return [
        (cx + radius * math.cos(2 * math.pi * i / n + offset),
         cy + radius * math.sin(2 * math.pi * i / n + offset))
        for i in range(n)
    ]


def _det_val(lo: int, hi: int, seed_offset: int) -> int:
    """Deterministic pseudo-random integer in [lo, hi]."""
    return lo + ((seed_offset * 137 + 31) % (hi - lo + 1))


def scenario_large(
    n_suppliers: int = 6,
    n_warehouses: int = 10,
    n_customers: int = 15,
    supplier_ring_radius: float = 40.0,
    warehouse_ring_radius: float = 25.0,
    customer_ring_radius: float = 10.0,
    ring_center: tuple = (50.0, 50.0),
    warehouse_ring_offset: float = None,  # defaults to pi/n_warehouses
    supplier_cap_range: tuple = (600, 1000),
    supplier_base_cost: float = 6.0,
    supplier_cost_step: float = 0.5,
    supplier_cost_cycle: int = 4,
    supplier_lead_base: int = 1,
    supplier_lead_cycle: int = 4,
    supplier_reliability_base: float = 0.80,
    supplier_reliability_step: float = 0.04,
    supplier_reliability_cycle: int = 5,
    warehouse_cap_range: tuple = (500, 900),
    warehouse_fixed_base: float = 2000.0,
    warehouse_fixed_step: float = 400.0,
    warehouse_fixed_cycle: int = 5,
    warehouse_handling_base: float = 0.8,
    warehouse_handling_step: float = 0.1,
    warehouse_handling_cycle: int = 4,
    customer_demand_range: tuple = (100, 250),
    customer_sl_base: float = 0.88,
    customer_sl_step: float = 0.03,
    customer_sl_cycle: int = 4,
    cost_per_unit_per_km: float = DEFAULT_COST_PER_UNIT_PER_KM,
    speed_km_per_day: float = DEFAULT_SPEED_KM_PER_DAY,
) -> SupplyChainNetwork:
    """
    Large parameterised ring-layout network.
    Every numeric dimension is a named parameter — no anonymous magic numbers.
    """
    if warehouse_ring_offset is None:
        warehouse_ring_offset = math.pi / n_warehouses

    cx, cy = ring_center
    sup_pts  = _ring(n_suppliers,  supplier_ring_radius,  cx, cy)
    wh_pts   = _ring(n_warehouses, warehouse_ring_radius, cx, cy, offset=warehouse_ring_offset)
    cust_pts = _ring(n_customers,  customer_ring_radius,  cx, cy)

    suppliers = [
        Supplier(
            f"S{i+1}", f"Supplier {i+1}",
            (round(p[0], 1), round(p[1], 1)),
            capacity   = _det_val(*supplier_cap_range, i),
            unit_cost  = round(supplier_base_cost + (i % supplier_cost_cycle) * supplier_cost_step, 1),
            lead_time  = supplier_lead_base + (i % supplier_lead_cycle),
            reliability= round(supplier_reliability_base + (i % supplier_reliability_cycle) * supplier_reliability_step, 2),
        )
        for i, p in enumerate(sup_pts)
    ]

    warehouses = [
        Warehouse(
            f"W{i+1}", f"DC {i+1}",
            (round(p[0], 1), round(p[1], 1)),
            capacity    = _det_val(*warehouse_cap_range, i + n_suppliers),
            fixed_cost  = round(warehouse_fixed_base + (i % warehouse_fixed_cycle) * warehouse_fixed_step, 0),
            handling_cost = round(warehouse_handling_base + (i % warehouse_handling_cycle) * warehouse_handling_step, 1),
        )
        for i, p in enumerate(wh_pts)
    ]

    customers = [
        Customer(
            f"C{i+1}", f"Client {i+1}",
            (round(p[0], 1), round(p[1], 1)),
            demand        = _det_val(*customer_demand_range, i + n_suppliers + n_warehouses),
            service_level = round(customer_sl_base + (i % customer_sl_cycle) * customer_sl_step, 2),
        )
        for i, p in enumerate(cust_pts)
    ]

    net = SupplyChainNetwork(suppliers, warehouses, customers)
    net.build_routes(cost_per_unit_per_km=cost_per_unit_per_km, speed_km_per_day=speed_km_per_day)
    return net


def scenario_disruption(
    base_scenario_fn=None,
    disrupted_supplier_index: int = 0,
    capacity_reduction_factor: float = 0.20,   # supplier retains this fraction of capacity
    disrupted_reliability: float = 0.40,
    cost_per_unit_per_km: float = DEFAULT_COST_PER_UNIT_PER_KM,
    speed_km_per_day: float = DEFAULT_SPEED_KM_PER_DAY,
) -> SupplyChainNetwork:
    """
    Simulates a supplier outage by reducing one supplier's capacity and reliability.

    base_scenario_fn: callable that returns a SupplyChainNetwork (defaults to scenario_medium).
    disrupted_supplier_index: which supplier (by list position) is affected.
    capacity_reduction_factor: the supplier keeps this fraction of original capacity.
    disrupted_reliability: new reliability value for the disrupted supplier.
    """
    if base_scenario_fn is None:
        base_scenario_fn = scenario_medium
    net = base_scenario_fn(cost_per_unit_per_km=cost_per_unit_per_km, speed_km_per_day=speed_km_per_day)
    sup = net.suppliers[disrupted_supplier_index]
    sup.capacity    = sup.capacity * capacity_reduction_factor
    sup.reliability = disrupted_reliability
    return net


def scenario_cost_vs_speed(
    cost_per_unit_per_km: float = DEFAULT_COST_PER_UNIT_PER_KM,
    speed_km_per_day: float = DEFAULT_SPEED_KM_PER_DAY,
) -> SupplyChainNetwork:
    """
    Cheap suppliers have long lead times; fast local suppliers are expensive.
    Tests the cost-vs-speed trade-off in the objective function.
    """
    suppliers = [
        Supplier("S_cheap",  "Offshore Low-Cost", ( 5,  5), capacity=900, unit_cost= 3.0, lead_time=10, reliability=0.75),
        Supplier("S_medium", "Regional Medium",   (40, 40), capacity=600, unit_cost= 6.0, lead_time= 3, reliability=0.90),
        Supplier("S_fast",   "Local Fast",        (80, 80), capacity=300, unit_cost=12.0, lead_time= 1, reliability=0.99),
    ]
    warehouses = [
        Warehouse("W1", "Hub A", (30, 70), capacity=600, fixed_cost=3000, handling_cost=1.0),
        Warehouse("W2", "Hub B", (70, 30), capacity=600, fixed_cost=3000, handling_cost=1.0),
    ]
    customers = [
        Customer("C1", "Urgent Client",    (85, 85), demand=200, service_level=0.99),
        Customer("C2", "Regular Client A", (20, 80), demand=300, service_level=0.90),
        Customer("C3", "Regular Client B", (80, 20), demand=250, service_level=0.90),
        Customer("C4", "Budget Client",    (50, 50), demand=400, service_level=0.80),
    ]
    net = SupplyChainNetwork(suppliers, warehouses, customers)
    net.build_routes(cost_per_unit_per_km=cost_per_unit_per_km, speed_km_per_day=speed_km_per_day)
    return net


ALL_SCENARIOS = {
    "small":         scenario_small,
    "medium":        scenario_medium,
    "large":         scenario_large,
    "disruption":    scenario_disruption,
    "cost_vs_speed": scenario_cost_vs_speed,
}