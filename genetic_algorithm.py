"""
Genetic Algorithm Engine for Supply Chain Optimization
=======================================================
Chromosome encoding:
  - Gene block 1: Supplier -> Warehouse allocation fractions (per supplier)
  - Gene block 2: Warehouse -> Customer allocation fractions (per warehouse)
  - Gene block 3: Binary warehouse open/close flags

Fitness = minimize: total_cost + penalty_unmet_demand + penalty_capacity_violations
"""

import random
import math
import time
from typing import List, Tuple, Dict, Optional, Callable
from dataclasses import dataclass, field
from models import SupplyChainNetwork, AllocationPlan, Supplier, Warehouse, Customer


@dataclass
class GAConfig:
    # Population & termination
    population_size: int = 80
    max_generations: int = 200

    # Selection
    tournament_size: int = 5
    elite_count: int = 5

    # Crossover
    crossover_rate: float = 0.85
    crossover_blend_prob: float = 0.50   # prob of BLX-alpha vs arithmetic
    blend_alpha: float = 0.30            # BLX-alpha exploration range

    # Mutation
    mutation_rate: float = 0.15
    mutation_std: float = 0.10           # Gaussian noise std dev
    mutation_max: float = 0.50           # hard cap on mutation rate
    mutation_boost: float = 1.30         # multiplier when stagnating
    mutation_decay: float = 0.99         # per-gen decay after boost

    # Adaptive mutation
    adaptive_mutation: bool = True
    stagnation_threshold: int = 20       # gens without improvement before boost

    # Initialisation
    warehouse_init_prob: float = 0.70    # probability warehouse starts open

    # Decode threshold
    warehouse_open_threshold: float = 0.50  # gene >= this => warehouse is open

    # Penalty weights
    penalty_unmet_demand: float = 1000.0
    penalty_capacity_violation: float = 500.0
    penalty_lead_time: float = 50.0
    penalty_no_open_warehouse: float = 1e8  # applied when zero warehouses open

    # Objective targets
    target_lead_time: int = 5            # days; lead times beyond this are penalised
    min_service_level: float = 0.90      # used for reporting pass/fail status

    # Logging & reproducibility
    seed: Optional[int] = None
    verbose: bool = True
    log_interval: int = 10
    callback_interval: int = 5           # how often the progress_callback fires


class Chromosome:
    """
    Flat gene array:
      [supplier_alloc_genes | warehouse_alloc_genes | warehouse_open_genes]

    supplier_alloc_genes:
      n_suppliers * n_warehouses floats in [0,1]. Row s sums to 1.
      gene[s,w] = fraction of supplier s capacity sent to warehouse w.

    warehouse_alloc_genes:
      n_warehouses * n_customers floats in [0,1]. Row w sums to 1.
      gene[w,c] = fraction of warehouse w throughput sent to customer c.

    warehouse_open_genes:
      n_warehouses floats, each 0.0 (closed) or 1.0 (open).
    """

    def __init__(self, n_suppliers: int, n_warehouses: int, n_customers: int):
        self.n_s = n_suppliers
        self.n_w = n_warehouses
        self.n_c = n_customers

        self.sa_len = n_suppliers * n_warehouses
        self.wa_len = n_warehouses * n_customers
        self.wo_len = n_warehouses
        self.total_len = self.sa_len + self.wa_len + self.wo_len

        self.genes: List[float] = [0.0] * self.total_len
        self.fitness: float = float('inf')

    def _sa_idx(self, s: int, w: int) -> int:
        return s * self.n_w + w

    def _wa_idx(self, w: int, c: int) -> int:
        return self.sa_len + w * self.n_c + c

    def _wo_idx(self, w: int) -> int:
        return self.sa_len + self.wa_len + w

    def randomize(self, warehouse_init_prob: float = 0.70):
        for s in range(self.n_s):
            raw = [random.random() for _ in range(self.n_w)]
            total = sum(raw) or 1.0
            for w in range(self.n_w):
                self.genes[self._sa_idx(s, w)] = raw[w] / total

        for w in range(self.n_w):
            raw = [random.random() for _ in range(self.n_c)]
            total = sum(raw) or 1.0
            for c in range(self.n_c):
                self.genes[self._wa_idx(w, c)] = raw[c] / total

        for w in range(self.n_w):
            self.genes[self._wo_idx(w)] = (
                1.0 if random.random() < warehouse_init_prob else 0.0
            )

    def decode(self, network: SupplyChainNetwork, open_threshold: float = 0.50) -> AllocationPlan:
        suppliers  = network.suppliers
        warehouses = network.warehouses
        customers  = network.customers

        open_warehouses = [
            warehouses[w].id
            for w in range(self.n_w)
            if self.genes[self._wo_idx(w)] >= open_threshold
        ]

        supplier_alloc: Dict[str, Dict[str, float]] = {}
        for s, sup in enumerate(suppliers):
            supplier_alloc[sup.id] = {}
            for w, wh in enumerate(warehouses):
                if wh.id not in open_warehouses:
                    supplier_alloc[sup.id][wh.id] = 0.0
                else:
                    supplier_alloc[sup.id][wh.id] = (
                        self.genes[self._sa_idx(s, w)] * sup.capacity
                    )

        warehouse_alloc: Dict[str, Dict[str, float]] = {}
        for w, wh in enumerate(warehouses):
            warehouse_alloc[wh.id] = {}
            inflow = sum(supplier_alloc[sup.id][wh.id] for sup in suppliers)
            for c, cust in enumerate(customers):
                warehouse_alloc[wh.id][cust.id] = (
                    self.genes[self._wa_idx(w, c)] * inflow
                )

        return AllocationPlan(
            supplier_alloc=supplier_alloc,
            warehouse_alloc=warehouse_alloc,
            open_warehouses=open_warehouses,
        )

    def clone(self) -> 'Chromosome':
        c = Chromosome(self.n_s, self.n_w, self.n_c)
        c.genes = self.genes[:]
        c.fitness = self.fitness
        return c


class FitnessEvaluator:
    def __init__(self, network: SupplyChainNetwork, config: GAConfig):
        self.network = network
        self.config = config

    def evaluate(self, chrom: Chromosome) -> float:
        cfg     = self.config
        plan    = chrom.decode(self.network, open_threshold=cfg.warehouse_open_threshold)
        network = self.network
        cost    = plan.total_cost(network)

        for cust in network.customers:
            received = sum(
                plan.warehouse_alloc.get(wh.id, {}).get(cust.id, 0.0)
                for wh in network.warehouses
            )
            shortfall = max(0.0, cust.demand - received)
            cost += shortfall * cfg.penalty_unmet_demand

        for sup in network.suppliers:
            shipped = sum(plan.supplier_alloc.get(sup.id, {}).values())
            excess  = max(0.0, shipped - sup.capacity)
            cost   += excess * cfg.penalty_capacity_violation

        for wh in network.warehouses:
            if wh.id not in plan.open_warehouses:
                continue
            inflow = sum(
                plan.supplier_alloc.get(sup.id, {}).get(wh.id, 0.0)
                for sup in network.suppliers
            )
            excess = max(0.0, inflow - wh.capacity)
            cost  += excess * cfg.penalty_capacity_violation

        for sup in network.suppliers:
            for wh in network.warehouses:
                qty = plan.supplier_alloc.get(sup.id, {}).get(wh.id, 0)
                if qty > 0:
                    route = network.get_route(sup.id, wh.id)
                    if route:
                        total_time = sup.lead_time + route.transit_time
                        if total_time > cfg.target_lead_time:
                            cost += (total_time - cfg.target_lead_time) * cfg.penalty_lead_time

        if not plan.open_warehouses:
            cost += cfg.penalty_no_open_warehouse

        chrom.fitness = cost
        return cost


class GeneticOperators:

    @staticmethod
    def tournament_select(population: List[Chromosome], k: int) -> Chromosome:
        contestants = random.sample(population, min(k, len(population)))
        return min(contestants, key=lambda c: c.fitness)

    @staticmethod
    def blend_crossover(p1: Chromosome, p2: Chromosome, alpha: float = 0.30) -> Tuple[Chromosome, Chromosome]:
        c1 = p1.clone()
        c2 = p2.clone()
        alloc_len = p1.sa_len + p1.wa_len
        for i in range(alloc_len):
            lo    = min(p1.genes[i], p2.genes[i])
            hi    = max(p1.genes[i], p2.genes[i])
            delta = (hi - lo) * alpha
            c1.genes[i] = random.uniform(max(0.0, lo - delta), hi + delta)
            c2.genes[i] = random.uniform(max(0.0, lo - delta), hi + delta)
        for i in range(alloc_len, p1.total_len):
            if random.random() < 0.5:
                c1.genes[i], c2.genes[i] = c2.genes[i], c1.genes[i]
        return c1, c2

    @staticmethod
    def arithmetic_crossover(p1: Chromosome, p2: Chromosome) -> Tuple[Chromosome, Chromosome]:
        c1 = p1.clone()
        c2 = p2.clone()
        w  = random.random()
        alloc_len = p1.sa_len + p1.wa_len
        for i in range(alloc_len):
            c1.genes[i] =        w  * p1.genes[i] + (1.0 - w) * p2.genes[i]
            c2.genes[i] = (1.0 - w) * p1.genes[i] +        w  * p2.genes[i]
        return c1, c2

    @staticmethod
    def mutate(chrom: Chromosome, mutation_rate: float, network: SupplyChainNetwork, mutation_std: float = 0.10):
        alloc_len = chrom.sa_len + chrom.wa_len
        for i in range(alloc_len):
            if random.random() < mutation_rate:
                chrom.genes[i] = max(0.0, chrom.genes[i] + random.gauss(0.0, mutation_std))
        for i in range(alloc_len, chrom.total_len):
            if random.random() < mutation_rate:
                chrom.genes[i] = 1.0 - chrom.genes[i]
        for s in range(chrom.n_s):
            row   = [chrom.genes[chrom._sa_idx(s, w)] for w in range(chrom.n_w)]
            total = sum(row) or 1e-9
            for w in range(chrom.n_w):
                chrom.genes[chrom._sa_idx(s, w)] = row[w] / total
        for w in range(chrom.n_w):
            row   = [chrom.genes[chrom._wa_idx(w, c)] for c in range(chrom.n_c)]
            total = sum(row) or 1e-9
            for c in range(chrom.n_c):
                chrom.genes[chrom._wa_idx(w, c)] = row[c] / total

    @staticmethod
    def repair(chrom: Chromosome, network: SupplyChainNetwork):
        n_open = sum(1 for w in range(chrom.n_w) if chrom.genes[chrom._wo_idx(w)] >= 0.5)
        if n_open == 0:
            cheapest = min(range(chrom.n_w), key=lambda w: network.warehouses[w].fixed_cost)
            chrom.genes[chrom._wo_idx(cheapest)] = 1.0


@dataclass
class GenerationStats:
    generation: int
    best_fitness: float
    avg_fitness: float
    worst_fitness: float
    diversity: float
    mutation_rate: float
    open_warehouses: int


@dataclass
class OptimizationResult:
    best_chromosome: Chromosome
    best_plan: AllocationPlan
    best_fitness: float
    history: List[GenerationStats]
    elapsed_seconds: float
    network: SupplyChainNetwork
    config: GAConfig

    def cost_breakdown(self) -> Dict[str, float]:
        network = self.network
        plan    = self.best_plan
        procurement = inbound = outbound = wh_fixed = handling = 0.0
        for sup in network.suppliers:
            for wh in network.warehouses:
                qty = plan.supplier_alloc.get(sup.id, {}).get(wh.id, 0)
                if qty > 0:
                    procurement += qty * sup.unit_cost
                    route = network.get_route(sup.id, wh.id)
                    if route:
                        inbound += qty * route.transport_cost_per_unit
        for wh in network.warehouses:
            if wh.id in plan.open_warehouses:
                wh_fixed += wh.fixed_cost
            for cust in network.customers:
                qty = plan.warehouse_alloc.get(wh.id, {}).get(cust.id, 0)
                if qty > 0:
                    handling += qty * wh.handling_cost
                    route = network.get_route(wh.id, cust.id)
                    if route:
                        outbound += qty * route.transport_cost_per_unit
        total = procurement + inbound + outbound + wh_fixed + handling
        return {
            "procurement": procurement, "inbound_transport": inbound,
            "outbound_transport": outbound, "warehouse_fixed": wh_fixed,
            "handling": handling, "total": total,
        }

    def service_levels(self) -> Dict[str, float]:
        plan = self.best_plan
        levels = {}
        for cust in self.network.customers:
            received = sum(
                plan.warehouse_alloc.get(wh.id, {}).get(cust.id, 0.0)
                for wh in self.network.warehouses
            )
            levels[cust.id] = min(1.0, received / cust.demand) if cust.demand > 0 else 1.0
        return levels

    def print_report(self):
        cfg = self.config
        sep = "=" * 60
        bar_width = 20
        min_display_qty = 0.1

        print(f"\n{sep}")
        print("  SUPPLY CHAIN OPTIMIZATION REPORT")
        print(sep)
        print(f"  Runtime          : {self.elapsed_seconds:.2f}s")
        print(f"  Generations      : {len(self.history)}")
        print(f"  Best Fitness     : {self.best_fitness:,.2f}")
        print(f"  Open Warehouses  : {len(self.best_plan.open_warehouses)}")

        print(f"\n{'─'*60}")
        print("  COST BREAKDOWN")
        print(f"{'─'*60}")
        bd = self.cost_breakdown()
        for k, label in [
            ("procurement","Procurement"), ("inbound_transport","Inbound Transport"),
            ("outbound_transport","Outbound Transport"), ("warehouse_fixed","Warehouse Fixed"),
            ("handling","Handling"), ("total","TOTAL"),
        ]:
            print(f"  {label:<22}: ${bd[k]:>12,.2f}")

        print(f"\n{'─'*60}")
        print("  SERVICE LEVELS BY CUSTOMER")
        print(f"{'─'*60}")
        for cust_id, sl in self.service_levels().items():
            bar    = "█" * int(sl * bar_width)
            status = "✓" if sl >= cfg.min_service_level else "✗"
            print(f"  {status} {cust_id:<12}: {sl:>6.1%}  [{bar:<{bar_width}}]")

        print(f"\n{'─'*60}")
        print("  OPEN WAREHOUSES")
        print(f"{'─'*60}")
        for wh_id in self.best_plan.open_warehouses:
            print(f"  * {wh_id}")

        print(f"\n{'─'*60}")
        print("  SUPPLIER -> WAREHOUSE FLOWS (top allocations)")
        print(f"{'─'*60}")
        for sup in self.network.suppliers:
            allocs = sorted(
                self.best_plan.supplier_alloc.get(sup.id, {}).items(),
                key=lambda x: -x[1],
            )
            for wh_id, qty in allocs:
                if qty > min_display_qty:
                    print(f"  {sup.id} -> {wh_id:<12}: {qty:>8.1f} units")

        print(f"\n{sep}\n")


class SupplyChainGA:

    def __init__(self, network: SupplyChainNetwork, config: Optional[GAConfig] = None):
        self.network   = network
        self.config    = config or GAConfig()
        if self.config.seed is not None:
            random.seed(self.config.seed)
        self.evaluator = FitnessEvaluator(network, self.config)
        self._n_s = len(network.suppliers)
        self._n_w = len(network.warehouses)
        self._n_c = len(network.customers)

    def _new_chrom(self) -> Chromosome:
        return Chromosome(self._n_s, self._n_w, self._n_c)

    def _initialize_population(self) -> List[Chromosome]:
        cfg = self.config
        pop = []
        for _ in range(cfg.population_size):
            c = self._new_chrom()
            c.randomize(warehouse_init_prob=cfg.warehouse_init_prob)
            GeneticOperators.repair(c, self.network)
            self.evaluator.evaluate(c)
            pop.append(c)
        return pop

    def _diversity(self, pop: List[Chromosome]) -> float:
        fits = [c.fitness for c in pop]
        mean = sum(fits) / len(fits)
        return math.sqrt(sum((f - mean) ** 2 for f in fits) / len(fits))

    def _open_warehouse_count(self, chrom: Chromosome) -> int:
        t = self.config.warehouse_open_threshold
        return sum(1 for w in range(self._n_w) if chrom.genes[chrom._wo_idx(w)] >= t)

    def run(
        self,
        progress_callback: Optional[Callable[[int, 'GenerationStats', 'Chromosome'], None]] = None,
    ) -> OptimizationResult:
        """
        Run the GA.

        progress_callback(gen, stats, best_chromosome) is fired every
        config.callback_interval generations (and on the final generation).
        Use it to update progress bars / live charts in a UI without
        reimplementing the loop externally.
        """
        cfg = self.config
        t0  = time.time()
        history: List[GenerationStats] = []

        if cfg.verbose:
            print(self.network.summary())
            print(
                f"  GA Config: pop={cfg.population_size}, gens={cfg.max_generations}, "
                f"cx={cfg.crossover_rate}, mut={cfg.mutation_rate}, "
                f"blend_alpha={cfg.blend_alpha}, mut_std={cfg.mutation_std}"
            )
            print()

        population = self._initialize_population()
        population.sort(key=lambda c: c.fitness)

        best_ever             = population[0].clone()
        stagnation_count      = 0
        current_mutation_rate = cfg.mutation_rate

        for gen in range(cfg.max_generations):

            # Adaptive mutation
            if cfg.adaptive_mutation and stagnation_count >= cfg.stagnation_threshold:
                current_mutation_rate = min(cfg.mutation_max, current_mutation_rate * cfg.mutation_boost)
                stagnation_count = 0
                if cfg.verbose:
                    print(f"  [Gen {gen:>4}] Mutation boosted to {current_mutation_rate:.3f}")
            else:
                current_mutation_rate = max(cfg.mutation_rate, current_mutation_rate * cfg.mutation_decay)

            # Elitism
            new_pop = [population[i].clone() for i in range(cfg.elite_count)]

            # Generate offspring
            while len(new_pop) < cfg.population_size:
                p1 = GeneticOperators.tournament_select(population, cfg.tournament_size)
                p2 = GeneticOperators.tournament_select(population, cfg.tournament_size)

                if random.random() < cfg.crossover_rate:
                    if random.random() < cfg.crossover_blend_prob:
                        c1, c2 = GeneticOperators.blend_crossover(p1, p2, alpha=cfg.blend_alpha)
                    else:
                        c1, c2 = GeneticOperators.arithmetic_crossover(p1, p2)
                else:
                    c1, c2 = p1.clone(), p2.clone()

                GeneticOperators.mutate(c1, current_mutation_rate, self.network, mutation_std=cfg.mutation_std)
                GeneticOperators.mutate(c2, current_mutation_rate, self.network, mutation_std=cfg.mutation_std)
                GeneticOperators.repair(c1, self.network)
                GeneticOperators.repair(c2, self.network)
                self.evaluator.evaluate(c1)
                self.evaluator.evaluate(c2)
                new_pop.extend([c1, c2])

            population = sorted(new_pop, key=lambda c: c.fitness)[:cfg.population_size]

            gen_best = population[0]
            if gen_best.fitness < best_ever.fitness:
                best_ever        = gen_best.clone()
                stagnation_count = 0
            else:
                stagnation_count += 1

            avg_fit = sum(c.fitness for c in population) / len(population)
            div     = self._diversity(population)
            n_open  = self._open_warehouse_count(gen_best)

            stats = GenerationStats(
                generation=gen, best_fitness=gen_best.fitness,
                avg_fitness=avg_fit, worst_fitness=population[-1].fitness,
                diversity=div, mutation_rate=current_mutation_rate,
                open_warehouses=n_open,
            )
            history.append(stats)

            if cfg.verbose and gen % cfg.log_interval == 0:
                print(
                    f"  Gen {gen:>4} | Best: {gen_best.fitness:>12,.1f} "
                    f"| Avg: {avg_fit:>12,.1f} | Div: {div:>10,.1f} "
                    f"| WH: {n_open} | Mut: {current_mutation_rate:.3f}"
                )

            if progress_callback is not None and (
                gen % cfg.callback_interval == 0 or gen == cfg.max_generations - 1
            ):
                progress_callback(gen, stats, best_ever)

        elapsed   = time.time() - t0
        best_plan = best_ever.decode(self.network, open_threshold=cfg.warehouse_open_threshold)

        return OptimizationResult(
            best_chromosome=best_ever, best_plan=best_plan,
            best_fitness=best_ever.fitness, history=history,
            elapsed_seconds=elapsed, network=self.network, config=cfg,
        )