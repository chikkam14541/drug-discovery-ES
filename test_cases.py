"""
Test Cases for Supply Chain Genetic Algorithm
=============================================
Run:  python test_cases.py
      python test_cases.py -v       (verbose, shows GA logs)
      python test_cases.py TestName (run single test)
"""

import sys
import math
import unittest
from models import (
    Supplier, Warehouse, Customer, SupplyChainNetwork, AllocationPlan
)
from genetic_algorithm import (
    Chromosome, GAConfig, FitnessEvaluator, GeneticOperators, SupplyChainGA
)
from scenarios import (
    scenario_small, scenario_medium, scenario_large,
    scenario_disruption, scenario_cost_vs_speed, ALL_SCENARIOS
)

VERBOSE = "-v" in sys.argv or "--verbose" in sys.argv


# ══════════════════════════════════════════════════════════════
#  UNIT TESTS — Models
# ══════════════════════════════════════════════════════════════

class TestNetworkBuilding(unittest.TestCase):

    def setUp(self):
        self.network = scenario_small()

    def test_route_count(self):
        """Correct number of routes are auto-generated (S→W + W→C)."""
        n_s = len(self.network.suppliers)
        n_w = len(self.network.warehouses)
        n_c = len(self.network.customers)
        expected = n_s * n_w + n_w * n_c
        self.assertEqual(len(self.network.routes), expected,
                         f"Expected {expected} routes, got {len(self.network.routes)}")

    def test_no_direct_supplier_to_customer_route(self):
        """Suppliers and customers must not be directly connected."""
        for sup in self.network.suppliers:
            for cust in self.network.customers:
                route = self.network.get_route(sup.id, cust.id)
                self.assertIsNone(route, f"Unexpected direct route {sup.id}→{cust.id}")

    def test_distances_positive(self):
        """All route distances must be strictly positive."""
        for key, route in self.network.routes.items():
            self.assertGreater(route.distance, 0, f"Zero distance on route {key}")

    def test_total_demand_positive(self):
        self.assertGreater(self.network.total_demand(), 0)

    def test_supply_exceeds_demand(self):
        """The small scenario is designed so supply > demand."""
        self.assertGreater(
            self.network.total_supply_capacity(),
            self.network.total_demand(),
        )

    def test_warehouse_summary(self):
        summary = self.network.summary()
        self.assertIn("SUPPLY CHAIN NETWORK SUMMARY", summary)


# ══════════════════════════════════════════════════════════════
#  UNIT TESTS — Chromosome
# ══════════════════════════════════════════════════════════════

class TestChromosome(unittest.TestCase):

    def setUp(self):
        self.network = scenario_small()
        self.n_s = len(self.network.suppliers)
        self.n_w = len(self.network.warehouses)
        self.n_c = len(self.network.customers)

    def _new_chrom(self):
        c = Chromosome(self.n_s, self.n_w, self.n_c)
        c.randomize()
        return c

    def test_gene_length(self):
        c = self._new_chrom()
        expected = self.n_s * self.n_w + self.n_w * self.n_c + self.n_w
        self.assertEqual(len(c.genes), expected)

    def test_supplier_allocation_normalized(self):
        """Each supplier's allocation row should sum to ~1.0."""
        for _ in range(10):
            c = self._new_chrom()
            for s in range(self.n_s):
                row_sum = sum(c.genes[c._sa_idx(s, w)] for w in range(self.n_w))
                self.assertAlmostEqual(row_sum, 1.0, places=6,
                                       msg=f"Supplier {s} fractions sum to {row_sum}")

    def test_warehouse_distribution_normalized(self):
        """Each warehouse's distribution row should sum to ~1.0."""
        for _ in range(10):
            c = self._new_chrom()
            for w in range(self.n_w):
                row_sum = sum(c.genes[c._wa_idx(w, cc)] for cc in range(self.n_c))
                self.assertAlmostEqual(row_sum, 1.0, places=6,
                                       msg=f"Warehouse {w} fractions sum to {row_sum}")

    def test_open_close_binary(self):
        """Warehouse open/close genes must be 0 or 1."""
        for _ in range(20):
            c = self._new_chrom()
            for w in range(self.n_w):
                val = c.genes[c._wo_idx(w)]
                self.assertIn(val, [0.0, 1.0], f"Non-binary open gene: {val}")

    def test_decode_returns_allocation_plan(self):
        c = self._new_chrom()
        plan = c.decode(self.network)
        self.assertIsInstance(plan, AllocationPlan)
        self.assertIsInstance(plan.open_warehouses, list)

    def test_clone_independence(self):
        """Mutating a clone must not affect the original."""
        c1 = self._new_chrom()
        c2 = c1.clone()
        c2.genes[0] = -999.0
        self.assertNotEqual(c1.genes[0], -999.0)

    def test_all_genes_non_negative(self):
        for _ in range(10):
            c = self._new_chrom()
            for i, g in enumerate(c.genes):
                self.assertGreaterEqual(g, 0.0, f"Negative gene at index {i}: {g}")


# ══════════════════════════════════════════════════════════════
#  UNIT TESTS — Fitness Evaluator
# ══════════════════════════════════════════════════════════════

class TestFitnessEvaluator(unittest.TestCase):

    def setUp(self):
        self.network = scenario_small()
        self.config = GAConfig(seed=42, verbose=False)
        self.evaluator = FitnessEvaluator(self.network, self.config)
        self.n_s = len(self.network.suppliers)
        self.n_w = len(self.network.warehouses)
        self.n_c = len(self.network.customers)

    def _make_chrom(self):
        import random
        random.seed(42)
        c = Chromosome(self.n_s, self.n_w, self.n_c)
        c.randomize()
        return c

    def test_fitness_positive(self):
        c = self._make_chrom()
        fitness = self.evaluator.evaluate(c)
        self.assertGreater(fitness, 0)

    def test_fitness_finite(self):
        c = self._make_chrom()
        fitness = self.evaluator.evaluate(c)
        self.assertTrue(math.isfinite(fitness))

    def test_closed_warehouse_incurs_penalty(self):
        """A chromosome with no open warehouses should have enormous fitness."""
        c = Chromosome(self.n_s, self.n_w, self.n_c)
        c.randomize()
        # Force all warehouses closed
        for w in range(self.n_w):
            c.genes[c._wo_idx(w)] = 0.0
        fitness = self.evaluator.evaluate(c)
        self.assertGreater(fitness, 1e6, "Expected huge penalty for no open warehouses")

    def test_fitness_assignment_to_chromosome(self):
        """evaluate() must set chrom.fitness."""
        c = self._make_chrom()
        c.fitness = float('inf')
        self.evaluator.evaluate(c)
        self.assertFalse(math.isinf(c.fitness))

    def test_identical_chromosomes_same_fitness(self):
        c1 = self._make_chrom()
        c2 = c1.clone()
        f1 = self.evaluator.evaluate(c1)
        f2 = self.evaluator.evaluate(c2)
        self.assertAlmostEqual(f1, f2, places=6)


# ══════════════════════════════════════════════════════════════
#  UNIT TESTS — Genetic Operators
# ══════════════════════════════════════════════════════════════

class TestGeneticOperators(unittest.TestCase):

    def setUp(self):
        import random
        random.seed(0)
        self.network = scenario_small()
        n_s = len(self.network.suppliers)
        n_w = len(self.network.warehouses)
        n_c = len(self.network.customers)

        self.p1 = Chromosome(n_s, n_w, n_c)
        self.p2 = Chromosome(n_s, n_w, n_c)
        self.p1.randomize()
        self.p2.randomize()

    def test_blend_crossover_produces_two_children(self):
        c1, c2 = GeneticOperators.blend_crossover(self.p1, self.p2)
        self.assertIsInstance(c1, Chromosome)
        self.assertIsInstance(c2, Chromosome)

    def test_arithmetic_crossover_produces_two_children(self):
        c1, c2 = GeneticOperators.arithmetic_crossover(self.p1, self.p2)
        self.assertIsInstance(c1, Chromosome)
        self.assertIsInstance(c2, Chromosome)

    def test_crossover_preserves_gene_length(self):
        c1, c2 = GeneticOperators.blend_crossover(self.p1, self.p2)
        self.assertEqual(len(c1.genes), len(self.p1.genes))
        self.assertEqual(len(c2.genes), len(self.p1.genes))

    def test_mutation_does_not_break_normalization(self):
        """After mutation + re-normalization rows must still sum to ~1."""
        import random
        random.seed(99)
        c = self.p1.clone()
        GeneticOperators.mutate(c, 0.9, self.network)  # high rate to stress-test
        for s in range(c.n_s):
            row_sum = sum(c.genes[c._sa_idx(s, w)] for w in range(c.n_w))
            self.assertAlmostEqual(row_sum, 1.0, places=5,
                                   msg=f"Supplier {s} row sum {row_sum} after mutation")
        for w in range(c.n_w):
            row_sum = sum(c.genes[c._wa_idx(w, cc)] for cc in range(c.n_c))
            self.assertAlmostEqual(row_sum, 1.0, places=5,
                                   msg=f"Warehouse {w} row sum {row_sum} after mutation")

    def test_tournament_returns_chromosome(self):
        import random
        random.seed(1)
        evaluator = FitnessEvaluator(self.network, GAConfig(verbose=False))
        pop = [self.p1.clone() for _ in range(10)]
        for c in pop:
            c.randomize()
            evaluator.evaluate(c)
        winner = GeneticOperators.tournament_select(pop, k=3)
        self.assertIsInstance(winner, Chromosome)

    def test_repair_ensures_at_least_one_open_warehouse(self):
        c = self.p1.clone()
        for w in range(c.n_w):
            c.genes[c._wo_idx(w)] = 0.0  # close all
        GeneticOperators.repair(c, self.network)
        n_open = sum(1 for w in range(c.n_w) if c.genes[c._wo_idx(w)] >= 0.5)
        self.assertGreaterEqual(n_open, 1, "Repair should open at least one warehouse")


# ══════════════════════════════════════════════════════════════
#  INTEGRATION TESTS — Full GA Runs
# ══════════════════════════════════════════════════════════════

class TestGAIntegration(unittest.TestCase):

    def _run_small_ga(self, extra_config=None):
        network = scenario_small()
        cfg = GAConfig(
            population_size=40,
            max_generations=50,
            seed=7,
            verbose=VERBOSE,
            log_interval=10,
        )
        if extra_config:
            for k, v in extra_config.items():
                setattr(cfg, k, v)
        ga = SupplyChainGA(network, cfg)
        return ga.run()

    def test_ga_returns_result(self):
        result = self._run_small_ga()
        self.assertIsNotNone(result)
        self.assertIsNotNone(result.best_plan)

    def test_ga_fitness_finite(self):
        result = self._run_small_ga()
        self.assertTrue(math.isfinite(result.best_fitness))

    def test_ga_fitness_positive(self):
        result = self._run_small_ga()
        self.assertGreater(result.best_fitness, 0)

    def test_ga_history_length(self):
        result = self._run_small_ga()
        self.assertEqual(len(result.history), 50)

    def test_ga_fitness_improves_over_generations(self):
        """Best fitness should be lower (or equal) at gen 50 vs gen 0."""
        result = self._run_small_ga()
        first_gen_best = result.history[0].best_fitness
        last_gen_best  = result.history[-1].best_fitness
        self.assertLessEqual(last_gen_best, first_gen_best,
                             "GA did not improve over generations")

    def test_ga_plan_has_open_warehouses(self):
        result = self._run_small_ga()
        self.assertGreater(len(result.best_plan.open_warehouses), 0)

    def test_ga_cost_breakdown_totals_match(self):
        result = self._run_small_ga()
        bd = result.cost_breakdown()
        manual_total = (
            bd["procurement"] + bd["inbound_transport"] +
            bd["outbound_transport"] + bd["warehouse_fixed"] + bd["handling"]
        )
        self.assertAlmostEqual(bd["total"], manual_total, places=2)

    def test_ga_service_levels_between_0_and_1(self):
        result = self._run_small_ga()
        for cust_id, sl in result.service_levels().items():
            self.assertGreaterEqual(sl, 0.0, f"{cust_id} service level < 0")
            self.assertLessEqual(sl, 1.0, f"{cust_id} service level > 1")

    def test_ga_deterministic_with_seed(self):
        """Same seed → same result."""
        result1 = self._run_small_ga()
        result2 = self._run_small_ga()
        self.assertAlmostEqual(result1.best_fitness, result2.best_fitness, places=3)

    def test_ga_adaptive_mutation(self):
        """Adaptive mutation should not raise errors."""
        result = self._run_small_ga({"adaptive_mutation": True, "stagnation_threshold": 5})
        self.assertTrue(math.isfinite(result.best_fitness))

    def test_ga_without_adaptive_mutation(self):
        result = self._run_small_ga({"adaptive_mutation": False})
        self.assertTrue(math.isfinite(result.best_fitness))


# ══════════════════════════════════════════════════════════════
#  SCENARIO TESTS
# ══════════════════════════════════════════════════════════════

class TestScenarios(unittest.TestCase):

    def _run(self, network, gens=30, pop=30, seed=42):
        cfg = GAConfig(population_size=pop, max_generations=gens,
                       seed=seed, verbose=VERBOSE, log_interval=10)
        return SupplyChainGA(network, cfg).run()

    def test_small_scenario(self):
        net = scenario_small()
        result = self._run(net)
        self.assertTrue(math.isfinite(result.best_fitness))

    def test_medium_scenario(self):
        net = scenario_medium()
        result = self._run(net, gens=40, pop=40)
        self.assertTrue(math.isfinite(result.best_fitness))

    def test_disruption_scenario_feasible(self):
        """Even under supplier disruption, the GA should find a finite solution."""
        net = scenario_disruption()
        result = self._run(net, gens=40, pop=40)
        self.assertTrue(math.isfinite(result.best_fitness))

    def test_cost_vs_speed_scenario(self):
        net = scenario_cost_vs_speed()
        result = self._run(net)
        self.assertTrue(math.isfinite(result.best_fitness))
        self.assertGreater(len(result.best_plan.open_warehouses), 0)

    def test_large_scenario_runs(self):
        """Large scenario should complete without errors."""
        net = scenario_large()
        result = self._run(net, gens=20, pop=30)
        self.assertTrue(math.isfinite(result.best_fitness))


# ══════════════════════════════════════════════════════════════
#  EDGE CASE TESTS
# ══════════════════════════════════════════════════════════════

class TestEdgeCases(unittest.TestCase):

    def _minimal_network(self):
        suppliers  = [Supplier("S1", "Sole Supplier", (0, 0), 1000, 5.0, 1, 1.0)]
        warehouses = [Warehouse("W1", "Only Warehouse", (50, 50), 1000, 1000, 1.0)]
        customers  = [Customer("C1", "Single Customer", (100, 100), 500)]
        net = SupplyChainNetwork(suppliers, warehouses, customers)
        net.build_routes()
        return net

    def test_single_path_network(self):
        """1 supplier, 1 warehouse, 1 customer — trivial but must work."""
        net = self._minimal_network()
        cfg = GAConfig(population_size=20, max_generations=20, seed=0, verbose=False)
        result = SupplyChainGA(net, cfg).run()
        self.assertTrue(math.isfinite(result.best_fitness))
        self.assertEqual(result.best_plan.open_warehouses, ["W1"])

    def test_excess_demand(self):
        """Demand exceeds supply — should still converge (penalty applied)."""
        suppliers  = [Supplier("S1", "Small Supplier", (0, 0), 100, 5.0, 1, 1.0)]
        warehouses = [Warehouse("W1", "Hub", (50, 50), 500, 1000, 1.0)]
        customers  = [Customer("C1", "Big Customer", (100, 100), 5000)]
        net = SupplyChainNetwork(suppliers, warehouses, customers)
        net.build_routes()
        cfg = GAConfig(population_size=20, max_generations=20, seed=0, verbose=False)
        result = SupplyChainGA(net, cfg).run()
        # Fitness will be high due to penalty, but must be finite
        self.assertTrue(math.isfinite(result.best_fitness))

    def test_many_warehouses_few_customers(self):
        """More warehouses than customers — some will be closed."""
        suppliers  = [Supplier("S1", "S", (10, 10), 1000, 5.0, 1, 1.0)]
        warehouses = [Warehouse(f"W{i}", f"WH{i}", (20+i*5, 50), 500, 1000+i*100, 1.0)
                      for i in range(8)]
        customers  = [Customer("C1", "C", (90, 90), 300)]
        net = SupplyChainNetwork(suppliers, warehouses, customers)
        net.build_routes()
        cfg = GAConfig(population_size=30, max_generations=30, seed=1, verbose=False,
                       penalty_capacity_violation=500)
        result = SupplyChainGA(net, cfg).run()
        # Should close some warehouses to reduce fixed cost
        self.assertLess(len(result.best_plan.open_warehouses), 8)

    def test_zero_demand_customer(self):
        """Customer with zero demand should not cause division by zero."""
        net = scenario_small()
        net.customers.append(Customer("C_ZERO", "Zero Demand", (50, 50), demand=0))
        net.build_routes()
        cfg = GAConfig(population_size=20, max_generations=10, seed=0, verbose=False)
        result = SupplyChainGA(net, cfg).run()
        sls = result.service_levels()
        self.assertEqual(sls["C_ZERO"], 1.0)

    def test_high_penalty_forces_full_service(self):
        """
        With an extreme unmet-demand penalty, the GA should prioritize filling
        customer demand even at high transport cost.
        """
        net = scenario_small()
        cfg = GAConfig(
            population_size=40,
            max_generations=80,
            seed=3,
            verbose=False,
            penalty_unmet_demand=1e6,  # enormous penalty
        )
        result = SupplyChainGA(net, cfg).run()
        sls = result.service_levels()
        avg_sl = sum(sls.values()) / len(sls)
        self.assertGreater(avg_sl, 0.75, "Expected high service level with extreme demand penalty")

    def test_cost_breakdown_no_negative_components(self):
        net = scenario_small()
        cfg = GAConfig(population_size=30, max_generations=30, seed=5, verbose=False)
        result = SupplyChainGA(net, cfg).run()
        bd = result.cost_breakdown()
        for k, v in bd.items():
            self.assertGreaterEqual(v, 0.0, f"Negative cost component: {k} = {v}")


# ══════════════════════════════════════════════════════════════
#  BENCHMARK TEST
# ══════════════════════════════════════════════════════════════

class TestBenchmark(unittest.TestCase):

    def test_runtime_medium_scenario(self):
        """Medium scenario with 50 gens should complete in < 60 seconds."""
        import time
        net = scenario_medium()
        cfg = GAConfig(population_size=50, max_generations=50, seed=0, verbose=False)
        t0 = time.time()
        result = SupplyChainGA(net, cfg).run()
        elapsed = time.time() - t0
        self.assertLess(elapsed, 60.0, f"GA took too long: {elapsed:.1f}s")
        print(f"\n  [Benchmark] Medium scenario: {elapsed:.2f}s for 50 gens, "
              f"best fitness={result.best_fitness:,.1f}")

    def test_solution_improves_with_more_generations(self):
        """
        Running more generations should yield equal or better solutions
        (statistically, with a fixed seed).
        """
        net = scenario_small()
        seed = 13

        cfg_short = GAConfig(population_size=30, max_generations=20, seed=seed, verbose=False)
        result_short = SupplyChainGA(net, cfg_short).run()

        cfg_long = GAConfig(population_size=30, max_generations=100, seed=seed, verbose=False)
        result_long = SupplyChainGA(net, cfg_long).run()

        self.assertLessEqual(
            result_long.best_fitness, result_short.best_fitness * 1.05,
            "Longer run should produce a comparable or better solution"
        )


# ══════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Strip custom flags so unittest doesn't choke on them
    sys.argv = [a for a in sys.argv if a not in ("-v", "--verbose")]
    unittest.main(verbosity=2)