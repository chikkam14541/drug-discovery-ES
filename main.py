"""
Supply Chain Genetic Algorithm Optimizer
=========================================
Main entry point — runs a full optimization demo.

Usage:
    python main.py                    # small scenario
    python main.py --scenario medium  # medium scenario
    python main.py --scenario large   # large scenario
    python main.py --scenario disruption
    python main.py --scenario cost_vs_speed
    python main.py --pop 100 --gens 300 --seed 42
"""

import argparse
import sys
from genetic_algorithm import SupplyChainGA, GAConfig
from scenarios import ALL_SCENARIOS


def parse_args():
    p = argparse.ArgumentParser(description="Supply Chain GA Optimizer")
    p.add_argument("--scenario", default="small",
                   choices=list(ALL_SCENARIOS.keys()),
                   help="Which supply chain scenario to optimize")
    p.add_argument("--pop",  type=int, default=80,   help="Population size")
    p.add_argument("--gens", type=int, default=150,  help="Number of generations")
    p.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    p.add_argument("--mutation", type=float, default=0.15, help="Base mutation rate")
    p.add_argument("--elite",   type=int,   default=5,    help="Elite carry-over count")
    p.add_argument("--no-adaptive", action="store_true",  help="Disable adaptive mutation")
    p.add_argument("--quiet",   action="store_true",      help="Suppress GA generation logs")
    return p.parse_args()


def main():
    args = parse_args()

    print("\n" + "═" * 60)
    print("  SUPPLY CHAIN GENETIC ALGORITHM OPTIMIZER")
    print("═" * 60)
    print(f"  Scenario  : {args.scenario}")
    print(f"  Population: {args.pop}")
    print(f"  Generations: {args.gens}")
    print(f"  Seed      : {args.seed if args.seed is not None else 'random'}")
    print("═" * 60 + "\n")

    # Build network
    network = ALL_SCENARIOS[args.scenario]()

    # Configure GA
    cfg = GAConfig(
        population_size    = args.pop,
        max_generations    = args.gens,
        mutation_rate      = args.mutation,
        elite_count        = args.elite,
        adaptive_mutation  = not args.no_adaptive,
        seed               = args.seed,
        verbose            = not args.quiet,
        log_interval       = max(1, args.gens // 15),
    )

    # Run
    ga = SupplyChainGA(network, cfg)
    result = ga.run()

    # Print report
    result.print_report()

    # Convergence summary
    history = result.history
    print("CONVERGENCE CURVE (every 10% of gens)")
    print("─" * 50)
    step = max(1, len(history) // 10)
    for i in range(0, len(history), step):
        s = history[i]
        bar_len = 30
        # normalize bar to gen 0 baseline
        baseline = history[0].best_fitness
        norm = s.best_fitness / baseline if baseline > 0 else 1.0
        bar = "█" * int((1 - min(norm, 1.0)) * bar_len)
        print(f"  Gen {s.generation:>4}: {s.best_fitness:>14,.1f}  [{bar:<{bar_len}}] WH:{s.open_warehouses}")
    last = history[-1]
    print(f"  Gen {last.generation:>4}: {last.best_fitness:>14,.1f}  [{'█'*bar_len}] WH:{last.open_warehouses}")

    improvement = ((history[0].best_fitness - result.best_fitness) / history[0].best_fitness) * 100
    print(f"\n  Overall improvement: {improvement:.1f}% over {len(history)} generations")
    print(f"  Runtime: {result.elapsed_seconds:.2f}s\n")


if __name__ == "__main__":
    main()