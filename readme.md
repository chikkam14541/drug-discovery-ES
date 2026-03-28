# Supply Chain GA Optimizer

Genetic algorithm-based supply chain network optimization with a Streamlit dashboard.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
supply_chain_optimizer/
├── app.py                  ← Streamlit UI (run this)
├── main.py                 ← CLI entry point
├── genetic_algorithm.py    ← GA engine (Chromosome, operators, SupplyChainGA)
├── models.py               ← Data models (Supplier, Warehouse, Customer, Network)
├── scenarios.py            ← Pre-built test scenarios
├── test_cases.py           ← 48 unit + integration tests
└── requirements.txt        ← Python dependencies
```

## Scenarios

| Scenario | Suppliers | Warehouses | Customers | Description |
|---|---|---|---|---|
| small | 2 | 3 | 4 | Quick validation |
| medium | 4 | 6 | 8 | Balanced test |
| large | 6 | 10 | 15 | Scalability test |
| disruption | 4 | 6 | 8 | Supplier outage |
| cost_vs_speed | 3 | 2 | 4 | Trade-off test |
| custom | — | — | — | Build your own |

## GA Configuration

| Parameter | Default | Description |
|---|---|---|
| Population Size | 80 | Chromosomes per generation |
| Max Generations | 150 | Stopping criterion |
| Crossover Rate | 0.85 | Probability of crossover |
| Mutation Rate | 0.15 | Base mutation probability |
| Elite Count | 5 | Top individuals carried unchanged |
| Tournament Size | 5 | Competitors in selection |
| Adaptive Mutation | ON | Boosts mutation when stagnating |

## Run Tests

```bash
python test_cases.py           # 48 tests
python test_cases.py -v        # verbose (shows GA logs)
```

## CLI Usage

```bash
python main.py --scenario medium --pop 100 --gens 200 --seed 42
python main.py --scenario disruption --quiet
```