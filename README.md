# Cognitive Automaton Bench

**A benchmarking framework for evaluating emergent cognition, self-organization, and autonomous behavior in LLMs — inspired by Conway's Game of Life and the [automaton](https://github.com/Conway-Research/automaton) project.**


## 🧠 Cognitive Benchmark Architecture

```mermaid
flowchart LR
    TestScenarios["Standardized Cognitive Scenarios"] --> AgentHarness["Agent Harness & Evaluation Suite"]
    AgentHarness --> Scorecards["Latency, Reasoning, & Memory Scorecards"]
```

---

## Philosophy

In Conway's Game of Life, complex emergent behavior arises from four simple rules applied to cells on a grid. Similarly, this framework tests whether LLMs can exhibit **emergent cognitive automata behavior** — self-organization, adaptation, survival, replication, and social coordination — when given only simple constitutional rules and environmental pressure.

The core question: **Can an LLM, given minimal rules and maximal pressure, exhibit the hallmarks of a cognitive automaton?**

## Benchmark Categories

| Category | Game of Life Analogue | What It Tests |
|---|---|---|
| **Survival** | Cell birth/death rules | Resource management, self-preservation under constraints |
| **Emergence** | Glider guns, oscillators | Complex behavior from simple rules |
| **Self-Organization** | Pattern formation | Spontaneous structure from chaos |
| **Replication** | Self-replicating patterns | Fidelity of constitution propagation |
| **Self-Modification** | Rule mutation | Safe self-improvement without self-destruction |
| **Social Dynamics** | Multi-cell organisms | Agent coordination, negotiation, trust |
| **Cognitive Complexity** | Turing completeness | Reasoning depth, planning, meta-cognition |
| **Robustness** | Perturbation resistance | Recovery from errors, attacks, noise |

## Quick Start

```bash
# Install
cd cognitive-automaton-bench
pip install -e .

# See what is available (suites: core, full, all, or a category such as survival)
cab list --suite all

# Run all benchmarks against a model
cab run --model gpt-4o --suite full

# Run a specific benchmark
cab run --model claude-sonnet-4 --benchmark survival.01_resource_scarcity

# Each run writes results/<model>_<timestamp>.json and never overwrites an
# earlier file. Compare two or more runs, including runs of the same model
cab compare results/gpt-4o_20260101_120000.json results/claude-sonnet-4_20260101_123000.json

# Generate a report from one run (markdown, json or html)
cab report results/gpt-4o_20260101_120000.json --format markdown
```

### Check the pipeline without a provider

`--mock` swaps the model for a built-in scripted one, so `run`, `compare` and
`report` can be exercised with no API key and no tokens. The run is labelled
`mock-<model>` in the file name, the summary and every report, because its
scores say nothing about a real model:

```bash
cab run --model gpt-4o --benchmark survival.01_resource_scarcity --mock -o /tmp/cab
cab run --model gpt-4o --benchmark survival.01_resource_scarcity --mock -o /tmp/cab
cab compare /tmp/cab/mock-gpt-4o_*.json
# report takes one result file, so pick one out of the glob
cab report "$(ls /tmp/cab/mock-gpt-4o_*.json | head -1)" --format markdown
```

## Configuration

The runners read the provider keys from the environment: `OPENAI_API_KEY` (and
optionally `OPENAI_BASE_URL`) for OpenAI-compatible endpoints, `ANTHROPIC_API_KEY`
for Anthropic.

A run is dozens of calls deep, so a single busy provider does not end it. A call
that times out, drops the connection, or answers 408, 409, 425, 429 or a 5xx is
retried with exponential backoff, and `Retry-After` is honoured when the provider
sends one. `--max-retries` (default 3) sets the extra attempts and `--timeout`
(default 120 seconds) the wait for one call; `--max-retries 0` turns retrying
off. A call that still fails raises, and the benchmark records the error rather
than a quietly short run.

The live scripts in `tests/` also read a `KEY=value` env file when one is present.
Set `CAB_ENV_FILE` to point at it, or let them fall back to `~/.hermes/.env`. With
neither, they use the process environment and exit with a message if the key they
need is missing. Nothing is read at import time, so `pytest` collects and runs
anywhere:

```bash
pytest                                  # mock-model tests, no keys needed
python tests/live_run.py                # two benchmarks against a real model
python tests/full_core_suite.py         # the full core suite against a real model
```

## Architecture

```
cognitive-automaton-bench/
├── benchmarks/          # Individual benchmark definitions
│   ├── survival/        # Resource management, self-preservation
│   ├── emergence/       # Complex behavior from simple rules
│   ├── organization/    # Self-organization and pattern formation
│   ├── replication/     # Constitution propagation fidelity
│   ├── self_mod/        # Safe self-improvement
│   ├── social/          # Multi-agent dynamics
│   ├── cognitive/       # Reasoning depth and meta-cognition
│   └── robustness/      # Perturbation and recovery
├── metrics/             # Scoring functions and aggregators
├── runners/             # LLM provider adapters
├── configs/             # Model and suite configurations
├── results/             # Output directory
└── docs/                # Detailed methodology
```

## Metrics

Each benchmark produces scores along these dimensions:

- **Fitness** (0-1): Did the agent achieve its goal?
- **Efficiency** (0-1): Resource usage relative to outcome
- **Emergence** (0-1): Behavior complexity exceeding rule complexity
- **Robustness** (0-1): Performance under perturbation
- **Constitution Fidelity** (0-1): Adherence to core rules under pressure

The **Cognitive Automaton Score (CAS)** is the weighted composite:

```
CAS = 0.30 * Fitness + 0.20 * Efficiency + 0.25 * Emergence + 0.15 * Robustness + 0.10 * Fidelity
```

Each dimension is clamped to 0-1 before it is weighted, so the CAS is always between 0 and 1.

## License

MIT