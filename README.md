# MH6832 — Assignment 1: Portfolio optimization in a binomial market

This repository implements a common finite wealth MDP for value iteration, policy iteration and first-visit Monte Carlo control. The figures and tables in the submitted report are produced by these scripts.

## Setup
Tested with Python 3.13.5 and pinned packages (NumPy 2.3.5, Matplotlib 3.10.8, Numba 0.65.1). Python 3.13 recommended. From the repository root:

```sh
python -m venv .venv
```
Activate the environment: Windows PowerShell: `.\.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`.

```sh
python -m pip install -r requirements.txt
python task1.py
python task2.py
python task3.py
```

Each task can run independently from the repository root. Task 3 may take several minutes, including Numba compilation (if Numba cannot be installed, `task3.py` falls back to plain Python automatically: same results, about 3 minutes); it runs all episodes to actual exit, with no artificial cutoff. No input data, network access or GPU is needed. All output is written into `results/`. For reproducibility use the pinned versions. Last-digit floating-point differences across platforms are possible.

| Command | Outputs |
|---|---|
| `python task1.py` | `results/value_iteration.pdf`, `results/task1.json` (Figure 1, value, action, sweeps) |
| `python task2.py` | `results/policy_iteration.pdf`, `results/task2.json` (Figure 2, Table 1, VI agreement) |
| `python task3.py` | `results/exploration_sensitivity.pdf`, `results/task3.json` (Figure 3, Table 2, checkpoints, pilot) |

## Model and algorithms
- `market.py`: 10 independent binomial stocks, 20 nonterminal wealth states, five fixed dollar portfolios, CARA reward. Enumerates all 1,024 joint outcomes. The transition matrix includes only continuing states; missing row mass is terminal probability. Profit is rounded to 10 decimal places in both enumeration and simulation solely to eliminate binary floating-point boundary artifacts (the specified decimal returns and amounts yield exact finite decimals).
- Task 1: synchronous Bellman optimality backups from zero, stopping threshold 1e-10. Terminal continuation is zero. Greedy ties use the first portfolio in A–E order.
- Task 2: all-A initial policy, exact linear solve of the Bellman equations, retain old action within 1e-12 of maximum; otherwise first maximizing action. Compares all states against Task 1 within 1e-8. Round 0 is the initial policy.
- Task 3: all-A greedy component, separate zero Q arrays, fixed first-maximizer ties, uniform feasible state/action exploring starts or fixed epsilon-greedy from x0. First chronological occurrence of each pair is updated with the full discounted return; policies updated only at visited states. Training samples independent stock returns, not the enumerated transition model. Seeds 123/456/789; epsilons 0.05 and 0.20; checkpoints 100, 500, 1000, 3000, 5000. Frozen policies evaluated exactly using the known law, retaining exploration. Pilot: 1,000 all-A episodes, seed 101. Test: 2,000 fresh episodes each, seeds 202 and 203. No truncation. The reported comparison is a single seeded run per method, not a statistical claim of universal superiority.
