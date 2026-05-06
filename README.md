# WTA-DDP: Weapon Target Assignment via Deterministic Dynamic Programming

A Python implementation of the static **Weapon Target Assignment (WTA)** problem solved with **Deterministic Dynamic Programming (DDP)**.

---

## Problem Statement

Given:
- **T** targets, each with a known value $V_t$
- **W** weapon types, each with a limited missile inventory $m_w$
- Kill probability $p_{w,t}$ for weapon type $w$ against target $t$

Find the integer allocation $x_{w,t}$ (missiles of type $w$ fired at target $t$) that **maximises the total expected damage**:

$$\max \sum_{t=1}^{T} V_t \cdot Pk_t(\mathbf{x}_t)$$

subject to:

$$\sum_{t=1}^{T} x_{w,t} \leq m_w \quad \forall w, \qquad x_{w,t} \geq 0, \; \text{integer}$$

where the kill probability for target $t$ given allocation $\mathbf{x}_t$ is:

$$Pk_t(\mathbf{x}_t) = 1 - \prod_{w=1}^{W} (1 - p_{w,t})^{x_{w,t}}$$

The residual threat $f'$ (expected surviving target value) is then:

$$f' = \sum_{t} V_t - \text{optimal expected damage}$$

---

## Approach

| Step | Description |
|------|-------------|
| **State** | Remaining missile inventory vector $(m_1, m_2, \ldots, m_W)$ |
| **Stage** | Each target $t = 1, \ldots, T$ (treated sequentially) |
| **Backward DP** | $V(t, s) = \max_{x \leq s}\bigl[r_t(x) + V(t+1, s-x)\bigr]$, with $V(T+1,\cdot)=0$ |
| **Forward pass** | Greedy reconstruction of the optimal allocation sequence |

The state space is $\prod_w (m_w + 1)$ and the action space at each stage is the set of all integer vectors $x$ with $0 \leq x_w \leq s_w$. `@lru_cache` is used to avoid redundant reward evaluations.

---

## Repository Structure

```
WTA_DDP/
├── WTA_DDP.py          # Core implementation
├── requirements.txt    # Python dependencies
└── README.md
```

---

## Installation

```bash
git clone https://github.com/<your-username>/WTA_DDP.git
cd WTA_DDP
pip install -r requirements.txt
```

Python 3.9 or later is recommended.

---

## Quick Start

```python
import numpy as np
from WTA_DDP import WeaponTargetAssignment

# --- Problem definition ---
target_values = np.array([8, 14, 20, 12, 16])          # V_t

success_probabilities = np.array([                      # p[w, t]
    [0.5, 0.6, 0.4, 0.3, 0.7],
    [0.4, 0.5, 0.3, 0.7, 0.6],
    [0.3, 0.4, 0.5, 0.6, 0.4],
    [0.6, 0.3, 0.7, 0.5, 0.4],
    [0.7, 0.5, 0.6, 0.4, 0.5],
])

missiles = [1, 1, 1, 1, 2]                             # m_w

# --- Solve ---
wta = WeaponTargetAssignment(target_values, success_probabilities, missiles)
allocation, f_value = wta.run()
```

Or run the built-in example directly:

```bash
python WTA_DDP.py
```

---

## Output

The `run()` method prints per-stage DP tables and a final summary:

```
========== Optimal Allocation ==========
  Target 1: (0, 0, 0, 0, 1) missiles per weapon type
  Target 2: (0, 0, 0, 1, 0) missiles per weapon type
  ...
Residual threat f' : 24.3571
Elapsed time       : 0.84 seconds
=========================================
```

Results are also written to `results.csv` (DP stage tables + summary).

---

## API Reference

### `WeaponTargetAssignment(target_values, success_probabilities, missiles)`

| Parameter | Type | Description |
|-----------|------|-------------|
| `target_values` | array-like `(T,)` | Value of each target |
| `success_probabilities` | array-like `(W, T)` | Kill probability per weapon–target pair |
| `missiles` | array-like `(W,)` | Missile inventory per weapon type |

### `run(save_csv=True, filename="results.csv")`

Executes the full pipeline. Returns `(best_combination, f_value)`.

| Return | Type | Description |
|--------|------|-------------|
| `best_combination` | `list[tuple]` | Optimal allocation per target stage |
| `f_value` | `float` | Residual threat $f'$ |

---

## License

This project is released under the MIT License.
