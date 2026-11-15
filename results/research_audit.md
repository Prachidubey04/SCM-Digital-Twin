# Academic Research Methodology & Simulation Audit Report
**Project**: Supply Chain Digital Twin & Reinforcement Learning Decision-Support System  
**Audit Date**: September 2026  
**Scope**: Verification of academic soundness, data assumptions, state/action representations, transition dynamics, reward consistency, and experimental validity across all core simulator and RL modules.

---

## 1. Executive Summary

This audit assesses the methodological integrity of the Supply Chain Digital Twin simulation framework for academic publication and thesis defense. The system integrates seven real-world logistics CSV datasets (9,215 historical customer order records, 19 production plants, 11 origin ports, carrier freight tariffs, and warehouse holding costs) into a 30-day discrete-event simulator wrapped as a Gymnasium environment for Reinforcement Learning (PPO).

The audit verified that the core physics, mass conservation, and capacity constraints of the Digital Twin are strictly enforced. Key methodological nuances and real assumptions were identified, categorized, and documented below.

---

## 2. Evaluation Across 10 Research Methodological Dimensions

### 1. State Representation
* **Implementation**: 15-dimensional continuous state vector in `models/rl_environment.py`, scaled to $[0.0, 1.0]$.
* **Signals Captured**: Temporal progress, remaining horizon, normalized inventory, current demand, 3-day rolling demand trend, shortage ratio, inventory days of coverage, arriving pipeline supply today, active shipment load, 3-day incoming pipeline, plant output, plant capacity utilization, low-inventory SKU ratio, critical stockout SKU ratio, and cumulative service level.
* **Information Leakage Assessment**: At decision epoch $t$, state signals reflect observations strictly up to time $t$. Pipeline tracking uses shipments already dispatched into transit. Demand signals use current day or backward-looking rolling averages.
* **Academic Classification**: **ACCEPTABLE**
* **Academic Rationale**: The observation vector is Markovian with respect to the decision-maker's information set at time $t$. The static reference scale uses historical aggregate demand, representing an established baseline demand forecast standard in inventory theory.

---

### 2. Action Representation & Feasibility
* **Implementation**: Strategic action space `Discrete(10)` in `models/rl_environment.py`.
  * Action 0: No replenishment (preserve capacity).
  * Actions 1–3: Top-1 risk position at $0.5\times, 1.0\times, 1.5\times$ target coverage.
  * Actions 4–6: Top-3 risk positions at $0.5\times, 1.0\times, 1.5\times$ target coverage.
  * Actions 7–9: Top-5 risk positions at $0.5\times, 1.0\times, 1.5\times$ target coverage.
* **Operational Translation**: `DigitalTwin._rank_replenishment_targets()` maps the discrete action to physical manufacturing requests based on projected stock deficits. Physical feasibility is guaranteed by verifying `can_produce(plant, product)` and capping allocation at available `daily_capacity`.
* **Input Robustness**: Conversion in `SupplyChainEnv.step()` (`action_value = int(action)`) can fail with a `TypeError` if passed a 1-D NumPy array rather than a scalar or 0-D array.
* **Academic Classification**: **MINOR**
* **Academic Rationale**: Hierarchical action abstractions are academically valid for large-scale multi-echelon networks. Robust array scalar conversion is required for compatibility across different test frameworks and RL wrappers.

---

### 3. Transition Dynamics & Mass Conservation
* **Implementation**: Sequential discrete-time state transitions ($t \to t+1$) in `DigitalTwin.step()`:
  1. Clock increment $t \leftarrow t + 1$.
  2. Daily manufacturing capacity reset to plant maximums.
  3. Arriving shipments added to on-hand warehouse inventory.
  4. Daily customer order batches processed; demand fulfilled up to available stock.
  5. Replenishment policy evaluated, capacity allocated, and transit shipments dispatched.
  6. End-of-day warehouse holding costs and freight transportation costs accumulated.
  7. State metrics, daily snapshot, and normalized reward calculated.
* **Conservation Laws**:
  * Demand fulfillment satisfies: $\text{Fulfilled} \le \text{Demand}$ and $\text{Fulfilled} \le \text{On-Hand Inventory}$.
  * Unfulfilled demand is strictly non-negative: $\text{Unfulfilled} = \text{Demand} - \text{Fulfilled}$.
  * Warehouse balances are strictly non-negative: enforced via assertion check in `WarehouseManager.fulfill_demand()`.
* **Academic Classification**: **ACCEPTABLE**
* **Academic Rationale**: The transition sequence correctly aligns operational precedence: inbound arrivals are available for same-day customer orders, while same-day production is dispatched into transit subject to transit lead time.

---

### 4. Reward Function Formulation
* **Implementation**: Normalized multi-objective operational reward in `DigitalTwin.step()`:
  $$R_t = 10.0 \cdot \left(\frac{\text{Fulfilled}_t}{\text{Demand}_t}\right) - 12.0 \cdot \left(\frac{\text{Unfulfilled}_t}{\text{Demand}_t}\right) - 2.0 \cdot \min\left(\frac{\text{Inv}_t}{\text{Demand}_t}, 5\right) - 0.05 \cdot \ln(1 + \text{Cost}_t) - \min\left(\frac{\text{Prod}_t}{\text{Demand}_t}, 5\right)$$
* **Reward Consistency**: Both the baseline heuristic and the PPO agent accumulate rewards using the exact same underlying reward calculation.
* **Academic Classification**: **ACCEPTABLE**
* **Academic Rationale**: Using normalized ratios rather than raw multi-million unit quantities prevents gradient explosion during RL policy optimization and balances conflicting operational objectives (maximizing customer service vs. minimizing holding/transportation costs).

---

### 5. Episode Termination
* **Implementation**: Finite-horizon discrete episode of $T = 30$ days (`done = current_day >= simulation_days`).
* **Consistency**: Identical termination criteria applied to baseline heuristic, PPO policy evaluation, and fixed-action benchmark policies.
* **Academic Classification**: **ACCEPTABLE**
* **Academic Rationale**: Finite-horizon formulations accurately reflect operational planning cycles in supply chain contracts.

---

### 6. Baseline Policy Definition
* **Implementation**: Decentralized $(s, Q)$ reorder-point policy: checks every compatible plant-product pair; if on-hand inventory $< 500$ units, requests batch of $1,000$ units.
* **Characteristics**: Uncoordinated SKU-level requests compete for daily plant capacity on a first-come basis, generating 590 separate freight shipments across the 30-day horizon.
* **Academic Classification**: **ACCEPTABLE**
* **Academic Rationale**: Represents standard industrial heuristic practice where localized inventory thresholds trigger purchase/production orders without global multi-product risk prioritization.

---

### 7. PPO Training & Generalization Context
* **Implementation**: Stable-Baselines3 PPO (`MlpPolicy`, learning rate $3 \times 10^{-4}$, $n\_steps=256$, batch size 64, 2 epochs per update, $\gamma = 0.99$, seed 42) trained on `SupplyChainEnv`.
* **Academic Limitation**: The environment uses historical orders partitioned from `OrderList.csv`. Because customer orders are deterministically partitioned into daily batches, the RL agent operates on a deterministic historical trace. Evaluating on the same trace tests historical policy optimization and trajectory control, rather than out-of-sample stochastic generalization.
* **Academic Classification**: **IMPORTANT**
* **Academic Rationale**: In peer-reviewed literature, deterministic replay must be explicitly documented. Authors must not claim out-of-sample stochastic generalization when evaluating on deterministic historical trace replay.

---

### 8. Evaluation Methodology
* **Implementation**: Side-by-side comparative benchmarking against identical initial conditions ($S_0$, seed 42, 7 days of initial demand coverage).
* **Metrics Reported**: Total RL Reward, Cumulative Service Level (%), Fulfilled Demand, Unfulfilled Shortage, Average On-Hand Inventory, Dispatched Shipments, Transportation Cost, Warehouse Holding Cost, and Total Supply Chain Cost.
* **Academic Classification**: **ACCEPTABLE**
* **Academic Rationale**: Dual reporting of financial costs, operational service levels, and physical logistics volumes (shipment counts) avoids one-dimensional evaluation biases.

---

### 9. Supply-Chain Physical Constraints
* **Capacity Constraints**: Plant daily capacity (`WhCapacities.csv`) enforced via `PlantManager.allocate_capacity()`. Total network manufacturing throughput cannot exceed physical capacity.
* **Manufacturing Feasibility**: Product assignment (`ProductsPerPlant.csv`) strictly verified via `PlantManager.can_produce()`.
* **Non-Negativity**: Inventory cannot fall below zero.
* **Tariffs & Lead Times**: Calculated dynamically via `TransportationManager.calculate_freight()` from `FreightRates.csv`.
* **Academic Classification**: **ACCEPTABLE**
* **Academic Rationale**: Enforcing hard physical constraints prevents the RL agent from learning unrealistic policies that exploit unmodeled capacity.

---

### 10. Data-to-Simulation Assumptions & Code Integrity
* **Distinction of Data vs. Assumptions**:
  * **Empirical (From CSVs)**: Order quantities and customer destinations (`OrderList.csv`), plant daily capacities (`WhCapacities.csv`), warehouse unit holding costs (`WhCosts.csv`), freight tariffs and lane transit times (`FreightRates.csv`), plant-port linkages (`PlantPorts.csv`), and plant-product matrices (`ProductsPerPlant.csv`).
  * **Simulation Modeling Assumptions**: Partitioning 9,215 orders into 30 uniform daily batches; initializing warehouse stock at 7 days of historical average demand; default internal replenishment transit lead time of 2 days via carrier `V44_3`.
* **Code Defects Identified**:
  * `models/customer.py:71`: Method `get_total_historical_demand()` missing `self` argument (`def get_total_historical_demand() -> float:`).
  * `models/rl_environment.py:439`: `action_value = int(action)` raises `TypeError` when passed 1-D NumPy array inputs like `np.array([3])`.
* **Academic Classification**: **IMPORTANT**
* **Academic Rationale**: Methodological transparency requires clearly delineating empirical data from modeling assumptions. Code defects in class methods must be resolved to ensure experimental reproducibility.

---

## 3. Summary of Identified Issues and Action Plan

| ID | Issue Description | Severity | Area | Proposed Action |
|---|---|---|---|---|
| M1 | `models/customer.py:71` missing `self` in `get_total_historical_demand()` | IMPORTANT | Customer Model | Add `self` parameter to method signature |
| M2 | `models/rl_environment.py:439` scalar extraction raises on 1D arrays | MINOR | RL Environment | Use robust scalar extraction (`np.asarray(action).item()`) |
| M3 | Document empirical CSV data vs. simulation assumptions | IMPORTANT | Methodology | Explicitly delineate in academic documentation |
| M4 | Deterministic historical replay context of PPO evaluation | IMPORTANT | RL Evaluation | Document deterministic evaluation scope; do not claim out-of-sample generalization |
| M5 | Standalone multi-policy experiment runner needed | IMPORTANT | Framework | Create `results/run_experiments.py` for reproducible multi-policy and sensitivity testing |
