"""SCM Digital Twin - PPO Experiment 2 (30-day controlled comparison)

Run from the SCM_Digital_Twin project root:
    python train_rl_exp2_30day.py

Keeps the original models/ppo_supply_chain.zip untouched and saves the new
model to models/ppo_supply_chain_exp2.zip. Does not modify simulator files.
"""

import os
import math
import numpy as np
from stable_baselines3 import PPO
from models.rl_environment import SupplyChainEnv

SIMULATION_DAYS = 30
INVENTORY_DAYS = 10
TOTAL_TIMESTEPS = 30_000
ORIGINAL_MODEL_PATH = "models/ppo_supply_chain.zip"
NEW_MODEL_PATH = "models/ppo_supply_chain_exp2"


def make_env():
    return SupplyChainEnv(
        simulation_days=SIMULATION_DAYS,
        initial_inventory_mode="days_of_demand",
        inventory_days=INVENTORY_DAYS,
    )


def evaluate_ppo(model, label):
    env = make_env()
    obs, _ = env.reset(seed=42)
    initial_inventory = float(env.sim.wh_mgr.get_total_inventory())
    total_reward = 0.0
    demand_trace = []
    action_counts = {}

    for day in range(SIMULATION_DAYS):
        action, _ = model.predict(obs, deterministic=True)
        action = int(np.asarray(action).item())
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        action_counts[action] = action_counts.get(action, 0) + 1
        demand_trace.append(float(env.sim.daily_history[-1]["daily_demand"]))

        if label == "Experiment 2 PPO":
            print(
                f"Day {day + 1:02d} | Action {action} | "
                f"Budget {float(info.get('replenishment_budget', 0.0)):,.0f} units | "
                f"Reward {float(reward):.2f}",
                flush=True,
            )
        if terminated or truncated:
            break

    summary = env.sim.get_summary()
    env.close()
    return summary, total_reward, demand_trace, initial_inventory, action_counts


def evaluate_heuristic():
    env = make_env()
    env.reset(seed=42)
    initial_inventory = float(env.sim.wh_mgr.get_total_inventory())
    total_reward = 0.0
    demand_trace = []

    while True:
        _, reward, terminated, info = env.sim.step(action=None)
        total_reward += float(reward)
        demand_trace.append(float(env.sim.daily_history[-1]["daily_demand"]))
        if terminated:
            break

    summary = env.sim.get_summary()
    env.close()
    return summary, total_reward, demand_trace, initial_inventory


def print_comparison(results):
    print("\n" + "=" * 104, flush=True)
    print("EXPERIMENT 2 — FAIR 30-DAY COMPARISON", flush=True)
    print("=" * 104, flush=True)
    print(f"{'Metric':<32} | {'Heuristic':>21} | {'Original PPO':>21} | {'Experiment 2 PPO':>21}", flush=True)
    print("-" * 104, flush=True)

    metrics = [
        ("Total reward", "reward", "{:,.2f}"),
        ("Service level (%)", "Service Level (%)", "{:,.2f}%"),
        ("Total demand", "Total Demand", "{:,.2f}"),
        ("Total fulfilled", "Total Fulfilled", "{:,.2f}"),
        ("Total unfulfilled", "Total Unfulfilled", "{:,.2f}"),
        ("Average inventory (units)", "Average Inventory (Units)", "{:,.2f}"),
        ("Transportation cost ($)", "Total Transportation Cost ($)", "${:,.2f}"),
        ("Warehouse cost ($)", "Total Warehouse Cost ($)", "${:,.2f}"),
        ("Total cost ($)", "Total Cost ($)", "${:,.2f}"),
        ("Number of shipments", "Number of Shipments", "{:,.0f}"),
    ]

    for label, key, fmt in metrics:
        values = []
        for name in ("Heuristic", "Original PPO", "Experiment 2 PPO"):
            source = results[name]
            value = source["reward"] if key == "reward" else source["summary"].get(key, 0)
            values.append(fmt.format(value))
        print(f"{label:<32} | {values[0]:>21} | {values[1]:>21} | {values[2]:>21}", flush=True)
    print("=" * 104, flush=True)


def main():
    if not os.path.exists(ORIGINAL_MODEL_PATH):
        raise FileNotFoundError(
            f"Original model not found: {ORIGINAL_MODEL_PATH}. "
            "Run this script from your SCM_Digital_Twin project root."
        )

    print("Loading original PPO model (will not be overwritten)...", flush=True)
    original_model = PPO.load(ORIGINAL_MODEL_PATH, device="cpu")

    print("\nTraining Experiment 2 PPO", flush=True)
    print(f"Horizon: {SIMULATION_DAYS} days | Inventory coverage: {INVENTORY_DAYS} days", flush=True)
    print(f"Timesteps: {TOTAL_TIMESTEPS:,} | Device: CPU", flush=True)
    print(f"Output: {NEW_MODEL_PATH}.zip", flush=True)

    train_env = make_env()
    new_model = PPO(
        "MlpPolicy",
        train_env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        n_epochs=5,
        gamma=0.99,
        seed=43,
        device="cpu",
    )
    new_model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=False)

    os.makedirs("models", exist_ok=True)
    new_model.save(NEW_MODEL_PATH)
    print(f"\nSaved Experiment 2 model: {NEW_MODEL_PATH}.zip", flush=True)
    train_env.close()

    print("\nEvaluating original PPO on the fixed 30-day scenario...", flush=True)
    old_summary, old_reward, old_demand, old_inventory, old_actions = evaluate_ppo(
        original_model, "Original PPO"
    )
    print("\nEvaluating Experiment 2 PPO on the same scenario...", flush=True)
    new_summary, new_reward, new_demand, new_inventory, new_actions = evaluate_ppo(
        new_model, "Experiment 2 PPO"
    )
    print("\nEvaluating heuristic baseline on the same scenario...", flush=True)
    base_summary, base_reward, base_demand, base_inventory = evaluate_heuristic()

    print(f"\nDemand traces match (heuristic/original PPO): {len(base_demand) == len(old_demand) and np.allclose(base_demand, old_demand)}", flush=True)
    print(f"Demand traces match (heuristic/Experiment 2): {len(base_demand) == len(new_demand) and np.allclose(base_demand, new_demand)}", flush=True)
    print(f"Initial inventory totals match: {math.isclose(base_inventory, old_inventory, rel_tol=1e-9, abs_tol=1e-6) and math.isclose(base_inventory, new_inventory, rel_tol=1e-9, abs_tol=1e-6)}", flush=True)
    print(f"Original PPO deterministic action counts: {dict(sorted(old_actions.items()))}", flush=True)
    print(f"Experiment 2 deterministic action counts: {dict(sorted(new_actions.items()))}", flush=True)

    results = {
        "Heuristic": {"summary": base_summary, "reward": base_reward},
        "Original PPO": {"summary": old_summary, "reward": old_reward},
        "Experiment 2 PPO": {"summary": new_summary, "reward": new_reward},
    }
    print_comparison(results)
    print("\nOriginal model preserved. Simulator and environment files were not modified.", flush=True)


if __name__ == "__main__":
    main()
