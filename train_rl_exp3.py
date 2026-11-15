"""SCM Digital Twin PPO Experiment 3: service-prioritised reward.

Run from the SCM_Digital_Twin project root:
    python train_rl_exp3.py

Copy digital_twin_exp3.py into your project's models/ folder first.
Existing models and the standard digital_twin.py are not overwritten.
"""
import os
import sys
import importlib.util
import math
import numpy as np
from stable_baselines3 import PPO

SIMULATION_DAYS = 30
INVENTORY_DAYS = 10
TOTAL_TIMESTEPS = 15000
EXP2_MODEL_PATH = "models/ppo_supply_chain_exp2.zip"
OUTPUT_MODEL_PATH = "models/ppo_supply_chain_exp3"


def load_exp3_environment():
    module_name = "models.digital_twin_exp3"
    module_path = os.path.join("models", "digital_twin_exp3.py")
    if not os.path.exists(module_path):
        raise FileNotFoundError(
            f"Missing {module_path}. Copy digital_twin_exp3.py into your models folder."
        )
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    exp3_module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = exp3_module
    spec.loader.exec_module(exp3_module)

    # Change only the class reference used by this script's environment.
    import models.digital_twin as standard_twin_module
    standard_twin_module.DigitalTwin = exp3_module.DigitalTwin
    sys.modules.pop("models.rl_environment", None)
    from models.rl_environment import SupplyChainEnv
    return SupplyChainEnv


def make_env(SupplyChainEnv):
    return SupplyChainEnv(
        simulation_days=SIMULATION_DAYS,
        initial_inventory_mode="days_of_demand",
        inventory_days=INVENTORY_DAYS,
    )


def eval_policy(model, SupplyChainEnv, label):
    env = make_env(SupplyChainEnv)
    obs, _ = env.reset(seed=42)
    initial_inventory = float(env.sim.wh_mgr.get_total_inventory())
    total_reward, demand_trace, actions = 0.0, [], {}
    for day in range(SIMULATION_DAYS):
        action, _ = model.predict(obs, deterministic=True)
        action = int(np.asarray(action).item())
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        actions[action] = actions.get(action, 0) + 1
        demand_trace.append(float(env.sim.daily_history[-1]["daily_demand"]))
        if label == "Experiment 3 PPO":
            print(f"Day {day+1:02d} | Action {action} | Budget {float(info.get('replenishment_budget', 0)):,.0f} units | Reward {float(reward):.2f}", flush=True)
        if terminated or truncated:
            break
    summary = env.sim.get_summary()
    env.close()
    return summary, total_reward, demand_trace, initial_inventory, actions


def eval_heuristic(SupplyChainEnv):
    env = make_env(SupplyChainEnv)
    env.reset(seed=42)
    initial_inventory = float(env.sim.wh_mgr.get_total_inventory())
    total_reward, demand_trace = 0.0, []
    while True:
        _, reward, done, info = env.sim.step(action=None)
        total_reward += float(reward)
        demand_trace.append(float(env.sim.daily_history[-1]["daily_demand"]))
        if done:
            break
    summary = env.sim.get_summary()
    env.close()
    return summary, total_reward, demand_trace, initial_inventory


def main():
    os.makedirs("models", exist_ok=True)
    SupplyChainEnv = load_exp3_environment()
    print("=" * 76, flush=True)
    print("PPO EXPERIMENT 3 — SERVICE-PRIORITISED REWARD", flush=True)
    print(f"Horizon: {SIMULATION_DAYS} days | Coverage: {INVENTORY_DAYS} days", flush=True)
    print(f"Training: {TOTAL_TIMESTEPS:,} timesteps | Device: CPU", flush=True)
    print("Reward: fulfillment +14, shortage -18, inventory -1.5; cost/production unchanged", flush=True)
    print("=" * 76, flush=True)

    train_env = make_env(SupplyChainEnv)
    model = PPO(
        "MlpPolicy", train_env, verbose=1,
        learning_rate=2e-4, n_steps=256, batch_size=64,
        n_epochs=5, gamma=0.99, seed=44, device="cpu",
    )
    model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=False)
    model.save(OUTPUT_MODEL_PATH)
    train_env.close()
    print(f"\nSaved new model: {OUTPUT_MODEL_PATH}.zip", flush=True)

    exp2 = PPO.load(EXP2_MODEL_PATH, device="cpu") if os.path.exists(EXP2_MODEL_PATH) else None
    if exp2 is None:
        print(f"NOTE: {EXP2_MODEL_PATH} not found; comparing heuristic and Experiment 3 only.", flush=True)

    print("\nEvaluating heuristic on the fixed scenario...", flush=True)
    base = eval_heuristic(SupplyChainEnv)
    results = {"Heuristic": base}
    if exp2 is not None:
        print("\nEvaluating Experiment 2 PPO...", flush=True)
        results["Experiment 2 PPO"] = eval_policy(exp2, SupplyChainEnv, "Experiment 2 PPO")
    print("\nEvaluating Experiment 3 PPO...", flush=True)
    results["Experiment 3 PPO"] = eval_policy(model, SupplyChainEnv, "Experiment 3 PPO")

    labels = list(results)
    print("\n" + "=" * 112, flush=True)
    print("EXPERIMENT 3 — 30-DAY OPERATIONAL COMPARISON", flush=True)
    print(f"{'Metric':<31} | " + " | ".join(f"{x:>24}" for x in labels), flush=True)
    print("-" * 112, flush=True)
    metrics = [
        ("Service level (%)", "Service Level (%)", "{:.2f}%"),
        ("Total fulfilled", "Total Fulfilled", "{:,.0f}"),
        ("Total unfulfilled", "Total Unfulfilled", "{:,.0f}"),
        ("Average inventory", "Average Inventory (Units)", "{:,.0f}"),
        ("Transportation cost ($)", "Total Transportation Cost ($)", "${:,.2f}"),
        ("Warehouse cost ($)", "Total Warehouse Cost ($)", "${:,.2f}"),
        ("Total cost ($)", "Total Cost ($)", "${:,.2f}"),
        ("Shipments", "Number of Shipments", "{:,.0f}"),
    ]
    for display, key, fmt in metrics:
        vals = [fmt.format(results[name][0].get(key, 0)) for name in labels]
        print(f"{display:<31} | " + " | ".join(f"{v:>24}" for v in vals), flush=True)

    ref_demand, ref_inventory = results["Heuristic"][2], results["Heuristic"][3]
    for name in labels:
        demand, inventory = results[name][2], results[name][3]
        print(
            f"Fairness {name}: demand_match={len(demand)==len(ref_demand) and np.allclose(demand, ref_demand, atol=1e-6)}; "
            f"initial_inventory_match={math.isclose(inventory, ref_inventory, rel_tol=1e-9, abs_tol=1e-6)}",
            flush=True,
        )
    print("NOTE: Reward totals are not directly comparable because Experiment 3 changes the reward formula.", flush=True)
    print("Original simulator and saved PPO models were not overwritten.", flush=True)


if __name__ == "__main__":
    main()
