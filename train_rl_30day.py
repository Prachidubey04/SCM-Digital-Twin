"""
Supply Chain Digital Twin - PPO Training and Fair 30-Day Evaluation

Run from the project root:
    python train_rl.py

Uses the existing DigitalTwin and SupplyChainEnv without modifying them.
The 10-day inventory coverage setting is applied consistently to training,
PPO evaluation, and the heuristic baseline.
"""

import os
import math
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from models.rl_environment import SupplyChainEnv


# Keep this aligned with the Digital Twin configuration that achieved 92.50%.
SIMULATION_DAYS = 30
INVENTORY_DAYS = 10

# Start with 10,000 transitions for a meaningful first training run.
# If training is still improving, increase this to 30,000 or more later.
TOTAL_TIMESTEPS = 10_000

MODEL_PATH = "models/ppo_supply_chain_exp2"



def make_env(simulation_days=SIMULATION_DAYS):
    """Create the same environment configuration for every stage."""
    return SupplyChainEnv(
        simulation_days=simulation_days,
        initial_inventory_mode="days_of_demand",
        inventory_days=INVENTORY_DAYS,
    )


def check_rl_environment():
    """Quickly validate the Gymnasium environment contract."""
    print("\n" + "=" * 65, flush=True)
    print("1. RL ENVIRONMENT CHECK", flush=True)
    print("=" * 65, flush=True)

    env = make_env(simulation_days=1)
    obs, info = env.reset(seed=42)

    assert obs.shape == (16,), f"Expected observation shape (16,), got {obs.shape}"
    assert obs.dtype == np.float32, f"Expected float32 observation, got {obs.dtype}"
    assert isinstance(info, dict), "reset() must return an info dictionary"

    next_obs, reward, terminated, truncated, step_info = env.step(1)
    assert next_obs.shape == (16,), f"Expected next observation shape (16,), got {next_obs.shape}"
    assert math.isfinite(float(reward)), f"Non-finite reward: {reward}"
    assert isinstance(terminated, bool), "terminated must be bool"
    assert isinstance(truncated, bool), "truncated must be bool"
    assert "replenishment_budget" in step_info, "Missing replenishment_budget in info"

    # Run the official checker on a fresh environment.
    check_env(make_env(simulation_days=2), warn=True)

    print("Observation space:", env.observation_space, flush=True)
    print("Action space:", env.action_space, flush=True)
    print(f"Inventory coverage: {INVENTORY_DAYS} days", flush=True)
    print("Environment check: PASSED", flush=True)
    env.close()


def run_smoke_test():
    """Small test that confirms PPO can train, save, reload, and act."""
    print("\n" + "=" * 65, flush=True)
    print("2. PPO SMOKE TEST", flush=True)
    print("=" * 65, flush=True)

    env = make_env(simulation_days=10)
    model = PPO(
        "MlpPolicy",
        env,
        verbose=0,
        learning_rate=3e-4,
        n_steps=16,
        batch_size=16,
        n_epochs=1,
        gamma=0.99,
        seed=42,
        device="cpu",
    )
    model.learn(total_timesteps=64)

    os.makedirs("models", exist_ok=True)
    smoke_path = "models/ppo_smoke_test"
    model.save(smoke_path)
    loaded_model = PPO.load(smoke_path, device="cpu")

    eval_env = make_env(simulation_days=10)
    obs, _ = eval_env.reset(seed=42)
    action, _ = loaded_model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = eval_env.step(int(action))

    print(f"Smoke-test action: {int(action)}", flush=True)
    print(f"Smoke-test reward: {float(reward):.3f}", flush=True)
    print("Smoke test: PASSED", flush=True)
    env.close()
    eval_env.close()


def run_episode_with_ppo(model, env, print_daily_actions=False):
    """Run one complete episode and return summary, reward, and demand trace."""
    obs, _ = env.reset(seed=42)
    initial_inventory = float(env.sim.wh_mgr.get_total_inventory())
    total_reward = 0.0
    demand_trace = []
    day = 0

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        total_reward += float(reward)
        day += 1
        # DigitalTwin stores the actual demand for this day in daily_history.
        demand_trace.append(float(env.sim.daily_history[-1]["daily_demand"]))

        if print_daily_actions:
            budget = float(info.get("replenishment_budget", 0.0))
            print(
                f"Day {day:02d} | Action {int(action)} | "
                f"Budget {budget:,.0f} units | Reward {float(reward):.2f}",
                flush=True,
            )

        if terminated or truncated:
            break

    return env.sim.get_summary(), total_reward, demand_trace, initial_inventory


def run_episode_with_heuristic(env):
    """Run the simulator's built-in heuristic policy for a full episode."""
    env.reset(seed=42)
    initial_inventory = float(env.sim.wh_mgr.get_total_inventory())
    total_reward = 0.0
    demand_trace = []

    while True:
        _, reward, terminated, info = env.sim.step(action=None)
        total_reward += float(reward)
        # DigitalTwin stores the actual demand for this day in daily_history.
        demand_trace.append(float(env.sim.daily_history[-1]["daily_demand"]))

        if terminated:
            break

    return env.sim.get_summary(), total_reward, demand_trace, initial_inventory


def print_comparison(baseline, ppo, baseline_reward, ppo_reward):
    """Print the main business metrics for both policies."""
    print("\n" + "=" * 88, flush=True)
    print(f"FAIR POLICY COMPARISON — {SIMULATION_DAYS} SIMULATION DAYS", flush=True)
    print("=" * 88, flush=True)
    print(f"{'Metric':<32} | {'Heuristic baseline':>23} | {'PPO agent':>23}", flush=True)
    print("-" * 88, flush=True)

    rows = [
        ("Total reward", baseline_reward, ppo_reward, "{:,.2f}"),
        ("Service level (%)", baseline.get("Service Level (%)", 0),
         ppo.get("Service Level (%)", 0), "{:,.2f}%"),
        ("Total demand", baseline.get("Total Demand", 0),
         ppo.get("Total Demand", 0), "{:,.2f}"),
        ("Total fulfilled", baseline.get("Total Fulfilled", 0),
         ppo.get("Total Fulfilled", 0), "{:,.2f}"),
        ("Total unfulfilled", baseline.get("Total Unfulfilled", 0),
         ppo.get("Total Unfulfilled", 0), "{:,.2f}"),
        ("Average inventory (units)", baseline.get("Average Inventory (Units)", 0),
         ppo.get("Average Inventory (Units)", 0), "{:,.2f}"),
        ("Transportation cost ($)", baseline.get("Total Transportation Cost ($)", 0),
         ppo.get("Total Transportation Cost ($)", 0), "${:,.2f}"),
        ("Warehouse cost ($)", baseline.get("Total Warehouse Cost ($)", 0),
         ppo.get("Total Warehouse Cost ($)", 0), "${:,.2f}"),
        ("Total cost ($)", baseline.get("Total Cost ($)", 0),
         ppo.get("Total Cost ($)", 0), "${:,.2f}"),
        ("Number of shipments", baseline.get("Number of Shipments", 0),
         ppo.get("Number of Shipments", 0), "{:,.0f}"),
    ]

    for label, base_value, ppo_value, fmt in rows:
        print(
            f"{label:<32} | {fmt.format(base_value):>23} | "
            f"{fmt.format(ppo_value):>23}",
            flush=True,
        )
    print("=" * 88, flush=True)


def train_and_evaluate():
    """Train PPO, save it, then evaluate PPO and heuristic over 30 days."""
    print("\n" + "=" * 65, flush=True)
    print("3. PPO TRAINING", flush=True)
    print("=" * 65, flush=True)
    print(f"Training horizon: {SIMULATION_DAYS} days per episode", flush=True)
    print(f"Initial inventory coverage: {INVENTORY_DAYS} days", flush=True)
    print(f"Training timesteps: {TOTAL_TIMESTEPS:,}", flush=True)
    print("Device: CPU (explicitly selected for reproducibility)", flush=True)

    train_env = make_env(simulation_days=SIMULATION_DAYS)
    model = PPO(
        "MlpPolicy",
        train_env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        n_epochs=5,
        gamma=0.99,
        seed=42,
        device="cpu",
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=False)

    os.makedirs("models", exist_ok=True)
    model.save(MODEL_PATH)
    print(f"\nSaved trained PPO model: {MODEL_PATH}.zip", flush=True)
    train_env.close()

    print("\n" + "=" * 65, flush=True)
    print("4. 30-DAY EVALUATION", flush=True)
    print("=" * 65, flush=True)

    ppo_env = make_env(simulation_days=SIMULATION_DAYS)
    ppo_summary, ppo_reward, ppo_demand, ppo_initial_inventory = run_episode_with_ppo(
        model, ppo_env, print_daily_actions=True
    )

    baseline_env = make_env(simulation_days=SIMULATION_DAYS)
    baseline_summary, baseline_reward, baseline_demand, baseline_initial_inventory = (
        run_episode_with_heuristic(baseline_env)
    )

    # Demand traces should match when both fresh environments use the same
    # deterministic simulator schedule. NaNs are treated as equal.
    same_length = len(ppo_demand) == len(baseline_demand)
    same_demand = (
        same_length
        and np.allclose(ppo_demand, baseline_demand, rtol=1e-7, atol=1e-6)
    )
    same_initial_inventory = math.isclose(
        ppo_initial_inventory, baseline_initial_inventory, rel_tol=1e-9, abs_tol=1e-6
    )

    print(f"\nDemand sequence identical: {'YES' if same_demand else 'NO'}", flush=True)
    print(
        f"Initial inventory totals match: {'YES' if same_initial_inventory else 'NO'} "
        f"(PPO={ppo_initial_inventory:,.2f}; heuristic={baseline_initial_inventory:,.2f})",
        flush=True,
    )

    if not same_demand:
        print(
            "WARNING: Demand traces did not match exactly. Treat this comparison as "
            "provisional and inspect the CustomerManager reset/schedule before drawing conclusions.",
            flush=True,
        )

    print_comparison(
        baseline_summary, ppo_summary, baseline_reward, ppo_reward
    )

    ppo_env.close()
    baseline_env.close()


def main():
    check_rl_environment()
    run_smoke_test()
    train_and_evaluate()


if __name__ == "__main__":
    main()
