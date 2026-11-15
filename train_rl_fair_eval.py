"""
Supply Chain Digital Twin - PPO Reinforcement Learning Pipeline
==============================================================
This script implements closed-loop Reinforcement Learning (RL) using
Proximal Policy Optimization (PPO) from Stable-Baselines3.

Architecture Overview:
---------------------
1. Environment: SupplyChainEnv (Gymnasium wrapper around DigitalTwin)
2. State Space: Box(0, 1, shape=(16,), dtype=float32) - 16 normalized operational features
3. Action Space: Discrete(10) - replenishment budget levels
   - Each action selects a percentage of the network's reference daily capacity.
   - Exact ratios and budget values are defined by SupplyChainEnv in models/rl_environment.py.
   - The budget is a cap on replenishment quantity, not a guarantee of shipments.
4. Agent: Stable-Baselines3 PPO (MlpPolicy)
5. Reward: Multi-objective operational reward directly calculated by DigitalTwin

Workflow:
---------
Step 1: Direct Environment Validation & Stable-Baselines3 check_env()
Step 2: PPO Smoke Test (verification of training, save, load, and closed-loop inference)
Step 3: Multi-Day Training & Comparative Evaluation against Baseline Heuristic
"""

import os
import math
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from models.rl_environment import SupplyChainEnv


def check_rl_environment():
    """
    Step 1: Verify Gymnasium compliance and environment contract.
    Ensures state shape is (16,), action space is Discrete(10),
    and all step outputs are valid and finite.
    """
    print("=" * 50, flush=True)
    print("RL ENVIRONMENT CHECK", flush=True)
    print("=" * 50, flush=True)

    # Instantiate a lightweight 1-day environment for contract validation
    env = SupplyChainEnv(simulation_days=1)

    # 1. Check reset() return contract: (obs, info)
    obs, info = env.reset(seed=42)
    assert obs.shape == (16,), f"Expected observation shape (16,), got {obs.shape}"
    assert obs.dtype == np.float32, f"Expected float32 observation, got {obs.dtype}"
    assert isinstance(info, dict), f"Expected dict info, got {type(info)}"

    # 2. Check step() return contract: (obs, reward, terminated, truncated, info)
    test_action = 1
    next_obs, reward, terminated, truncated, info = env.step(test_action)
    assert next_obs.shape == (16,), f"Expected next_obs shape (16,), got {next_obs.shape}"
    assert math.isfinite(reward), f"Expected finite reward, got {reward}"
    assert isinstance(terminated, bool), f"Expected bool terminated, got {type(terminated)}"
    assert isinstance(truncated, bool), f"Expected bool truncated, got {type(truncated)}"
    assert isinstance(info, dict), f"Expected dict info, got {type(info)}"
    assert "replenishment_budget" in info, "Expected replenishment_budget in step info"

    # 3. Run official Stable-Baselines3 environment checker
    check_env(env, warn=True)

    print(f"Observation shape: {obs.shape}", flush=True)
    print(f"Action space: {env.action_space}", flush=True)
    print("Environment check: PASSED", flush=True)


def run_ppo_smoke_test():
    """
    Step 2: Rapid end-to-end smoke test.
    Confirms PPO can initialize, learn for 64 timesteps, save to disk,
    load from disk, predict an action, and execute it in the Digital Twin.
    """
    print("\n" + "=" * 50, flush=True)
    print("PPO SMOKE TEST", flush=True)
    print("=" * 50, flush=True)

    print("Training started...", flush=True)

    # Use a 10-day environment; the smoke test still trains for only 64 steps
    train_env = SupplyChainEnv(simulation_days=10)

    # Instantiate lightweight PPO model
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        verbose=0,
        learning_rate=3e-4,
        n_steps=16,
        batch_size=16,
        n_epochs=1,
        gamma=0.99,
        seed=42,
    )

    # Train for a genuinely tiny 64 timesteps
    model.learn(total_timesteps=64)
    print("Training completed.", flush=True)

    # Save model
    os.makedirs("models", exist_ok=True)
    model_path = "models/ppo_supply_chain"
    model.save(model_path)
    print("Model saved.", flush=True)

    # Load model
    loaded_model = PPO.load(model_path)
    print("Model loaded.", flush=True)

    # Test inference in a fresh evaluation environment
    eval_env = SupplyChainEnv(simulation_days=10)
    obs, info = eval_env.reset(seed=42)

    # Predict action using the trained agent
    action, _states = loaded_model.predict(obs, deterministic=True)
    action_val = int(action)

    # Execute action in the Digital Twin
    next_obs, reward, terminated, truncated, info = eval_env.step(action_val)
    budget = info.get("replenishment_budget", 0.0)

    print(f"Test action: {action_val}", flush=True)
    print(f"Budget: {budget:.0f} units", flush=True)
    print(f"Reward: {reward:.4f}", flush=True)
    print("PPO PIPELINE: PASSED", flush=True)


def run_multi_day_training(simulation_days: int = 10, total_timesteps: int = 500):
    """
    Step 3: Multi-day training and comparative evaluation against baseline.
    Trains the agent over a multi-day horizon and compares performance
    against the unmanaged heuristic baseline on the same horizon.
    """
    print("\n" + "=" * 70, flush=True)
    print(f"MULTI-DAY RL TRAINING & EVALUATION ({simulation_days} DAYS, {total_timesteps} TIMESTEPS)", flush=True)
    print("=" * 70, flush=True)

    # 1. Create training environment
    env = SupplyChainEnv(simulation_days=simulation_days)

    print(f"[1/3] Instantiating PPO agent on {simulation_days}-day Digital Twin...", flush=True)
    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=64,
        batch_size=32,
        n_epochs=3,
        gamma=0.99,
        seed=42,
    )

    print(f"\n[2/3] Training PPO for {total_timesteps} timesteps...", flush=True)
    model.learn(total_timesteps=total_timesteps)

    model_path = "models/ppo_supply_chain"
    model.save(model_path)
    print(f"[OK] Model saved to {model_path}.zip", flush=True)

    # 2. Evaluate PPO Agent
    print(f"\n[3/3] Evaluating Trained PPO Agent over {simulation_days} simulation days...", flush=True)
    eval_env = SupplyChainEnv(simulation_days=simulation_days)
    obs, info = eval_env.reset(seed=42)

    ppo_total_reward = 0.0
    ppo_actions = []
    ppo_budgets = []
    terminated = False

    print("-" * 70, flush=True)
    print(f"{'Day':<6} | {'Action':<8} | {'Replenishment Budget':<24} | {'Step Reward':<12}", flush=True)
    print("-" * 70, flush=True)

    while not terminated:
        action, _ = model.predict(obs, deterministic=True)
        action_val = int(action)

        obs, reward, terminated, truncated, step_info = eval_env.step(action_val)
        ppo_total_reward += reward
        budget = step_info.get("replenishment_budget", 0.0)

        ppo_actions.append(action_val)
        ppo_budgets.append(budget)

        current_day = step_info.get("current_day", len(ppo_actions))
        print(f"Day {current_day:<2d} | Action {action_val:<1d} | {budget:>6.0f} units/day{'':<10} | {reward:>8.2f}", flush=True)

    ppo_summary = eval_env.sim.get_summary()

    # 3. Evaluate Baseline Heuristic on the same simulation horizon
    print("\nRunning Baseline Heuristic for comparison...", flush=True)
    base_env = SupplyChainEnv(simulation_days=simulation_days)
    base_env.reset(seed=42)

    base_total_reward = 0.0
    done = False

    while not done:
        _, reward, done, sim_info = base_env.sim.step(action=None)
        base_total_reward += float(reward)

    base_summary = base_env.sim.get_summary()

    # 4. Verify that both policies experienced the same daily demand sequence.
    # Matching seeds alone is not enough; compare the actual simulator records.
    ppo_daily_demand = [
        float(day.get("daily_demand", 0.0))
        for day in eval_env.sim.daily_history
    ]
    baseline_daily_demand = [
        float(day.get("daily_demand", 0.0))
        for day in base_env.sim.daily_history
    ]
    same_horizon = len(ppo_daily_demand) == len(baseline_daily_demand)
    same_demand = (
        same_horizon
        and np.allclose(
            ppo_daily_demand,
            baseline_daily_demand,
            rtol=0.0,
            atol=1e-6,
        )
    )

    print("\\nEVALUATION FAIRNESS CHECK", flush=True)
    print(f"Days evaluated: PPO={len(ppo_daily_demand)}, Baseline={len(baseline_daily_demand)}", flush=True)
    print(f"Identical daily demand sequence: {'YES' if same_demand else 'NO'}", flush=True)
    if not same_demand:
        print(
            "[WARNING] Do not treat this comparison as fair until the demand "
            "schedule and initial conditions are aligned.",
            flush=True,
        )
    else:
        print(
            "The daily demand sequence matches. Initial inventory/reset conditions "
            "should still be kept identical when comparing policies.",
            flush=True,
        )

    # 5. Comparative Report Table
    print("\n" + "=" * 70, flush=True)
    print(f"COMPARATIVE PERFORMANCE REPORT ({simulation_days}-DAY HORIZON)", flush=True)
    print("=" * 70, flush=True)
    print(f"{'Performance Metric':<30} | {'Baseline Heuristic':>16} | {'Trained PPO Agent':>16}", flush=True)
    print("-" * 70, flush=True)
    print(f"{'Total Reward':<30} | {base_total_reward:>16.2f} | {ppo_total_reward:>16.2f}", flush=True)
    print(f"{'Service Level (%)':<30} | {base_summary['Service Level (%)']:>15.2f}% | {ppo_summary['Service Level (%)']:>15.2f}%", flush=True)
    print(f"{'Total Fulfilled':<30} | {base_summary['Total Fulfilled']:>16,.2f} | {ppo_summary['Total Fulfilled']:>16,.2f}", flush=True)
    print(f"{'Total Unfulfilled':<30} | {base_summary['Total Unfulfilled']:>16,.2f} | {ppo_summary['Total Unfulfilled']:>16,.2f}", flush=True)
    print(f"{'Average Inventory':<30} | {base_summary['Average Inventory (Units)']:>16,.2f} | {ppo_summary['Average Inventory (Units)']:>16,.2f}", flush=True)
    print(f"{'Total Transportation Cost':<30} | ${base_summary['Total Transportation Cost ($)']:>15,.2f} | ${ppo_summary['Total Transportation Cost ($)']:>15,.2f}", flush=True)
    print(f"{'Total Warehouse Cost':<30} | ${base_summary['Total Warehouse Cost ($)']:>15,.2f} | ${ppo_summary['Total Warehouse Cost ($)']:>15,.2f}", flush=True)
    print(f"{'Total Cost':<30} | ${base_summary['Total Cost ($)']:>15,.2f} | ${ppo_summary['Total Cost ($)']:>15,.2f}", flush=True)
    print(f"{'Number of Shipments':<30} | {base_summary['Number of Shipments']:>16d} | {ppo_summary['Number of Shipments']:>16d}", flush=True)
    print("=" * 70, flush=True)
    if ppo_summary["Service Level (%)"] < base_summary["Service Level (%)"]:
        print(
            "INTERPRETATION: PPO has a lower service level than the heuristic in this run. "
            "Its lower cost may reflect fewer shipments and more unfulfilled demand; "
            "do not claim an improvement from cost alone.",
            flush=True,
        )
    elif ppo_summary["Service Level (%)"] > base_summary["Service Level (%)"]:
        print(
            "INTERPRETATION: PPO has a higher service level in this run. "
            "Check cost and repeat across multiple seeds before claiming an improvement.",
            flush=True,
        )
    else:
        print(
            "INTERPRETATION: PPO and the heuristic have equal service levels in this run. "
            "Use cost and repeated evaluations to compare them.",
            flush=True,
        )


def main():
    # 1. Environment contract and compatibility verification
    check_rl_environment()

    # 2. PPO smoke test (train -> save -> load -> infer)
    run_ppo_smoke_test()

    # 3. 10-day training test (500 timesteps)
    run_multi_day_training(simulation_days=10, total_timesteps=500)


if __name__ == "__main__":
    main()
