"""Inspect the saved PPO policy at different states in one 30-day episode.

Run from the SCM_Digital_Twin project root:
    python diagnose_ppo_states.py

This script loads the model and reads policy probabilities only. It does not
train, save, or modify the model or simulator files.
"""
import numpy as np
from stable_baselines3 import PPO
from models.rl_environment import SupplyChainEnv

MODEL_PATH = "models/ppo_supply_chain.zip"
SIMULATION_DAYS = 30
INVENTORY_DAYS = 10

# Feature order documented in the current SupplyChainEnv implementation.
FEATURE_NAMES = [
    "day", "days_remaining", "inventory", "demand", "recent_demand",
    "pressure", "shortage", "coverage", "incoming", "active_shipments",
    "near_term_incoming", "production", "plant_capacity_utilization",
    "low_inventory_ratio", "critical_inventory_ratio", "cumulative_service_level",
]


def make_env():
    return SupplyChainEnv(
        simulation_days=SIMULATION_DAYS,
        initial_inventory_mode="days_of_demand",
        inventory_days=INVENTORY_DAYS,
    )


def main():
    print("Loading saved PPO model (no training)...", flush=True)
    model = PPO.load(MODEL_PATH, device="cpu")
    env = make_env()
    obs, _ = env.reset(seed=42)

    # Inspect selected points along one deterministic PPO rollout.
    checkpoints = {1, 5, 10, 15, 20, 25, 30}
    print("\nPolicy probabilities at selected states")
    print("(probabilities are shown as percentages; no files are changed)\n")

    for day in range(1, SIMULATION_DAYS + 1):
        obs_tensor, _ = model.policy.obs_to_tensor(obs)
        distribution = model.policy.get_distribution(obs_tensor)
        probs = distribution.distribution.probs.detach().cpu().numpy()[0]
        action, _ = model.predict(obs, deterministic=True)
        action = int(np.asarray(action).item())

        if day in checkpoints:
            print(f"--- Day {day:02d} ---")
            print(f"Deterministic action: {action}")
            print("Top 3 actions:")
            top = np.argsort(probs)[::-1][:3]
            for idx in top:
                print(f"  Action {int(idx)}: {probs[idx] * 100:.1f}%")
            print("Observation features (normalized values):")
            flat_obs = np.asarray(obs).reshape(-1)
            for i, value in enumerate(flat_obs):
                name = FEATURE_NAMES[i] if i < len(FEATURE_NAMES) else f"feature_{i}"
                print(f"  {name}: {float(value):.4f}")
            print()

        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break

    env.close()
    print("Done. The model, simulator, and training files were not modified.")


if __name__ == "__main__":
    main()
