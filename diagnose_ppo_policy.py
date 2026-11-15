"""Diagnose PPO action selection without retraining or modifying the saved model.

Run from the SCM_Digital_Twin project root:
    python diagnose_ppo_policy.py
"""
from collections import Counter
import numpy as np
from stable_baselines3 import PPO
from models.rl_environment import SupplyChainEnv

MODEL_PATH = "models/ppo_supply_chain.zip"
SIMULATION_DAYS = 30
INVENTORY_DAYS = 10


def make_env():
    return SupplyChainEnv(
        simulation_days=SIMULATION_DAYS,
        initial_inventory_mode="days_of_demand",
        inventory_days=INVENTORY_DAYS,
    )


def run_episode(model, deterministic):
    env = make_env()
    obs, _ = env.reset(seed=42)
    actions = []
    for _ in range(SIMULATION_DAYS):
        action, _ = model.predict(obs, deterministic=deterministic)
        action = int(np.asarray(action).item())
        actions.append(action)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    env.close()
    return actions


def main():
    print("Loading saved PPO model (no training)...", flush=True)
    model = PPO.load(MODEL_PATH, device="cpu")

    # Inspect the policy's action probabilities at the initial state.
    env = make_env()
    obs, _ = env.reset(seed=42)
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    distribution = model.policy.get_distribution(obs_tensor)
    probabilities = distribution.distribution.probs.detach().cpu().numpy()[0]
    env.close()

    print("\nInitial-state action probabilities:")
    for action, probability in enumerate(probabilities):
        print(f"  Action {action}: {probability:.3f}")
    print(f"\nHighest-probability action at initial state: {int(np.argmax(probabilities))}")

    deterministic_actions = run_episode(model, deterministic=True)
    stochastic_actions = run_episode(model, deterministic=False)

    print("\n30-day deterministic action counts:")
    print(dict(sorted(Counter(deterministic_actions).items())))
    print("\n30-day stochastic action counts (sampled policy):")
    print(dict(sorted(Counter(stochastic_actions).items())))
    print("\nInterpretation:")
    if len(set(deterministic_actions)) == 1:
        print("Deterministic evaluation repeats one action. Check the probability distribution and stochastic counts before changing training.")
    else:
        print("Deterministic evaluation uses multiple actions; the earlier all-Action-7 run may depend on its evaluation trajectory or saved model version.")
    print("\nNo model or simulator files were changed.")


if __name__ == "__main__":
    main()
