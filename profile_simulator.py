
import time
from models.rl_environment import SupplyChainEnv

# Create the existing RL environment
env = SupplyChainEnv(simulation_days=10)

# Measure environment initialization
start = time.perf_counter()
obs, info = env.reset(seed=42)
print(f"Reset time: {time.perf_counter() - start:.2f} seconds")

# Measure individual simulation steps
for day in range(3):
    start = time.perf_counter()

    obs, reward, terminated, truncated, info = env.step(5)

    elapsed = time.perf_counter() - start

    print(
        f"Step {day + 1}: {elapsed:.2f} seconds | "
        f"Reward: {reward:.2f} | "
        f"Done: {terminated}"
    )

env.close()
