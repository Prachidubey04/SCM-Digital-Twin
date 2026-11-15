
import cProfile
import pstats
from models.rl_environment import SupplyChainEnv

env = SupplyChainEnv(simulation_days=10)
env.reset(seed=42)

# Profile one complete day of the simulation
profiler = cProfile.Profile()
profiler.enable()

env.step(5)

profiler.disable()

# Show the 15 functions taking the most cumulative time
stats = pstats.Stats(profiler)
stats.strip_dirs().sort_stats("cumulative").print_stats(15)

env.close()
