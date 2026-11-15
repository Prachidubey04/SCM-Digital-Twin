from models.rl_environment import SupplyChainEnv


# Test the four important action levels.
actions_to_test = [0, 1, 5, 10]


for action in actions_to_test:

    # Create a fresh environment for each test.
    env = SupplyChainEnv(simulation_days=30)

    # Reset the environment.
    obs, info = env.reset(seed=42)

    # Execute one simulation day.
    next_obs, reward, terminated, truncated, info = env.step(action)

    # Get the day's simulation snapshot.
    snapshot = info["snapshot"]

    # Print the results.
    print("=" * 60)
    print(f"RL Action: {action}")
    print(f"Replenishment Quantity: {action * 500} units")
    print(f"Daily Production: {snapshot.get('daily_production', 0):,.2f}")
    print(f"Daily Fulfilled: {snapshot.get('daily_fulfilled', 0):,.2f}")
    print(f"Daily Unfulfilled: {snapshot.get('daily_unfulfilled', 0):,.2f}")
    print(f"Total Inventory: {snapshot.get('total_inventory', 0):,.2f}")
    print(f"Transport Cost: {snapshot.get('daily_transport_cost', 0):,.2f}")
    print(f"Warehouse Cost: {snapshot.get('daily_warehouse_cost', 0):,.2f}")
    print(f"Reward: {reward:.4f}")