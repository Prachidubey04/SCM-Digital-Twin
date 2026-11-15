from models.rl_environment import SupplyChainEnv


# Test one fixed RL action for the entire 30-day simulation.
def run_fixed_action(action):
    env = SupplyChainEnv(
        data_dir="data",
        simulation_days=30
    )

    # Reset the environment.
    obs, info = env.reset()

    total_reward = 0.0

    # Run all 30 simulation days.
    for day in range(30):
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

        if terminated or truncated:
            break

    # Get final Digital Twin results.
    summary = env.sim.get_summary()

    budget_val = info.get("replenishment_budget", 0.0)

    print("\n" + "=" * 60)
    print(f"FIXED ACTION: {action}")
    print("=" * 60)

    print(f"Replenishment per day : {budget_val:,.1f} units")
    print(f"Total Reward          : {total_reward:.4f}")
    print(f"Service Level         : {summary['Service Level (%)']:.2f}%")
    print(f"Total Fulfilled       : {summary['Total Fulfilled']:,.2f}")
    print(f"Total Unfulfilled     : {summary['Total Unfulfilled']:,.2f}")
    print(f"Average Inventory     : {summary['Average Inventory (Units)']:,.2f}")
    print(f"Total Cost            : ${summary['Total Cost ($)']:,.2f}")
    print(f"Number of Shipments   : {summary['Number of Shipments']}")
    print("=" * 60)


# Test three different policies.
run_fixed_action(0)
run_fixed_action(5)
run_fixed_action(9)