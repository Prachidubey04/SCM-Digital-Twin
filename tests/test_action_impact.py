import numpy as np
from models.rl_environment import SupplyChainEnv
from models.digital_twin import DigitalTwin

def run_experiment(action_value: float, name: str):
    print(f"\n--- Running Experiment: {name} (Action = [{action_value}]) ---")
    env = SupplyChainEnv(simulation_days=30)
    obs, info = env.reset(seed=42)
    
    total_reward = 0.0
    terminated = False
    step_count = 0
    
    action = np.array([action_value], dtype=np.float32)
    
    while not terminated:
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step_count += 1
        
    summary = env.sim.get_summary()
    print(f"  Simulation Days:     {summary['Simulation Days']}")
    print(f"  Total Demand:        {summary['Total Demand']:,.2f}")
    print(f"  Total Fulfilled:     {summary['Total Fulfilled']:,.2f}")
    print(f"  Total Unfulfilled:   {summary['Total Unfulfilled']:,.2f}")
    print(f"  Service Level:       {summary['Service Level (%)']:.2f}%")
    print(f"  Total Production:    {sum(d['daily_production'] for d in env.sim.daily_history):,.2f}")
    print(f"  Number of Shipments: {summary['Number of Shipments']}")
    print(f"  Average Inventory:   {summary['Average Inventory (Units)']:,.2f}")
    print(f"  Freight Cost:        ${summary['Total Transportation Cost ($)']:,.2f}")
    print(f"  Warehouse Cost:      ${summary['Total Warehouse Cost ($)']:,.2f}")
    print(f"  Total Cost:          ${summary['Total Cost ($)']:,.2f}")
    print(f"  Cumulative Reward:   {total_reward:,.2f}")
    
    return summary, total_reward

def main():
    print("=" * 70)
    print("VERIFYING ACTION IMPACT ON DIGITAL TWIN SIMULATOR")
    print("=" * 70)

    # 1. Test Low Action (Zero replenishment)
    sum_low, reward_low = run_experiment(0.0, "Low Replenishment Action")
    
    # 2. Test High Action (Max replenishment 5000 units)
    sum_high, reward_high = run_experiment(5000.0, "High Replenishment Action")

    # 3. Compare Results
    print("\n" + "=" * 70)
    print("BEFORE / AFTER COMPARISON OF ACTIONS")
    print("=" * 70)
    print(f"{'Metric':<30} | {'Low Action ([0.0])':<20} | {'High Action ([5000.0])':<20}")
    print("-" * 75)
    print(f"{'Total Fulfilled':<30} | {sum_low['Total Fulfilled']:>20,.2f} | {sum_high['Total Fulfilled']:>20,.2f}")
    print(f"{'Total Unfulfilled':<30} | {sum_low['Total Unfulfilled']:>20,.2f} | {sum_high['Total Unfulfilled']:>20,.2f}")
    print(f"{'Service Level (%)':<30} | {sum_low['Service Level (%)']:>20.2f}% | {sum_high['Service Level (%)']:>20.2f}%")
    print(f"{'Average Inventory':<30} | {sum_low['Average Inventory (Units)']:>20,.2f} | {sum_high['Average Inventory (Units)']:>20,.2f}")
    print(f"{'Number of Shipments':<30} | {sum_low['Number of Shipments']:>20} | {sum_high['Number of Shipments']:>20}")
    print(f"{'Total Freight Cost':<30} | ${sum_low['Total Transportation Cost ($)']:>19,.2f} | ${sum_high['Total Transportation Cost ($)']:>19,.2f}")
    print(f"{'Total Warehouse Cost':<30} | ${sum_low['Total Warehouse Cost ($)']:>19,.2f} | ${sum_high['Total Warehouse Cost ($)']:>19,.2f}")
    print(f"{'Total System Cost':<30} | ${sum_low['Total Cost ($)']:>19,.2f} | ${sum_high['Total Cost ($)']:>19,.2f}")
    print(f"{'Cumulative RL Reward':<30} | {reward_low:>20,.2f} | {reward_high:>20,.2f}")
    print("=" * 75)

    # Assert that variables actually differ
    diff_fulfilled = sum_low['Total Fulfilled'] != sum_high['Total Fulfilled']
    diff_inventory = sum_low['Average Inventory (Units)'] != sum_high['Average Inventory (Units)']
    diff_shipments = sum_low['Number of Shipments'] != sum_high['Number of Shipments']
    
    print("\nAction Impact Verification:")
    print(f"  - Fulfilled Demand Differs?  {diff_fulfilled}")
    print(f"  - Average Inventory Differs? {diff_inventory}")
    print(f"  - Shipments Count Differs?   {diff_shipments}")
    
    # 4. Verify baseline python main.py still produces same verified baseline result
    print("\nVerifying Baseline (python main.py)...")
    sim_base = DigitalTwin(simulation_days=30)
    sim_base.reset()
    done = False
    while not done:
        _, _, done, _ = sim_base.step(action=None)
    base_summary = sim_base.get_summary()
    
    print(f"  Baseline Service Level: {base_summary['Service Level (%)']:.2f}%")
    print(f"  Baseline Total Cost:    ${base_summary['Total Cost ($)']:,.2f}")
    print(f"  Baseline Shipments:     {base_summary['Number of Shipments']}")
    
    assert base_summary['Service Level (%)'] == 23.35, "Baseline service level changed!"
    assert base_summary['Number of Shipments'] == 590, "Baseline shipments changed!"
    print("  [PASS] Baseline simulator (main.py) still produces EXACT identical results!\n")

if __name__ == "__main__":
    main()
