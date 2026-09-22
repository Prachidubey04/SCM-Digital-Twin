import os
import pandas as pd
from models.digital_twin import DigitalTwin

def main():
    print("=" * 60)
    print("SUPPLY CHAIN DIGITAL TWIN SIMULATOR")
    print("=" * 60)

    data_dir = "."
    sim_days = 30
    env = DigitalTwin(
        data_dir=data_dir,
        simulation_days=sim_days,
        initial_inventory_mode="days_of_demand",
        inventory_days=7
    )
    
    obs = env.reset()
    done = False
    
    while not done:
        obs, reward, done, info = env.step(action=None)
        
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "simulation_results.csv")
    
    df_results = pd.DataFrame(env.daily_history)
    df_results.to_csv(csv_path, index=False)
    print(f"\n[OK] Daily simulation snapshots exported to: {os.path.abspath(csv_path)}")
    
    summary = env.get_summary()
    print("\n" + "=" * 60)
    print("FINAL SIMULATION SUMMARY")
    print("=" * 60)
    for key, val in summary.items():
        if isinstance(val, float):
            print(f"  {key:<30}: {val:,.2f}")
        else:
            print(f"  {key:<30}: {val:,}")
    print("=" * 60)
    print("\nSimulation complete successfully!")

if __name__ == "__main__":
    main()