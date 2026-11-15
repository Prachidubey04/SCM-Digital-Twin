import os
from pathlib import Path

import pandas as pd

from models.digital_twin import DigitalTwin


def run_experiment(policy_name, action_value, data_dir, sim_days, inventory_days):
    """Run one policy in a fresh simulator and return its metrics."""
    env = DigitalTwin(
        data_dir=data_dir,
        simulation_days=sim_days,
        initial_inventory_mode="days_of_demand",
        inventory_days=inventory_days,
    )

    env.reset()
    done = False

    while not done:
        # None uses the existing heuristic. A numeric action sets the
        # maximum total replenishment quantity allowed for that simulated day.
        _, _, done, _ = env.step(action=action_value)

    summary = env.get_summary()
    row = {
        "policy": policy_name,
        "action_budget_per_day": (
            "unlimited_heuristic" if action_value is None else action_value
        ),
        "demand_schedule_mode": os.environ.get(
            "SCM_DEMAND_SCHEDULE_MODE", "randomized"
        ),
    }
    row.update(summary)
    return row, pd.DataFrame(env.daily_history)


def main():
    data_dir = "data"
    sim_days = 30
    inventory_days = 7
    results_dir = Path("results") / "experiments"
    results_dir.mkdir(parents=True, exist_ok=True)

    schedule_mode = os.environ.get(
        "SCM_DEMAND_SCHEDULE_MODE", "randomized"
    ).strip().lower()

    print("=" * 68)
    print("SCM DIGITAL TWIN - POLICY EXPERIMENT RUNNER")
    print("=" * 68)
    print(f"Demand schedule: {schedule_mode}")
    print(f"Simulation days: {sim_days}")
    print(f"Initial inventory assumption: {inventory_days} days of demand")
    print("\nAll policies use the same schedule mode and initial settings.")

    # Keep the existing heuristic as the reference. The budget experiments
    # change only the daily replenishment budget, not the simulator code.
    policies = [
        ("heuristic_baseline", None),
        ("budget_500k", 500_000.0),
        ("budget_1000k", 1_000_000.0),
        ("budget_1500k", 1_500_000.0),
    ]

    comparison_rows = []

    for policy_name, action_value in policies:
        print(f"\nRunning: {policy_name}")
        row, daily_df = run_experiment(
            policy_name=policy_name,
            action_value=action_value,
            data_dir=data_dir,
            sim_days=sim_days,
            inventory_days=inventory_days,
        )
        comparison_rows.append(row)

        daily_path = results_dir / f"{policy_name}_daily.csv"
        daily_df.to_csv(daily_path, index=False)
        print(
            f"  Service level: {row.get('Service Level (%)', 'N/A')}"
            f" | Unfulfilled: {row.get('Total Unfulfilled', 'N/A')}"
            f" | Total cost: {row.get('Total Cost ($)', 'N/A')}"
        )
        print(f"  Daily results: {daily_path}")

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_path = results_dir / "experiment_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    print("\n" + "=" * 68)
    print("EXPERIMENT COMPARISON")
    print("=" * 68)

    display_columns = [
        "policy",
        "action_budget_per_day",
        "Service Level (%)",
        "Total Unfulfilled",
        "Total Transportation Cost ($)",
        "Total Warehouse Cost ($)",
        "Total Cost ($)",
        "Average Inventory (Units)",
        "Number of Shipments",
    ]
    display_columns = [
        column for column in display_columns
        if column in comparison_df.columns
    ]
    print(comparison_df[display_columns].to_string(index=False))
    print(f"\nSaved comparison to: {comparison_path.resolve()}")
    print("\nNote: budget policies are experiments, not guaranteed improvements.")
    print("Compare results only within the same demand schedule mode.")


if __name__ == "__main__":
    main()
