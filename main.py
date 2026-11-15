import os
import pandas as pd
from models.digital_twin import DigitalTwin


def save_csv_safely(df, path):
    """Save a CSV, using a new filename if Windows has locked the original."""
    try:
        df.to_csv(path, index=False)
        saved_path = path
    except PermissionError:
        base, extension = os.path.splitext(path)
        saved_path = f"{base}_new{extension}"
        df.to_csv(saved_path, index=False)

    print(f"\n[OK] Saved CSV to:\n{os.path.abspath(saved_path)}")
    return saved_path


def main():
    print("=" * 60)
    print("SUPPLY CHAIN DIGITAL TWIN SIMULATOR")
    print("=" * 60)

    data_dir = "data"
    sim_days = 30

    print("\n[1] Creating Digital Twin...")
    env = DigitalTwin(
        data_dir=data_dir,
        simulation_days=sim_days,
        initial_inventory_mode="days_of_demand",
        inventory_days=10  # Experiment: increase coverage to reduce stockouts
    )
    print("[2] Digital Twin created successfully.")

    print("[3] Resetting simulation...")
    env.reset()
    print("[4] Reset successful.")

    done = False
    day = 0
    while not done:
        day += 1
        print(f"[5] Running simulation day {day}/{sim_days}...")
        _, _, done, _ = env.step(action=None)

    print("[6] Simulation finished.")

    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    # 1. Save all daily snapshots.
    df_results = pd.DataFrame(env.daily_history)
    save_csv_safely(
        df_results,
        os.path.join(results_dir, "simulation_results.csv")
    )

    # 2. Save a smaller daily shortage-analysis file.
    shortage_keywords = [
        "day", "demand", "fulfilled", "unfulfilled", "shortage",
        "inventory", "production", "shipment", "arrival", "service", "capacity"
    ]
    shortage_columns = [
        col for col in df_results.columns
        if any(keyword in col.lower() for keyword in shortage_keywords)
    ]
    if shortage_columns:
        df_shortage = df_results[shortage_columns].copy()
        save_csv_safely(
            df_shortage,
            os.path.join(results_dir, "daily_shortage_analysis.csv")
        )
        print("\nAvailable daily analysis columns:")
        for col in shortage_columns:
            print(f"  - {col}")

    # 3. Print and save the five days with the largest shortages.
    if "daily_unfulfilled" in df_results.columns:
        top_shortages = df_results.sort_values(
            by="daily_unfulfilled",
            ascending=False
        )
        display_columns = [
            "day", "daily_demand", "daily_fulfilled", "daily_unfulfilled",
            "daily_production", "total_inventory", "active_shipments", "shortage_ratio"
        ]
        available_columns = [
            col for col in display_columns if col in top_shortages.columns
        ]
        print("\n" + "=" * 60)
        print("TOP 5 SHORTAGE DAYS")
        print("=" * 60)
        print(top_shortages[available_columns].head(5).to_string(index=False))
        save_csv_safely(
            top_shortages,
            os.path.join(results_dir, "shortages_sorted.csv")
        )

    # 4. Save per-order demand diagnostics.
    demand_diagnostics = pd.DataFrame(env.demand_diagnostics)
    if not demand_diagnostics.empty:
        save_csv_safely(
            demand_diagnostics,
            os.path.join(results_dir, "demand_diagnostics.csv")
        )

        # Aggregate only actual shortage records by day, plant, and product.
        shortage_rows = demand_diagnostics[
            demand_diagnostics["unfulfilled_quantity"] > 0
        ]
        if not shortage_rows.empty:
            by_pair = (
                shortage_rows.groupby(["day", "plant_code", "product_id"], as_index=False)
                .agg(
                    orders_with_shortage=("order_id", "count"),
                    requested_quantity=("requested_quantity", "sum"),
                    fulfilled_quantity=("fulfilled_quantity", "sum"),
                    unfulfilled_quantity=("unfulfilled_quantity", "sum"),
                    inventory_before_orders=("inventory_before_order", "first"),
                    incoming_quantity=("incoming_quantity_after_today_arrivals", "first")
                )
                .sort_values("unfulfilled_quantity", ascending=False)
            )
            print("\n" + "=" * 60)
            print("TOP 10 PLANT-PRODUCT SHORTAGES")
            print("=" * 60)
            print(by_pair.head(10).to_string(index=False))
            save_csv_safely(
                by_pair,
                os.path.join(results_dir, "plant_product_shortages.csv")
            )

    # 5. Save replenishment decisions and skipped-reason diagnostics.
    replenishment_diagnostics = pd.DataFrame(env.replenishment_diagnostics)
    if not replenishment_diagnostics.empty:
        save_csv_safely(
            replenishment_diagnostics,
            os.path.join(results_dir, "replenishment_diagnostics.csv")
        )
        print("\nReplenishment diagnostic statuses:")
        print(replenishment_diagnostics["status"].value_counts().to_string())
    else:
        print("\n[INFO] No replenishment diagnostic rows were recorded.")

    # 6. Print final simulation summary.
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
