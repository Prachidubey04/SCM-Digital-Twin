import os
from typing import Dict, List, Optional

import pandas as pd


class CustomerManager:
    """Replay the source orders across simulated days.

    The source OrderList has one unique historical Order_Date, so it does not
    provide a real day-by-day demand timeline. All multi-day schedules created
    here are synthetic simulation assumptions, not historical daily demand.

    Schedule modes:
      - randomized: shuffle the original orders reproducibly, then distribute
        nearly equal numbers of records across simulated days.
      - balanced_demand: assign each original order to the day with the lowest
        current total quantity, prioritizing larger orders first. This aims to
        balance total daily demand while preserving every original order and
        quantity. It is still synthetic, not a claim about real demand timing.

    Choose the mode with the SCM_DEMAND_SCHEDULE_MODE environment variable.
    The default is "randomized" to preserve the existing baseline behaviour.
    """

    def __init__(
        self,
        data_dir: str = ".",
        simulation_days: int = 30,
        random_seed: int = 42,
    ):
        self.data_dir = data_dir
        self.simulation_days = max(1, int(simulation_days))
        self.random_seed = int(random_seed)

        # Default to the existing schedule so the baseline does not change.
        self.schedule_mode = os.environ.get(
            "SCM_DEMAND_SCHEDULE_MODE", "randomized"
        ).strip().lower()

        allowed_modes = {"randomized", "balanced_demand"}
        if self.schedule_mode not in allowed_modes:
            raise ValueError(
                "Invalid SCM_DEMAND_SCHEDULE_MODE. Use 'randomized' "
                "or 'balanced_demand'."
            )

        self.order_df: Optional[pd.DataFrame] = None
        self.daily_demand_schedule: Dict[int, List[dict]] = {}
        self.schedule_summary: List[dict] = []
        self.load_data()

    def _get_path(self, filename: str) -> str:
        search_paths = [
            os.path.join(self.data_dir, filename),
            os.path.join(self.data_dir, "raw", filename),
            os.path.join(self.data_dir, "cleaned", filename),
            os.path.join(self.data_dir, "data", filename),
            os.path.join("data", filename),
            os.path.join("data", "raw", filename),
            os.path.join("data", "cleaned", filename),
            filename,
        ]

        for path in search_paths:
            if os.path.exists(path):
                return path

        return filename

    def load_data(self):
        order_path = self._get_path("OrderList.csv")

        if not os.path.exists(order_path):
            raise FileNotFoundError(
                f"Could not find OrderList.csv. Checked data_dir="
                f"{self.data_dir!r} and its raw/cleaned subfolders."
            )

        self.order_df = pd.read_csv(order_path)

        string_columns = [
            "Orig_Port",
            "Carrier",
            "Service_Level",
            "Customer",
            "Plant_Code",
            "Dest_Port",
        ]

        for column in string_columns:
            if column in self.order_df.columns:
                self.order_df[column] = (
                    self.order_df[column].astype(str).str.strip()
                )

        # Make a reproducible copy; never change the original loaded data.
        replay_df = self.order_df.sample(
            frac=1.0,
            random_state=self.random_seed,
        ).reset_index(drop=True)

        self.daily_demand_schedule = {}
        self.schedule_summary = []

        if self.schedule_mode == "randomized":
            self._build_randomized_schedule(replay_df)
        else:
            self._build_balanced_demand_schedule(replay_df)

    def _row_to_order(self, row) -> dict:
        """Convert one source CSV row into the simulator's order format."""
        quantity = float(row["Unit_Quant"])
        total_weight = float(row["Weight"])

        return {
            "order_id": row["Order_ID"],
            "order_date": row["Order_Date"],
            "customer": row["Customer"],
            "plant_code": str(row["Plant_Code"]).strip(),
            "product_id": int(row["Product_ID"]),
            "quantity": quantity,
            "weight_per_unit": total_weight / max(1.0, quantity),
            "orig_port": row["Orig_Port"],
            "dest_port": row["Dest_Port"],
            "carrier": row["Carrier"],
            "tpt_day_count": int(row["TPT_Day_Count"]),
        }

    def _save_day(self, day: int, day_orders: List[dict]):
        """Save one day's orders and its summary."""
        self.daily_demand_schedule[day] = day_orders
        self.schedule_summary.append(
            {
                "day": day,
                "order_count": len(day_orders),
                "demand_units": sum(
                    order["quantity"] for order in day_orders
                ),
            }
        )

    def _build_randomized_schedule(self, replay_df: pd.DataFrame):
        """Keep the original behaviour: similar order counts per day."""
        num_orders = len(replay_df)
        base_size = num_orders // self.simulation_days
        remainder = num_orders % self.simulation_days
        start_idx = 0

        for day in range(1, self.simulation_days + 1):
            batch_size = base_size + (1 if day <= remainder else 0)
            end_idx = start_idx + batch_size
            day_df = replay_df.iloc[start_idx:end_idx]

            day_orders = [
                self._row_to_order(row)
                for _, row in day_df.iterrows()
            ]

            self._save_day(day, day_orders)
            start_idx = end_idx

    def _build_balanced_demand_schedule(self, replay_df: pd.DataFrame):
        """Greedily balance total quantity while retaining every source order."""
        day_orders: Dict[int, List[dict]] = {
            day: [] for day in range(1, self.simulation_days + 1)
        }
        day_totals: Dict[int, float] = {
            day: 0.0 for day in range(1, self.simulation_days + 1)
        }

        # Largest-first greedy assignment usually balances totals better than
        # assigning consecutive CSV rows. This is a synthetic scenario only.
        sorted_df = replay_df.sort_values(
            by="Unit_Quant",
            ascending=False,
            kind="mergesort",
        )

        for _, row in sorted_df.iterrows():
            # Choose the day with the smallest current total demand.
            target_day = min(
                day_totals,
                key=lambda day: (day_totals[day], day),
            )
            order = self._row_to_order(row)
            day_orders[target_day].append(order)
            day_totals[target_day] += order["quantity"]

        for day in range(1, self.simulation_days + 1):
            self._save_day(day, day_orders[day])

    def get_orders_for_day(self, day: int) -> List[dict]:
        return self.daily_demand_schedule.get(day, [])

    def get_total_historical_demand(self) -> float:
        if self.order_df is not None:
            return float(self.order_df["Unit_Quant"].sum())
        return 0.0
