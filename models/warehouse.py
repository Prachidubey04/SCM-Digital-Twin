import pandas as pd
from typing import Dict, Tuple
import os


class WarehouseManager:
    """
    Manages warehouse inventory per (Plant_Code, Product_ID), tracks unit
    holding costs, enforces non-negative inventory balances, and calculates
    holding costs efficiently.
    """

    def __init__(
        self,
        data_dir: str = ".",
        initial_inventory_mode: str = "days_of_demand",
        inventory_days: int = 7
    ):
        self.data_dir = data_dir
        self.initial_inventory_mode = initial_inventory_mode
        self.inventory_days = inventory_days

        self.wh_costs: Dict[str, float] = {}
        self.wh_capacities: Dict[str, float] = {}

        self.inventory: Dict[Tuple[str, int], float] = {}
        self.initial_inventory_snapshot: Dict[Tuple[str, int], float] = {}

        # Cached aggregate inventory values.
        # These are updated whenever inventory changes.
        self.total_inventory: float = 0.0
        self.total_holding_cost: float = 0.0

        self.load_data()

    def _get_path(self, filename: str) -> str:
        search_paths = [
            os.path.join(self.data_dir, filename),
            os.path.join(self.data_dir, "data", filename),
            os.path.join(
                "c:/Users/Prachi Dubey/OneDrive/Desktop/data",
                filename
            ),
            filename
        ]

        for p in search_paths:
            if os.path.exists(p):
                return p

        return filename

    def load_data(self):
        # Load warehouse unit costs.
        wc_path = self._get_path("WhCosts.csv")

        if os.path.exists(wc_path):
            df_wc = pd.read_csv(wc_path)

            for _, row in df_wc.iterrows():
                plant = str(row['Plant_Code']).strip()
                cost = float(row['Cost_Per_Unit'])
                self.wh_costs[plant] = cost

        # Load warehouse capacities.
        cap_path = self._get_path("WhCapacities.csv")

        if os.path.exists(cap_path):
            df_cap = pd.read_csv(cap_path)

            for _, row in df_cap.iterrows():
                plant = str(row['Plant_Code']).strip()
                cap = float(row['Daily_Capacity'])
                self.wh_capacities[plant] = cap

    def initialize_inventory(
        self,
        order_df: pd.DataFrame,
        ppp_df: pd.DataFrame
    ):
        self.inventory.clear()
        self.initial_inventory_snapshot.clear()

        avg_demand_map: Dict[Tuple[str, int], float] = {}

        if order_df is not None and not order_df.empty:
            grouped = (
                order_df
                .groupby(['Plant_Code', 'Product_ID'])['Unit_Quant']
                .agg(['sum', 'count'])
                .reset_index()
            )

            for _, row in grouped.iterrows():
                plant = str(row['Plant_Code']).strip()
                prod = int(row['Product_ID'])

                total_qty = float(row['sum'])

                daily_avg = max(
                    10.0,
                    total_qty / 30.0
                )

                avg_demand_map[(plant, prod)] = daily_avg

        if ppp_df is not None and not ppp_df.empty:
            for _, row in ppp_df.iterrows():

                plant = str(row['Plant_Code']).strip()
                prod = int(row['Product_ID'])

                if self.initial_inventory_mode == "days_of_demand":
                    base_daily = avg_demand_map.get(
                        (plant, prod),
                        20.0
                    )

                    init_val = (
                        base_daily *
                        self.inventory_days
                    )

                elif self.initial_inventory_mode == "capacity":
                    plant_cap = self.wh_capacities.get(
                        plant,
                        100.0
                    )

                    init_val = (
                        plant_cap *
                        (self.inventory_days / 2.0)
                    )

                else:
                    # Scalar fallback.
                    init_val = 1000.0

                init_val = max(
                    100.0,
                    init_val
                )

                self.inventory[(plant, prod)] = init_val

                self.initial_inventory_snapshot[
                    (plant, prod)
                ] = init_val

        # Calculate cached totals once after initialization.
        self._recalculate_inventory_totals()

    def _recalculate_inventory_totals(self):
        """
        Calculates aggregate inventory values once.

        This is used during initialization/reset.
        During normal simulation, totals are maintained incrementally.
        """

        self.total_inventory = sum(
            self.inventory.values()
        )

        total_cost = 0.0

        for (plant, prod), qty in self.inventory.items():
            unit_cost = self.wh_costs.get(
                plant,
                0.5
            )

            total_cost += qty * unit_cost

        self.total_holding_cost = total_cost

    def add_inventory(
        self,
        plant_code: str,
        product_id: int,
        quantity: float
    ):
        """
        Adds incoming shipment inventory while updating
        cached aggregate values.
        """

        quantity = max(
            0.0,
            float(quantity)
        )

        if quantity == 0.0:
            return

        key = (
            plant_code,
            product_id
        )

        current = self.inventory.get(
            key,
            0.0
        )

        self.inventory[key] = (
            current +
            quantity
        )

        # Update aggregate inventory.
        self.total_inventory += quantity

        # Update aggregate holding cost.
        unit_cost = self.wh_costs.get(
            plant_code,
            0.5
        )

        self.total_holding_cost += (
            quantity *
            unit_cost
        )

    def fulfill_demand(
        self,
        plant_code: str,
        product_id: int,
        requested_qty: float
    ) -> Tuple[float, float]:

        key = (
            plant_code,
            product_id
        )

        available = self.inventory.get(
            key,
            0.0
        )

        fulfilled = min(
            available,
            requested_qty
        )

        unfulfilled = (
            requested_qty -
            fulfilled
        )

        new_balance = (
            available -
            fulfilled
        )

        assert new_balance >= 0.0, (
            f"Inventory balance for {key} "
            f"became negative ({new_balance})!"
        )

        self.inventory[key] = new_balance

        # Inventory decreased by the fulfilled quantity.
        self.total_inventory -= fulfilled

        # Holding cost decreases with the inventory removed.
        unit_cost = self.wh_costs.get(
            plant_code,
            0.5
        )

        self.total_holding_cost -= (
            fulfilled *
            unit_cost
        )

        # Protect against tiny floating-point errors.
        if abs(self.total_inventory) < 1e-9:
            self.total_inventory = 0.0

        if abs(self.total_holding_cost) < 1e-9:
            self.total_holding_cost = 0.0

        return (
            fulfilled,
            unfulfilled
        )

    def calculate_daily_holding_cost(self) -> float:
        """
        Returns the cached warehouse holding cost.

        Previously this method scanned every inventory item
        on every simulation step.
        """

        return self.total_holding_cost

    def get_total_inventory(self) -> float:
        """
        Returns cached total inventory instead of
        summing the entire inventory dictionary.
        """

        return self.total_inventory

    def reset(self):
        """
        Restores the original inventory state.
        """

        self.inventory = (
            self.initial_inventory_snapshot.copy()
        )

        # Rebuild aggregate values once.
        self._recalculate_inventory_totals()