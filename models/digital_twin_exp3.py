import pandas as pd

import math

from typing import Dict, List, Tuple, Any, Optional

import os

import numpy as np



from models.plant import PlantManager

from models.transportation import TransportationManager

from models.warehouse import WarehouseManager

from models.customer import CustomerManager





class DigitalTwin:

    """

    Central Supply Chain Digital Twin simulation environment.



    The Digital Twin coordinates:

    - Plants

    - Warehouses / inventory

    - Transportation

    - Customer demand



    The simulation runs in discrete time steps.



    Important capacity interpretation:

    WhCapacities.Daily_Capacity represents the maximum

    NUMBER OF ORDERS a plant can process per day.



    It is NOT treated as physical unit-production capacity.

    """



    def __init__(

        self,

        data_dir: str = ".",

        simulation_days: int = 30,

        initial_inventory_mode: str = "days_of_demand",

        inventory_days: int = 7,

        reorder_threshold: float = 500.0,

        replenishment_batch_size: float = 1000.0

    ):



        self.data_dir = data_dir

        self.simulation_days = simulation_days



        # These are retained for compatibility with the

        # existing project configuration.

        self.reorder_threshold = reorder_threshold

        self.replenishment_batch_size = replenishment_batch_size



        # ---------------------------------------------------------

        # Initialize supply-chain managers

        # ---------------------------------------------------------



        self.plant_mgr = PlantManager(data_dir=data_dir)



        self.trans_mgr = TransportationManager(

            data_dir=data_dir

        )



        self.wh_mgr = WarehouseManager(

            data_dir=data_dir,

            initial_inventory_mode=initial_inventory_mode,

            inventory_days=inventory_days

        )



        self.cust_mgr = CustomerManager(

            data_dir=data_dir,

            simulation_days=simulation_days

        )



        # ---------------------------------------------------------

        # Load plant-product relationships

        # ---------------------------------------------------------



        ppp_path = self.plant_mgr._get_path(

            "ProductsPerPlant.csv"

        )



        ppp_df = (

            pd.read_csv(ppp_path)

            if os.path.exists(ppp_path)

            else None

        )



        # ---------------------------------------------------------

        # Initialize inventory

        # ---------------------------------------------------------



        self.wh_mgr.initialize_inventory(

            self.cust_mgr.order_df,

            ppp_df

        )



        # ---------------------------------------------------------

        # Simulation state

        # ---------------------------------------------------------



        self.current_day = 0



        self.cum_demand = 0.0

        self.cum_fulfilled = 0.0

        self.cum_unfulfilled = 0.0



        self.cum_transport_cost = 0.0

        self.cum_warehouse_cost = 0.0



        self.cum_shipments_count = 0



        # ---------------------------------------------------------

        # Cache observed demand plant-product pairs

        # ---------------------------------------------------------



        self.demand_pairs = set()



        if (

            self.cust_mgr.order_df is not None

            and not self.cust_mgr.order_df.empty

        ):



            demand_df = self.cust_mgr.order_df.copy()



            demand_df["Plant_Code"] = (

                demand_df["Plant_Code"]

                .astype(str)

                .str.strip()

            )



            demand_df["Product_ID"] = pd.to_numeric(

                demand_df["Product_ID"],

                errors="coerce"

            )



            demand_df = demand_df.dropna(

                subset=[

                    "Plant_Code",

                    "Product_ID"

                ]

            )



            self.demand_pairs = {

                (

                    str(row["Plant_Code"]),

                    int(row["Product_ID"])

                )

                for _, row in demand_df.iterrows()

            }



        # ---------------------------------------------------------

        # Pre-compute average daily demand

        # for every observed plant-product pair.

        # ---------------------------------------------------------



        self.daily_demand_map = {}



        if (

            self.cust_mgr.order_df is not None

            and not self.cust_mgr.order_df.empty

        ):



            demand_df = self.cust_mgr.order_df.copy()



            demand_df["Plant_Code"] = (

                demand_df["Plant_Code"]

                .astype(str)

                .str.strip()

            )



            demand_df["Product_ID"] = pd.to_numeric(

                demand_df["Product_ID"],

                errors="coerce"

            )



            demand_df["Unit_Quant"] = pd.to_numeric(

                demand_df["Unit_Quant"],

                errors="coerce"

            )



            demand_df = demand_df.dropna(

                subset=[

                    "Plant_Code",

                    "Product_ID",

                    "Unit_Quant"

                ]

            )



            grouped = (

                demand_df

                .groupby(

                    ["Plant_Code", "Product_ID"]

                )["Unit_Quant"]

                .sum()

            )



            for (plant, product), total_quantity in grouped.items():



                key = (

                    str(plant),

                    int(product)

                )



                self.daily_demand_map[key] = (

                    float(total_quantity)

                    / max(1, self.simulation_days)

                )



        # ---------------------------------------------------------

        # Simulation history

        # ---------------------------------------------------------



        self.daily_history: List[dict] = []
        self.events_log: List[dict] = []

        # Diagnostic records do not change simulation decisions.
        self.demand_diagnostics: List[dict] = []
        self.replenishment_diagnostics: List[dict] = []



    # =============================================================

    # RESET

    # =============================================================



    def reset(self) -> Dict[str, Any]:

        """

        Reset the Digital Twin to its initial state.

        """



        self.current_day = 0



        self.cum_demand = 0.0

        self.cum_fulfilled = 0.0

        self.cum_unfulfilled = 0.0



        self.cum_transport_cost = 0.0

        self.cum_warehouse_cost = 0.0



        self.cum_shipments_count = 0



        self.daily_history.clear()
        self.events_log.clear()
        self.demand_diagnostics.clear()
        self.replenishment_diagnostics.clear()



        # Reset all managers

        self.trans_mgr.reset()

        self.wh_mgr.reset()

        self.plant_mgr.reset_daily_capacity()



        return self._get_observation()



    # =============================================================

    # OBSERVATION

    # =============================================================



    def _get_observation(self) -> Dict[str, Any]:

        """

        Return the current high-level Digital Twin state.

        """



        service_level = self.calculate_service_level(

            self.cum_fulfilled,

            self.cum_demand

        )



        return {

            "current_day": self.current_day,



            "total_demand": self.cum_demand,



            "total_fulfilled": self.cum_fulfilled,



            "total_unfulfilled": self.cum_unfulfilled,



            "service_level": service_level,



            "transport_cost": self.cum_transport_cost,



            "warehouse_cost": self.cum_warehouse_cost,



            "total_cost": (

                self.cum_transport_cost

                + self.cum_warehouse_cost

            ),



            "total_inventory": (

                self.wh_mgr.get_total_inventory()

            ),



            "active_shipments_count": (

                len(self.trans_mgr.active_shipments)

            ),



            "total_shipments_count": (

                self.cum_shipments_count

            )

        }



    # =============================================================

    # SERVICE LEVEL

    # =============================================================



    @staticmethod

    def calculate_service_level(

        fulfilled: float,

        demand: float

    ) -> float:

        """

        Calculate service level as:



        fulfilled demand / total demand * 100

        """



        if demand <= 0.0:

            return 100.0



        service_level = (

            fulfilled / demand

        ) * 100.0



        return min(

            100.0,

            max(0.0, service_level)

        )



    # =============================================================

    # CREATE REPLENISHMENT SHIPMENT

    # =============================================================



    def _create_replenishment_shipment(

        self,

        plant: str,

        prod: int,

        quantity: float

    ):



        """

        Create a valid transportation shipment.



        Only routes supported by the dataset are used.

        """



        if plant not in self.plant_mgr.plants:

            raise ValueError(

                f"Unknown plant: {plant}"

            )



        ports = self.plant_mgr.plants[

            plant

        ]["ports"]



        if not ports:

            raise ValueError(

                f"Plant {plant} has no configured ports."

            )



        last_error = None



        # Try all ports connected to the plant.

        for port in ports:



            try:



                shipment = (

                    self.trans_mgr.create_shipment(

                        plant_code=plant,

                        product_id=prod,

                        quantity=quantity,

                        unit_weight=None,

                        orig_port=str(port),

                        dest_port=None,

                        carrier=None,

                        current_day=self.current_day

                    )

                )



                return shipment



            except ValueError as exc:



                last_error = exc



        raise ValueError(

            f"No valid transportation route found "

            f"for plant {plant}, product {prod}: "

            f"{last_error}"

        )



    # =============================================================

    # REPLENISHMENT HELPER

    # =============================================================



    def _get_incoming_quantity(

        self,

        plant: str,

        product: int

    ) -> float:



        """

        Calculate the quantity already in transit

        for a specific plant-product pair.

        """



        incoming_quantity = 0.0



        for shipment in self.trans_mgr.active_shipments:



            if (

                shipment.plant_code == plant

                and shipment.product_id == product

            ):



                incoming_quantity += (

                    shipment.quantity

                )



        return incoming_quantity



    # =============================================================

    def _get_remaining_order_capacity(self, plant: str) -> float:
        """Return remaining plant order slots across supported PlantManager versions."""
        if hasattr(self.plant_mgr, "get_remaining_capacity"):
            return float(self.plant_mgr.get_remaining_capacity(plant))

        plant_info = self.plant_mgr.plants.get(plant, {})
        daily_capacity = float(plant_info.get("daily_capacity", 0.0))
        used_capacity = float(plant_info.get("used_capacity_today", 0.0))
        return max(0.0, daily_capacity - used_capacity)

    def _reserve_one_order_slot(self, plant: str) -> bool:
        """Reserve one order-processing slot, not a quantity of physical units."""
        if hasattr(self.plant_mgr, "get_remaining_capacity"):
            return bool(self.plant_mgr.allocate_capacity(plant))

        # Older PlantManager versions accept a quantity. One successful unit
        # of allocation represents one order-processing slot in this simulator.
        allocated = float(self.plant_mgr.allocate_capacity(plant, 1.0))
        return allocated >= 1.0

    # REPLENISHMENT POLICY

    # =============================================================



    def _process_replenishment(

        self,

        action: Optional[Any]

    ) -> Tuple[float, int, float]:



        """

        Decide and create replenishment shipments.



        For the heuristic:

            replenish inventory toward a target coverage.



        For RL:

            the action represents the maximum number of

            replenishment units the agent is allowed to

            initiate during the current day.



        Plant capacity is enforced separately as

        NUMBER OF ORDERS per day.

        """



        daily_production = 0.0

        daily_shipments_created = 0

        daily_transport_cost = 0.0



        # ---------------------------------------------------------

        # RL budget

        # ---------------------------------------------------------



        if action is None:



            remaining_budget = float("inf")



        else:



            if isinstance(

                action,

                (np.ndarray, list, tuple)

            ):



                if len(action) == 0:

                    remaining_budget = 0.0

                else:

                    remaining_budget = float(

                        action[0]

                    )



            elif isinstance(

                action,

                (

                    int,

                    float,

                    np.integer,

                    np.floating

                )

            ):



                remaining_budget = float(

                    action

                )



            else:



                remaining_budget = 0.0



            remaining_budget = max(

                0.0,

                remaining_budget

            )



        # ---------------------------------------------------------

        # Build candidates

        #

        # We calculate shortage/risk first so that the simulator

        # prioritizes the most urgent plant-product pairs.

        # ---------------------------------------------------------



        candidates = []



        for key, current_inventory in (

            self.wh_mgr.inventory.items()

        ):



            plant, product = key



            # Only consider pairs for which we have

            # observed customer demand.

            if key not in self.demand_pairs:

                continue



            daily_demand = self.daily_demand_map.get(

                key,

                0.0

            )



            if daily_demand <= 0:

                continue



            # Incoming stock already on the way.

            incoming_quantity = (

                self._get_incoming_quantity(

                    plant,

                    product

                )

            )



            inventory_position = (

                float(current_inventory)

                + incoming_quantity

            )



            # -----------------------------------------------------

            # Target coverage

            #

            # Seven days is a simulation policy assumption.

            # It is NOT claimed to be historical inventory data.

            # -----------------------------------------------------



            target_coverage_days = 7.0



            target_inventory = (

                daily_demand

                * target_coverage_days

            )



            required_quantity = max(

                0.0,

                target_inventory

                - inventory_position

            )



            if required_quantity <= 0:

                continue



            # Inventory coverage in days.

            coverage_days = (

                inventory_position

                / daily_demand

            )



            # Lower coverage = higher priority.

            candidates.append(

                (

                    coverage_days,

                    plant,

                    product,

                    required_quantity

                )

            )



        # ---------------------------------------------------------

        # Highest-risk products first

        # ---------------------------------------------------------



        candidates.sort(

            key=lambda item: item[0]

        )



        # ---------------------------------------------------------

        # Process replenishment candidates

        # ---------------------------------------------------------



        for (

            coverage_days,

            plant,

            product,

            required_quantity

        ) in candidates:



            # RL budget exhausted

            if remaining_budget <= 0:

                break



            # Product must be supported by plant. Log blocked decisions.
            if not self.plant_mgr.can_produce(plant, product):
                self.replenishment_diagnostics.append({
                    "day": self.current_day,
                    "plant_code": plant,
                    "product_id": product,
                    "status": "skipped_unsupported_product",
                    "reason": "Plant is not configured to produce this product.",
                    "coverage_days": coverage_days,
                    "required_quantity": required_quantity,
                    "shipment_quantity": 0.0,
                    "remaining_order_capacity": self._get_remaining_order_capacity(plant),
                    "incoming_quantity": self._get_incoming_quantity(plant, product),
                })
                continue

            # Plant capacity is measured in NUMBER OF ORDERS per day.
            remaining_capacity = self._get_remaining_order_capacity(plant)
            if remaining_capacity <= 0:
                self.replenishment_diagnostics.append({
                    "day": self.current_day,
                    "plant_code": plant,
                    "product_id": product,
                    "status": "skipped_capacity_limit",
                    "reason": "Plant has no remaining order-processing slots today.",
                    "coverage_days": coverage_days,
                    "required_quantity": required_quantity,
                    "shipment_quantity": 0.0,
                    "remaining_order_capacity": remaining_capacity,
                    "incoming_quantity": self._get_incoming_quantity(plant, product),
                })
                continue



            # -----------------------------------------------------

            # Determine shipment quantity

            # -----------------------------------------------------



            if action is None:



                shipment_quantity = (

                    required_quantity

                )



            else:



                shipment_quantity = min(

                    required_quantity,

                    remaining_budget

                )



            if shipment_quantity <= 0:

                continue



            # -----------------------------------------------------

            # Reserve one plant order-processing slot

            # -----------------------------------------------------



            capacity_reserved = self._reserve_one_order_slot(plant)



            if not capacity_reserved:

                continue



            # -----------------------------------------------------

            # Create valid transportation route

            # -----------------------------------------------------



            try:



                shipment = (

                    self._create_replenishment_shipment(

                        plant,

                        product,

                        shipment_quantity

                    )

                )



            except ValueError as exc:
                # No valid route. Log the failure and return the reserved slot.
                self.replenishment_diagnostics.append({
                    "day": self.current_day,
                    "plant_code": plant,
                    "product_id": product,
                    "status": "skipped_no_route",
                    "reason": str(exc),
                    "coverage_days": coverage_days,
                    "required_quantity": required_quantity,
                    "shipment_quantity": shipment_quantity,
                    "remaining_order_capacity": self._get_remaining_order_capacity(plant),
                    "incoming_quantity": self._get_incoming_quantity(plant, product),
                })
                self.plant_mgr.plants[plant]["used_capacity_today"] -= 1
                continue



            # -----------------------------------------------------

            # Record shipment

            # -----------------------------------------------------



            daily_production += (

                shipment_quantity

            )



            daily_shipments_created += 1



            daily_transport_cost += (

                shipment.transport_cost

            )



            # RL budget decreases only for actual

            # successfully created shipment.

            if action is not None:



                remaining_budget -= (

                    shipment_quantity

                )



            # Record successful replenishment for later analysis.
            self.replenishment_diagnostics.append({
                "day": self.current_day,
                "plant_code": plant,
                "product_id": product,
                "status": "shipment_created",
                "reason": "Shipment successfully created.",
                "coverage_days": coverage_days,
                "required_quantity": required_quantity,
                "shipment_quantity": shipment_quantity,
                "remaining_order_capacity": self._get_remaining_order_capacity(plant),
                "incoming_quantity": self._get_incoming_quantity(plant, product),
                "shipment_id": shipment.shipment_id,
                "arrival_day": shipment.arrival_day,
                "transport_cost": shipment.transport_cost,
            })

            # Log event
            if action is None:



                event_text = (

                    f"Heuristic: Plant {plant} "

                    f"replenished {shipment_quantity:.0f} "

                    f"units of Product {product} "

                    f"-> Shipment "

                    f"{shipment.shipment_id}"

                )



            else:



                event_text = (

                    f"RL Action: Plant {plant} "

                    f"replenished {shipment_quantity:.0f} "

                    f"units of Product {product} "

                    f"-> Shipment "

                    f"{shipment.shipment_id}"

                )



            self.events_log.append({

                "day": self.current_day,

                "event": event_text

            })



        return (

            daily_production,

            daily_shipments_created,

            daily_transport_cost

        )



    # =============================================================

    # MAIN SIMULATION STEP

    # =============================================================



    def step(

        self,

        action: Optional[Any] = None

    ) -> Tuple[

        Dict[str, Any],

        float,

        bool,

        Dict[str, Any]

    ]:



        """

        Execute one simulation day.



        Sequence:



        1. Advance simulation day

        2. Process arriving shipments

        3. Process customer demand

        4. Apply replenishment decision

        5. Calculate transportation cost

        6. Calculate warehouse cost

        7. Calculate service level

        8. Save daily state

        9. Calculate reward

        10. Return next state

        """



        # ---------------------------------------------------------

        # Advance clock

        # ---------------------------------------------------------



        self.current_day += 1



        # Reset daily plant order capacity.

        self.plant_mgr.reset_daily_capacity()



        # =========================================================

        # 1. ARRIVING SHIPMENTS

        # =========================================================



        arriving_shipments = (

            self.trans_mgr.get_arriving_shipments(

                self.current_day

            )

        )



        daily_arriving_qty = 0.0



        for shipment in arriving_shipments:



            self.wh_mgr.add_inventory(

                shipment.plant_code,

                shipment.product_id,

                shipment.quantity

            )



            daily_arriving_qty += (

                shipment.quantity

            )



            self.events_log.append({

                "day": self.current_day,

                "event": (

                    f"Shipment "

                    f"{shipment.shipment_id} "

                    f"arrived at Warehouse "

                    f"({shipment.quantity:.0f} "

                    f"units of Product "

                    f"{shipment.product_id})"

                )

            })



        # =========================================================

        # 2. CUSTOMER ORDERS

        # =========================================================



        daily_orders = (

            self.cust_mgr.get_orders_for_day(

                self.current_day

            )

        )



        daily_demand = 0.0

        daily_fulfilled = 0.0

        daily_unfulfilled = 0.0



        if daily_orders:



            self.events_log.append({

                "day": self.current_day,

                "event": (

                    f"Received "

                    f"{len(daily_orders)} "

                    f"customer orders"

                )

            })



        for order in daily_orders:
            plant = str(order["plant_code"]).strip()
            product = int(order["product_id"])
            quantity = float(order["quantity"])
            inventory_key = (plant, product)

            # Capture stock at the moment this order is processed.
            inventory_before = float(
                self.wh_mgr.inventory.get(inventory_key, 0.0)
            )
            incoming_quantity = float(
                self._get_incoming_quantity(plant, product)
            )

            daily_demand += quantity
            fulfilled, unfulfilled = self.wh_mgr.fulfill_demand(
                plant, product, quantity
            )

            inventory_after = float(
                self.wh_mgr.inventory.get(inventory_key, 0.0)
            )

            if unfulfilled > 0:
                shortage_reason = (
                    "no_inventory_available"
                    if inventory_before <= 0
                    else "insufficient_inventory_for_order"
                )
            else:
                shortage_reason = "fully_fulfilled"

            # One diagnostic row per original customer order.
            self.demand_diagnostics.append({
                "day": self.current_day,
                "order_id": order.get("order_id"),
                "customer": order.get("customer"),
                "plant_code": plant,
                "product_id": product,
                "requested_quantity": quantity,
                "inventory_before_order": inventory_before,
                "incoming_quantity_after_today_arrivals": incoming_quantity,
                "fulfilled_quantity": float(fulfilled),
                "unfulfilled_quantity": float(unfulfilled),
                "inventory_after_order": inventory_after,
                "shortage_reason": shortage_reason,
            })

            daily_fulfilled += fulfilled
            daily_unfulfilled += unfulfilled



        if daily_fulfilled > 0:



            self.events_log.append({

                "day": self.current_day,

                "event": (

                    f"Fulfilled "

                    f"{daily_fulfilled:,.0f} "

                    f"units of customer demand"

                )

            })



        if daily_unfulfilled > 0:



            self.events_log.append({

                "day": self.current_day,

                "event": (

                    f"Shortage recorded: "

                    f"{daily_unfulfilled:,.0f} "

                    f"unfulfilled units"

                )

            })



        # Update cumulative demand metrics.

        self.cum_demand += daily_demand

        self.cum_fulfilled += daily_fulfilled

        self.cum_unfulfilled += daily_unfulfilled



        # =========================================================

        # 3. REPLENISHMENT

        # =========================================================



        (

            daily_production,

            daily_shipments_created,

            daily_transport_cost

        ) = self._process_replenishment(

            action

        )



        # =========================================================

        # 4. UPDATE TRANSPORTATION METRICS

        # =========================================================



        self.cum_transport_cost += (

            daily_transport_cost

        )



        self.cum_shipments_count += (

            daily_shipments_created

        )



        # =========================================================

        # 5. WAREHOUSE HOLDING COST

        # =========================================================



        daily_wh_cost = (

            self.wh_mgr.calculate_daily_holding_cost()

        )



        self.cum_warehouse_cost += (

            daily_wh_cost

        )



        # =========================================================

        # 6. SERVICE LEVEL

        # =========================================================



        service_level = (

            self.calculate_service_level(

                self.cum_fulfilled,

                self.cum_demand

            )

        )



        total_cost = (

            self.cum_transport_cost

            + self.cum_warehouse_cost

        )



        # =========================================================

        # 7. DAILY SNAPSHOT

        # =========================================================



        daily_fulfillment_ratio = (

            daily_fulfilled / daily_demand

            if daily_demand > 0

            else 1.0

        )



        daily_shortage_ratio = (

            daily_unfulfilled / daily_demand

            if daily_demand > 0

            else 0.0

        )



        current_inventory = (

            self.wh_mgr.get_total_inventory()

        )



        snapshot = {



            "day": self.current_day,



            "daily_demand": daily_demand,



            "daily_fulfilled": daily_fulfilled,



            "daily_unfulfilled": daily_unfulfilled,



            "daily_production": daily_production,



            "cum_demand": self.cum_demand,



            "cum_fulfilled": self.cum_fulfilled,



            "cum_unfulfilled": self.cum_unfulfilled,



            "service_level": service_level,



            "daily_transport_cost": (

                daily_transport_cost

            ),



            "daily_warehouse_cost": (

                daily_wh_cost

            ),



            "cum_transport_cost": (

                self.cum_transport_cost

            ),



            "cum_warehouse_cost": (

                self.cum_warehouse_cost

            ),



            "cum_total_cost": total_cost,



            "total_inventory": current_inventory,



            "active_shipments": (

                len(self.trans_mgr.active_shipments)

            ),



            "shipments_created": (

                daily_shipments_created

            ),



            "fulfillment_ratio": (

                daily_fulfillment_ratio

            ),



            "shortage_ratio": (

                daily_shortage_ratio

            ),



            "arriving_quantity": (

                daily_arriving_qty

            ),



            "production_quantity": (

                daily_production

            )

        }



        self.daily_history.append(

            snapshot

        )



        # =========================================================

        # 8. SIMULATION END

        # =========================================================



        done = (

            self.current_day

            >= self.simulation_days

        )



        # =========================================================

        # 9. RL REWARD

        # =========================================================



        # Reward fulfillment.

        fulfillment_reward = (

            14.0

            * daily_fulfillment_ratio

        )



        # Penalize shortages.

        shortage_penalty = (

            -18.0

            * daily_shortage_ratio

        )



        # Penalize excessive inventory.

        inventory_ratio = (

            current_inventory / daily_demand

            if daily_demand > 0

            else 0.0

        )



        inventory_penalty = (

            -1.5

            * min(inventory_ratio, 5.0)

        )



        # Penalize operating cost.

        operating_cost = (

            daily_transport_cost

            + daily_wh_cost

        )



        cost_penalty = (

            -0.5

            * math.log1p(

                max(0.0, operating_cost)

            )

            / 10.0

        )



        # Penalize excessive replenishment relative

        # to current demand.

        production_ratio = (

            daily_production / daily_demand

            if daily_demand > 0

            else 0.0

        )



        production_penalty = (

            -1.0

            * min(production_ratio, 5.0)

        )



        reward = (

            fulfillment_reward

            + shortage_penalty

            + inventory_penalty

            + cost_penalty

            + production_penalty

        )



        # =========================================================

        # 10. RETURN NEXT STATE

        # =========================================================



        obs = self._get_observation()



        info = {



            "snapshot": snapshot,



            "fulfillment_reward": (

                fulfillment_reward

            ),



            "shortage_penalty": (

                shortage_penalty

            ),



            "inventory_penalty": (

                inventory_penalty

            ),



            "cost_penalty": (

                cost_penalty

            ),



            "production_penalty": (

                production_penalty

            ),



            "daily_fulfillment_ratio": (

                daily_fulfillment_ratio

            ),



            "daily_shortage_ratio": (

                daily_shortage_ratio

            ),



            "daily_arriving_qty": (

                daily_arriving_qty

            ),



            "daily_production": (

                daily_production

            ),



            "current_inventory": (

                current_inventory

            ),



            "daily_shipments_created": (

                daily_shipments_created

            )

        }



        return (

            obs,

            reward,

            done,

            info

        )



    # =============================================================

    # FINAL SUMMARY

    # =============================================================



    def get_summary(self) -> Dict[str, Any]:

        """

        Return final simulation performance metrics.

        """



        service_level = (

            self.calculate_service_level(

                self.cum_fulfilled,

                self.cum_demand

            )

        )



        average_inventory = (

            sum(

                day["total_inventory"]

                for day in self.daily_history

            )

            / max(

                1,

                len(self.daily_history)

            )

        )



        return {



            "Simulation Days": (

                self.simulation_days

            ),



            "Total Demand": (

                self.cum_demand

            ),



            "Total Fulfilled": (

                self.cum_fulfilled

            ),



            "Total Unfulfilled": (

                self.cum_unfulfilled

            ),



            "Service Level (%)": round(

                service_level,

                2

            ),



            "Total Transportation Cost ($)": round(

                self.cum_transport_cost,

                2

            ),



            "Total Warehouse Cost ($)": round(

                self.cum_warehouse_cost,

                2

            ),



            "Total Cost ($)": round(

                self.cum_transport_cost

                + self.cum_warehouse_cost,

                2

            ),



            "Average Inventory (Units)": round(

                average_inventory,

                2

            ),



            "Number of Shipments": (

                self.cum_shipments_count

            )

        }