import gymnasium as gym
from gymnasium import spaces
import numpy as np

from models.digital_twin import DigitalTwin


class SupplyChainEnv(gym.Env):
    """
    Gymnasium environment connecting PPO to the Supply Chain Digital Twin.

    PPO observes the current supply-chain state and chooses
    a replenishment intensity.

    The Digital Twin executes the decision and returns:
        next state
        reward
        simulation status
    """

    metadata = {"render_modes": []}

    # ---------------------------------------------------------
    # RL ACTIONS
    # ---------------------------------------------------------
    #
    # Each action represents a percentage of the CURRENT
    # replenishment requirement.
    #
    # This is deliberately NOT based on WhCapacities because
    # WhCapacities represents the number of orders a plant
    # can process per day, not physical product units.
    #
    REPLENISHMENT_RATIOS = np.array(
        [
            0.00,   # Action 0 -> 0%
            0.10,   # Action 1 -> 10%
            0.20,   # Action 2 -> 20%
            0.30,   # Action 3 -> 30%
            0.40,   # Action 4 -> 40%
            0.50,   # Action 5 -> 50%
            0.60,   # Action 6 -> 60%
            0.70,   # Action 7 -> 70%
            0.80,   # Action 8 -> 80%
            1.00,   # Action 9 -> 100%
        ],
        dtype=np.float32
    )

    def __init__(
        self,
        data_dir="data",
        simulation_days=30,
        initial_inventory_mode="days_of_demand",
        inventory_days=7,
        reorder_threshold=500.0,
        replenishment_batch_size=1000.0,
    ):

        super().__init__()

        self.data_dir = data_dir
        self.simulation_days = simulation_days
        self.initial_inventory_mode = initial_inventory_mode
        self.inventory_days = inventory_days
        self.reorder_threshold = reorder_threshold
        self.replenishment_batch_size = replenishment_batch_size

        # ---------------------------------------------------------
        # CREATE DIGITAL TWIN
        # ---------------------------------------------------------

        self.sim = DigitalTwin(
            data_dir=data_dir,
            simulation_days=simulation_days,
            initial_inventory_mode=initial_inventory_mode,
            inventory_days=inventory_days,
            reorder_threshold=reorder_threshold,
            replenishment_batch_size=replenishment_batch_size,
        )

        # ---------------------------------------------------------
        # ACTION SPACE
        # ---------------------------------------------------------

        # 10 possible replenishment decisions.
        self.action_space = spaces.Discrete(10)

        # ---------------------------------------------------------
        # OBSERVATION SPACE
        # ---------------------------------------------------------

        # 16 normalized state features.
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(16,),
            dtype=np.float32,
        )

        # ---------------------------------------------------------
        # REFERENCE VALUES
        # ---------------------------------------------------------

        # The actual CustomerManager stores the source data
        # in order_df.
        historical_demand = float(
            self.sim.cust_mgr.order_df["Unit_Quant"].sum()
        )

        self.reference_daily_demand = max(
            historical_demand / simulation_days,
            1.0
        )

        # Initial total inventory.
        self.reference_inventory = max(
            float(
                self.sim.wh_mgr.get_total_inventory()
            ),
            1.0
        )

        # ---------------------------------------------------------
        # DEMAND MAP
        # ---------------------------------------------------------
        #
        # DigitalTwin already calculates this correctly.
        #
        # Key:
        #     (Plant_Code, Product_ID)
        #
        # Value:
        #     average daily historical demand
        #

        self.demand_map = dict(
            self.sim.daily_demand_map
        )

    # =============================================================
    # RESET
    # =============================================================

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.sim.reset()

        return self._get_obs(), {}

    # =============================================================
    # ACTION → RATIO
    # =============================================================

    def _action_to_ratio(self, action):

        action = int(
            np.clip(action, 0, 9)
        )

        return float(
            self.REPLENISHMENT_RATIOS[action]
        )

    # =============================================================
    # INCOMING QUANTITY
    # =============================================================

    def _get_incoming_quantity(
        self,
        plant,
        product
    ):

        incoming_quantity = 0.0

        for shipment in self.sim.trans_mgr.active_shipments:

            if (
                shipment.plant_code == plant
                and shipment.product_id == product
            ):
                incoming_quantity += float(
                    shipment.quantity
                )

        return incoming_quantity

    # =============================================================
    # CURRENT REPLENISHMENT REQUIREMENT
    # =============================================================

    def _calculate_required_replenishment(self):

        """
        Calculate the current network replenishment requirement.

        Target inventory:
            average daily demand × inventory coverage days

        Required quantity:
            target inventory
            - current inventory
            - incoming inventory
        """

        target_coverage_days = float(
            self.inventory_days
        )

        total_required = 0.0

        inventory = self.sim.wh_mgr.inventory

        for key, current_inventory in inventory.items():

            # Only consider plant-product pairs
            # that have observed historical demand.
            daily_demand = self.demand_map.get(
                key,
                0.0
            )

            if daily_demand <= 0:
                continue

            # Target inventory is a simulation policy.
            target_inventory = (
                daily_demand
                * target_coverage_days
            )

            # Inventory already on the way.
            incoming_quantity = (
                self._get_incoming_quantity(
                    key[0],
                    key[1]
                )
            )

            inventory_position = (
                float(current_inventory)
                + incoming_quantity
            )

            required = (
                target_inventory
                - inventory_position
            )

            if required > 0:
                total_required += required

        return max(
            float(total_required),
            0.0
        )

    # =============================================================
    # ACTION → BUDGET
    # =============================================================

    def _action_to_budget(self, action):

        """
        Convert an RL action into a replenishment-unit budget.

        The action is a percentage of the current requirement.

        Example:

            Requirement = 100,000 units

            Action 0 = 0 units
            Action 5 = 50,000 units
            Action 9 = 100,000 units
        """

        ratio = self._action_to_ratio(action)

        required_replenishment = (
            self._calculate_required_replenishment()
        )

        budget = (
            required_replenishment
            * ratio
        )

        return max(
            float(budget),
            0.0
        )

    # =============================================================
    # BUILD 16-DIMENSION STATE
    # =============================================================

    def _get_obs(self):

        # ---------------------------------------------------------
        # TIME
        # ---------------------------------------------------------

        current_day = max(
            int(self.sim.current_day),
            0
        )

        days_remaining = max(
            self.simulation_days - current_day,
            0
        )

        # ---------------------------------------------------------
        # INVENTORY
        # ---------------------------------------------------------

        total_inventory = float(
            self.sim.wh_mgr.get_total_inventory()
        )

        inventory_signal = (
            total_inventory
            / max(
                self.reference_inventory * 2.0,
                1.0
            )
        )

        inventory_signal = np.clip(
            inventory_signal,
            0.0,
            1.0
        )

        # ---------------------------------------------------------
        # DEMAND
        # ---------------------------------------------------------
        #
        # Use the latest daily snapshot because DigitalTwin
        # stores daily_demand inside daily_history.
        #

        if self.sim.daily_history:

            current_daily_demand = float(
                self.sim.daily_history[-1].get(
                    "daily_demand",
                    self.reference_daily_demand
                )
            )

        else:

            current_daily_demand = (
                self.reference_daily_demand
            )

        demand_signal = (
            current_daily_demand
            / max(
                self.reference_daily_demand * 2.0,
                1.0
            )
        )

        demand_signal = np.clip(
            demand_signal,
            0.0,
            1.0
        )

        # ---------------------------------------------------------
        # RECENT DEMAND
        # ---------------------------------------------------------

        recent_demands = []

        for record in self.sim.daily_history[-3:]:

            recent_demands.append(
                float(
                    record.get(
                        "daily_demand",
                        0.0
                    )
                )
            )

        if recent_demands:

            recent_demand = float(
                np.mean(recent_demands)
            )

        else:

            recent_demand = (
                self.reference_daily_demand
            )

        recent_demand_signal = (
            recent_demand
            / max(
                self.reference_daily_demand * 2.0,
                1.0
            )
        )

        recent_demand_signal = np.clip(
            recent_demand_signal,
            0.0,
            1.0
        )

        # ---------------------------------------------------------
        # DEMAND PRESSURE
        # ---------------------------------------------------------

        demand_pressure = (
            current_daily_demand
            / max(
                recent_demand,
                1.0
            )
        )

        demand_pressure = np.clip(
            demand_pressure / 2.0,
            0.0,
            1.0
        )

        # ---------------------------------------------------------
        # SHORTAGE
        # ---------------------------------------------------------

        if self.sim.daily_history:

            daily_unfulfilled = float(
                self.sim.daily_history[-1].get(
                    "daily_unfulfilled",
                    0.0
                )
            )

        else:

            daily_unfulfilled = 0.0

        shortage_ratio = (
            daily_unfulfilled
            / max(
                current_daily_demand,
                1.0
            )
        )

        shortage_ratio = np.clip(
            shortage_ratio,
            0.0,
            1.0
        )

        # ---------------------------------------------------------
        # INVENTORY COVERAGE
        # ---------------------------------------------------------

        inventory_coverage = (
            total_inventory
            / max(
                current_daily_demand,
                1.0
            )
        )

        coverage_signal = np.clip(
            inventory_coverage / 10.0,
            0.0,
            1.0
        )

        # ---------------------------------------------------------
        # SHIPMENTS
        # ---------------------------------------------------------

        arriving_today = 0.0
        near_term_incoming = 0.0
        active_shipments = 0

        for shipment in self.sim.trans_mgr.active_shipments:

            active_shipments += 1

            if shipment.arrival_day == current_day:

                arriving_today += float(
                    shipment.quantity
                )

            if (
                shipment.arrival_day
                <= current_day + 3
            ):

                near_term_incoming += float(
                    shipment.quantity
                )

        incoming_signal = (
            arriving_today
            / max(
                self.reference_daily_demand * 2.0,
                1.0
            )
        )

        incoming_signal = np.clip(
            incoming_signal,
            0.0,
            1.0
        )

        shipment_signal = np.clip(
            active_shipments / 20.0,
            0.0,
            1.0
        )

        near_term_incoming_signal = (
            near_term_incoming
            / max(
                self.reference_daily_demand * 4.0,
                1.0
            )
        )

        near_term_incoming_signal = np.clip(
            near_term_incoming_signal,
            0.0,
            1.0
        )

        # ---------------------------------------------------------
        # PRODUCTION / REPLENISHMENT
        # ---------------------------------------------------------
        #
        # DigitalTwin stores this as "daily_production"
        # inside the latest snapshot.
        #

        if self.sim.daily_history:

            daily_production = float(
                self.sim.daily_history[-1].get(
                    "daily_production",
                    0.0
                )
            )

        else:

            daily_production = 0.0

        production_signal = (
            daily_production
            / max(
                self.reference_daily_demand,
                1.0
            )
        )

        production_signal = np.clip(
            production_signal,
            0.0,
            1.0
        )

        # ---------------------------------------------------------
        # PLANT ORDER-CAPACITY UTILIZATION
        # ---------------------------------------------------------
        #
        # WhCapacities = number of orders/day.
        # It is NOT treated as physical units/day.
        #

        total_capacity = 0.0
        used_capacity = 0.0

        for plant in self.sim.plant_mgr.plants.values():

            total_capacity += float(
                plant.get(
                    "daily_capacity",
                    0
                )
            )

            used_capacity += float(
                plant.get(
                    "used_capacity_today",
                    0
                )
            )

        if total_capacity > 0:

            capacity_utilization = (
                used_capacity
                / total_capacity
            )

        else:

            capacity_utilization = 0.0

        capacity_utilization = np.clip(
            capacity_utilization,
            0.0,
            1.0
        )

        # ---------------------------------------------------------
        # INVENTORY RISK
        # ---------------------------------------------------------

        low_inventory_count = 0
        critical_inventory_count = 0
        total_demand_positions = 0

        for key, current_inventory in (
            self.sim.wh_mgr.inventory.items()
        ):

            daily_demand = self.demand_map.get(
                key,
                0.0
            )

            if daily_demand <= 0:
                continue

            total_demand_positions += 1

            coverage_days = (
                float(current_inventory)
                / max(
                    daily_demand,
                    1.0
                )
            )

            if coverage_days < 3:
                low_inventory_count += 1

            if coverage_days < 1:
                critical_inventory_count += 1

        if total_demand_positions > 0:

            low_inventory_ratio = (
                low_inventory_count
                / total_demand_positions
            )

            critical_inventory_ratio = (
                critical_inventory_count
                / total_demand_positions
            )

        else:

            low_inventory_ratio = 0.0
            critical_inventory_ratio = 0.0

        # ---------------------------------------------------------
        # SERVICE LEVEL
        # ---------------------------------------------------------

        cumulative_service_level = (
            self.sim.calculate_service_level(
                self.sim.cum_fulfilled,
                self.sim.cum_demand
            )
        )

        service_level = np.clip(
            cumulative_service_level / 100.0,
            0.0,
            1.0
        )

        # ---------------------------------------------------------
        # FINAL 16 STATE FEATURES
        # ---------------------------------------------------------

        observation = np.array(
            [
                # 1. Current day
                current_day / max(
                    self.simulation_days,
                    1
                ),

                # 2. Days remaining
                days_remaining / max(
                    self.simulation_days,
                    1
                ),

                # 3. Inventory signal
                inventory_signal,

                # 4. Demand signal
                demand_signal,

                # 5. Recent demand signal
                recent_demand_signal,

                # 6. Demand pressure
                demand_pressure,

                # 7. Shortage ratio
                shortage_ratio,

                # 8. Inventory coverage
                coverage_signal,

                # 9. Incoming inventory
                incoming_signal,

                # 10. Active shipments
                shipment_signal,

                # 11. Near-term incoming
                near_term_incoming_signal,

                # 12. Daily replenishment/production
                production_signal,

                # 13. Plant order-capacity utilization
                capacity_utilization,

                # 14. Low inventory ratio
                np.clip(
                    low_inventory_ratio,
                    0.0,
                    1.0
                ),

                # 15. Critical inventory ratio
                np.clip(
                    critical_inventory_ratio,
                    0.0,
                    1.0
                ),

                # 16. Cumulative service level
                service_level,
            ],
            dtype=np.float32
        )

        return np.clip(
            observation,
            0.0,
            1.0
        )

    # =============================================================
    # STEP
    # =============================================================

    def step(self, action):

        action = int(
            np.clip(action, 0, 9)
        )

        # ---------------------------------------------------------
        # Convert RL action into actual replenishment budget.
        # ---------------------------------------------------------

        replenishment_budget = (
            self._action_to_budget(action)
        )

        # ---------------------------------------------------------
        # Let Digital Twin execute the decision.
        #
        # DigitalTwin itself handles:
        #   arrivals
        #   customer demand
        #   replenishment
        #   transportation
        #   inventory
        #   reward
        # ---------------------------------------------------------

        _, reward, terminated, info = (
            self.sim.step(
                action=replenishment_budget
            )
        )

        # ---------------------------------------------------------
        # Build next RL state.
        # ---------------------------------------------------------

        observation = self._get_obs()

        truncated = False

        # ---------------------------------------------------------
        # Add RL-specific debugging information.
        # ---------------------------------------------------------

        info = dict(info)

        info.update(
            {
                "rl_action": action,

                "replenishment_ratio":
                    self._action_to_ratio(action),

                "replenishment_budget":
                    replenishment_budget,

                "total_reward":
                    float(reward),

                "service_level":
                    self.sim.calculate_service_level(
                        self.sim.cum_fulfilled,
                        self.sim.cum_demand
                    ),

                "total_inventory":
                    self.sim.wh_mgr.get_total_inventory(),

                "total_demand":
                    self.sim.cum_demand,

                "total_fulfilled":
                    self.sim.cum_fulfilled,

                "total_unfulfilled":
                    self.sim.cum_unfulfilled,
            }
        )

        return (
            observation,
            float(reward),
            bool(terminated),
            truncated,
            info,
        )

    # =============================================================
    # RENDER
    # =============================================================

    def render(self):

        summary = self.sim.get_summary()

        print(
            f"Day {self.sim.current_day}/"
            f"{self.simulation_days} | "
            f"Service Level: "
            f"{summary.get('Service Level (%)', 0):.2f}%"
        )

    # =============================================================
    # CLOSE
    # =============================================================

    def close(self):

        pass
    