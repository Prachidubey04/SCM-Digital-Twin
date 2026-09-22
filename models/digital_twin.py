import pandas as pd
import math
from typing import Dict, List, Tuple, Any, Optional
import os

from models.plant import PlantManager
from models.transportation import TransportationManager
from models.warehouse import WarehouseManager
from models.customer import CustomerManager

class DigitalTwin:
    """
    Central Supply Chain Digital Twin simulation environment.
    Coordinates Plants, Warehouses, Transportation, and Customers in discrete time steps.
    Provides standard Gymnasium-like reset() and step(action) methods.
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
        self.reorder_threshold = reorder_threshold
        self.replenishment_batch_size = replenishment_batch_size
        
        # Initialize sub-managers
        self.plant_mgr = PlantManager(data_dir=data_dir)
        self.trans_mgr = TransportationManager(data_dir=data_dir)
        self.wh_mgr = WarehouseManager(
            data_dir=data_dir,
            initial_inventory_mode=initial_inventory_mode,
            inventory_days=inventory_days
        )
        self.cust_mgr = CustomerManager(data_dir=data_dir, simulation_days=simulation_days)
        
        # Initialize warehouse stock based on historical demand & plant products
        ppp_path = self.plant_mgr._get_path("ProductsPerPlant.csv")
        ppp_df = pd.read_csv(ppp_path) if os.path.exists(ppp_path) else None
        self.wh_mgr.initialize_inventory(self.cust_mgr.order_df, ppp_df)
        
        # Simulation clock and state metrics
        self.current_day = 0
        self.cum_demand = 0.0
        self.cum_fulfilled = 0.0
        self.cum_unfulfilled = 0.0
        self.cum_transport_cost = 0.0
        self.cum_warehouse_cost = 0.0
        self.cum_shipments_count = 0
        
        self.daily_history: List[dict] = []
        self.events_log: List[dict] = []

    def reset(self) -> Dict[str, Any]:
        self.current_day = 0
        self.cum_demand = 0.0
        self.cum_fulfilled = 0.0
        self.cum_unfulfilled = 0.0
        self.cum_transport_cost = 0.0
        self.cum_warehouse_cost = 0.0
        self.cum_shipments_count = 0
        self.daily_history.clear()
        self.events_log.clear()
        
        self.trans_mgr.reset()
        self.wh_mgr.reset()
        self.plant_mgr.reset_daily_capacity()
        
        return self._get_observation()

    def _get_observation(self) -> Dict[str, Any]:
        service_level = self.calculate_service_level(self.cum_fulfilled, self.cum_demand)
        return {
            "current_day": self.current_day,
            "total_demand": self.cum_demand,
            "total_fulfilled": self.cum_fulfilled,
            "total_unfulfilled": self.cum_unfulfilled,
            "service_level": service_level,
            "transport_cost": self.cum_transport_cost,
            "warehouse_cost": self.cum_warehouse_cost,
            "total_cost": self.cum_transport_cost + self.cum_warehouse_cost,
            "total_inventory": self.wh_mgr.get_total_inventory(),
            "active_shipments_count": len(self.trans_mgr.active_shipments),
            "total_shipments_count": self.cum_shipments_count
        }

    @staticmethod
    def calculate_service_level(fulfilled: float, demand: float) -> float:
        if demand <= 0.0:
            return 100.0
        sl = (fulfilled / demand) * 100.0
        return min(100.0, max(0.0, sl))

    def step(self, action: Optional[Any] = None) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        self.current_day += 1
        self.plant_mgr.reset_daily_capacity()
        
        # 1. Process arriving shipments
        arriving_shipments = self.trans_mgr.get_arriving_shipments(self.current_day)
        daily_arriving_qty = 0.0
        for s in arriving_shipments:
            self.wh_mgr.add_inventory(s.plant_code, s.product_id, s.quantity)
            daily_arriving_qty += s.quantity
            self.events_log.append({
                "day": self.current_day,
                "event": f"Shipment {s.shipment_id} arrived at Warehouse ({s.quantity:.0f} units of Prod {s.product_id})"
            })
            
        # 2. Process customer orders for today
        daily_orders = self.cust_mgr.get_orders_for_day(self.current_day)
        daily_demand = 0.0
        daily_fulfilled = 0.0
        daily_unfulfilled = 0.0
        
        if daily_orders:
            self.events_log.append({
                "day": self.current_day,
                "event": f"Received {len(daily_orders)} customer orders"
            })

        for order in daily_orders:
            plant = order['plant_code']
            prod = order['product_id']
            qty = order['quantity']
            
            daily_demand += qty
            fulfilled, unfulfilled = self.wh_mgr.fulfill_demand(plant, prod, qty)
            daily_fulfilled += fulfilled
            daily_unfulfilled += unfulfilled

        if daily_fulfilled > 0:
            self.events_log.append({
                "day": self.current_day,
                "event": f"Fulfilled {daily_fulfilled:,.0f} units of customer demand"
            })
        if daily_unfulfilled > 0:
            self.events_log.append({
                "day": self.current_day,
                "event": f"Shortage recorded: {daily_unfulfilled:,.0f} unfulfilled units"
            })

        self.cum_demand += daily_demand
        self.cum_fulfilled += daily_fulfilled
        self.cum_unfulfilled += daily_unfulfilled
        
        # 3. Replenishment Policy (Baseline or Action)
        daily_transport_cost = 0.0
        daily_shipments_created = 0
        daily_production = 0.0
        
        if action is None:
            for (plant, prod), qty in list(self.wh_mgr.inventory.items()):
                if qty < self.reorder_threshold:
                    req_qty = self.replenishment_batch_size
                    if self.plant_mgr.can_produce(plant, prod):
                        produced = self.plant_mgr.allocate_capacity(plant, req_qty)
                        if produced > 0:
                            daily_production += produced
                            ports = self.plant_mgr.plants[plant]["ports"]
                            orig_port = ports[0] if ports else "PORT01"
                            dest_port = orig_port
                            carrier = "V44_3"
                            
                            shipment = self.trans_mgr.create_shipment(
                                plant_code=plant,
                                product_id=prod,
                                quantity=produced,
                                unit_weight=0.05,
                                orig_port=orig_port,
                                dest_port=dest_port,
                                carrier=carrier,
                                current_day=self.current_day
                            )
                            daily_transport_cost += shipment.transport_cost
                            daily_shipments_created += 1
                            self.events_log.append({
                                "day": self.current_day,
                                "event": f"Plant {plant} produced {produced:.0f} units of Prod {prod} -> Dispatched Shipment {shipment.shipment_id}"
                            })

        self.cum_transport_cost += daily_transport_cost
        self.cum_shipments_count += daily_shipments_created
        
        # 4. Calculate daily warehouse holding cost
        daily_wh_cost = self.wh_mgr.calculate_daily_holding_cost()
        self.cum_warehouse_cost += daily_wh_cost
        
        # 5. Calculate Service Level and verify invariants
        service_level = self.calculate_service_level(self.cum_fulfilled, self.cum_demand)
        
        total_cost = self.cum_transport_cost + self.cum_warehouse_cost
        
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
            "daily_transport_cost": daily_transport_cost,
            "daily_warehouse_cost": daily_wh_cost,
            "cum_transport_cost": self.cum_transport_cost,
            "cum_warehouse_cost": self.cum_warehouse_cost,
            "cum_total_cost": total_cost,
            "total_inventory": self.wh_mgr.get_total_inventory(),
            "active_shipments": len(self.trans_mgr.active_shipments),
            "shipments_created": daily_shipments_created
        }
        self.daily_history.append(snapshot)
        
        done = (self.current_day >= self.simulation_days)
        reward = daily_fulfilled - (daily_transport_cost + daily_wh_cost) * 0.01
        obs = self._get_observation()
        info = {"snapshot": snapshot}
        
        return obs, reward, done, info

    def get_summary(self) -> Dict[str, Any]:
        service_level = self.calculate_service_level(self.cum_fulfilled, self.cum_demand)
        avg_inv = sum(d["total_inventory"] for d in self.daily_history) / max(1, len(self.daily_history))
        
        return {
            "Simulation Days": self.simulation_days,
            "Total Demand": self.cum_demand,
            "Total Fulfilled": self.cum_fulfilled,
            "Total Unfulfilled": self.cum_unfulfilled,
            "Service Level (%)": round(service_level, 2),
            "Total Transportation Cost ($)": round(self.cum_transport_cost, 2),
            "Total Warehouse Cost ($)": round(self.cum_warehouse_cost, 2),
            "Total Cost ($)": round(self.cum_transport_cost + self.cum_warehouse_cost, 2),
            "Average Inventory (Units)": round(avg_inv, 2),
            "Number of Shipments": self.cum_shipments_count
        }