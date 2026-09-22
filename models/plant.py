import pandas as pd
from typing import Dict, Set, List, Optional
import os

class PlantManager:
    """
    Manages Plant capabilities, plant-product mappings, daily throughput capacities,
    VMI customer relationships, and plant-port links based on dataset CSVs.
    """
    def __init__(self, data_dir: str = "."):
        self.data_dir = data_dir
        self.plants: Dict[str, dict] = {}
        self.products_per_plant: Dict[str, Set[int]] = {}
        self.capacities: Dict[str, float] = {}
        self.vmi_customers: Dict[str, Set[str]] = {}
        self.plant_ports: Dict[str, List[str]] = {}
        
        self.load_data()
        
    def _get_path(self, filename: str) -> str:
        search_paths = [
            os.path.join(self.data_dir, filename),
            os.path.join(self.data_dir, "data", filename),
            os.path.join("c:/Users/Prachi Dubey/OneDrive/Desktop/data", filename),
            filename
        ]
        for p in search_paths:
            if os.path.exists(p):
                return p
        return filename

    def load_data(self):
        # 1. ProductsPerPlant.csv -> Plant_Code, Product_ID
        ppp_path = self._get_path("ProductsPerPlant.csv")
        if os.path.exists(ppp_path):
            df_ppp = pd.read_csv(ppp_path)
            for _, row in df_ppp.iterrows():
                plant = str(row['Plant_Code']).strip()
                prod = int(row['Product_ID'])
                if plant not in self.products_per_plant:
                    self.products_per_plant[plant] = set()
                self.products_per_plant[plant].add(prod)
        
        # 2. WhCapacities.csv -> Plant_Code, Daily_Capacity
        cap_path = self._get_path("WhCapacities.csv")
        if os.path.exists(cap_path):
            df_cap = pd.read_csv(cap_path)
            for _, row in df_cap.iterrows():
                plant = str(row['Plant_Code']).strip()
                cap = float(row['Daily_Capacity'])
                self.capacities[plant] = cap
                
        # 3. VmiCustomers.csv -> Plant_Code, Customer
        vmi_path = self._get_path("VmiCustomers.csv")
        if os.path.exists(vmi_path):
            df_vmi = pd.read_csv(vmi_path)
            for _, row in df_vmi.iterrows():
                plant = str(row['Plant_Code']).strip()
                cust = str(row['Customer']).strip()
                if plant not in self.vmi_customers:
                    self.vmi_customers[plant] = set()
                self.vmi_customers[plant].add(cust)
                
        # 4. PlantPorts.csv -> Plant_Code, Ports
        pp_path = self._get_path("PlantPorts.csv")
        if os.path.exists(pp_path):
            df_pp = pd.read_csv(pp_path)
            for _, row in df_pp.iterrows():
                plant = str(row['Plant_Code']).strip()
                port = str(row['Ports']).strip()
                if plant not in self.plant_ports:
                    self.plant_ports[plant] = []
                if port not in self.plant_ports[plant]:
                    self.plant_ports[plant].append(port)

        all_plants = set(self.products_per_plant.keys()) | set(self.capacities.keys()) | set(self.plant_ports.keys())
        for plant in all_plants:
            self.plants[plant] = {
                "plant_code": plant,
                "daily_capacity": self.capacities.get(plant, 1000.0),
                "products": self.products_per_plant.get(plant, set()),
                "vmi_customers": self.vmi_customers.get(plant, set()),
                "ports": self.plant_ports.get(plant, []),
                "used_capacity_today": 0.0
            }

    def reset_daily_capacity(self):
        for plant in self.plants.values():
            plant["used_capacity_today"] = 0.0

    def can_produce(self, plant_code: str, product_id: int) -> bool:
        if plant_code not in self.plants:
            return False
        return product_id in self.plants[plant_code]["products"]

    def allocate_capacity(self, plant_code: str, quantity: float) -> float:
        if plant_code not in self.plants:
            return quantity
        plant = self.plants[plant_code]
        max_cap = plant["daily_capacity"]
        rem_cap = max(0.0, max_cap - plant["used_capacity_today"])
        produced = min(quantity, rem_cap)
        plant["used_capacity_today"] += produced
        return produced
