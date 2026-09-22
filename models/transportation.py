import pandas as pd
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import os

@dataclass
class Shipment:
    shipment_id: str
    plant_code: str
    product_id: int
    quantity: float
    weight: float
    orig_port: str
    dest_port: str
    carrier: str
    dispatch_day: int
    arrival_day: int
    transport_cost: float

class TransportationManager:
    """
    Handles freight rate calculation, transit lead times, plant-port mapping,
    and in-transit shipment tracking based on FreightRates.csv and PlantPorts.csv.
    """
    def __init__(self, data_dir: str = "."):
        self.data_dir = data_dir
        self.freight_rates_df: Optional[pd.DataFrame] = None
        self.plant_ports: Dict[str, List[str]] = {}
        self.active_shipments: List[Shipment] = []
        self.shipment_counter = 0
        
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
        # 1. FreightRates.csv
        fr_path = self._get_path("FreightRates.csv")
        if os.path.exists(fr_path):
            self.freight_rates_df = pd.read_csv(fr_path)
            str_cols = ['Carrier', 'Orig_Port', 'Dest_Port', 'Service_Level', 'Mode_DSC', 'Carrier_Type']
            for col in str_cols:
                if col in self.freight_rates_df.columns:
                    self.freight_rates_df[col] = self.freight_rates_df[col].astype(str).str.strip()

        # 2. PlantPorts.csv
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

    def calculate_freight(self, carrier: str, orig_port: str, dest_port: str, weight: float) -> Tuple[float, int]:
        default_lead_time = 2
        default_min_cost = 50.0
        default_rate = 0.5
        
        if self.freight_rates_df is None or self.freight_rates_df.empty:
            cost = max(default_min_cost, weight * default_rate)
            return cost, default_lead_time

        df = self.freight_rates_df
        
        matches = df[
            (df['Carrier'] == carrier) & 
            (df['Orig_Port'] == orig_port) & 
            (df['Dest_Port'] == dest_port)
        ]
        
        if matches.empty:
            matches = df[
                (df['Orig_Port'] == orig_port) & 
                (df['Dest_Port'] == dest_port)
            ]

        if matches.empty:
            matches = df[df['Orig_Port'] == orig_port]

        if matches.empty:
            matches = df

        weight_matches = matches[
            (matches['Min_Weight_Quant'] <= weight) & 
            (matches['Max_Weight_Quant'] >= weight)
        ]
        
        if not weight_matches.empty:
            row = weight_matches.iloc[0]
        else:
            row = matches.iloc[0]

        rate = float(row['Rate'])
        min_cost = float(row['Min_Cost'])
        lead_time = int(row['TPT_Day_Count']) if 'TPT_Day_Count' in row and not pd.isna(row['TPT_Day_Count']) else default_lead_time
        lead_time = max(1, lead_time)

        cost = max(min_cost, rate * weight)
        return cost, lead_time

    def create_shipment(
        self,
        plant_code: str,
        product_id: int,
        quantity: float,
        unit_weight: float,
        orig_port: str,
        dest_port: str,
        carrier: str,
        current_day: int
    ) -> Shipment:
        self.shipment_counter += 1
        shipment_id = f"SHIP_{self.shipment_counter:06d}"
        
        total_weight = quantity * max(0.01, unit_weight)
        cost, lead_time = self.calculate_freight(carrier, orig_port, dest_port, total_weight)
        
        arrival_day = current_day + lead_time
        assert arrival_day >= current_day, f"Arrival day {arrival_day} must be >= dispatch day {current_day}"

        shipment = Shipment(
            shipment_id=shipment_id,
            plant_code=plant_code,
            product_id=product_id,
            quantity=quantity,
            weight=total_weight,
            orig_port=orig_port,
            dest_port=dest_port,
            carrier=carrier,
            dispatch_day=current_day,
            arrival_day=arrival_day,
            transport_cost=cost
        )
        self.active_shipments.append(shipment)
        return shipment

    def get_arriving_shipments(self, current_day: int) -> List[Shipment]:
        arrived = [s for s in self.active_shipments if s.arrival_day == current_day]
        self.active_shipments = [s for s in self.active_shipments if s.arrival_day > current_day]
        return arrived

    def reset(self):
        self.active_shipments.clear()
        self.shipment_counter = 0