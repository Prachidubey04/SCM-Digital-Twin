import pandas as pd
from typing import List, Dict, Optional
import os

class CustomerManager:
    """
    Ingests historical OrderList.csv and partitions historical orders into daily demand batches
    for discrete simulation clock steps t = 1 ... N.
    """
    def __init__(self, data_dir: str = ".", simulation_days: int = 30):
        self.data_dir = data_dir
        self.simulation_days = simulation_days
        self.order_df: Optional[pd.DataFrame] = None
        self.daily_demand_schedule: Dict[int, List[dict]] = {}
        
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
        ol_path = self._get_path("OrderList.csv")
        if os.path.exists(ol_path):
            self.order_df = pd.read_csv(ol_path)
            str_cols = ['Orig_Port', 'Carrier', 'Service_Level', 'Customer', 'Plant_Code', 'Dest_Port']
            for col in str_cols:
                if col in self.order_df.columns:
                    self.order_df[col] = self.order_df[col].astype(str).str.strip()
            
            num_orders = len(self.order_df)
            orders_per_day = max(1, num_orders // self.simulation_days)
            
            for day in range(1, self.simulation_days + 1):
                start_idx = (day - 1) * orders_per_day
                if day == self.simulation_days:
                    end_idx = num_orders
                else:
                    end_idx = day * orders_per_day
                
                day_orders = []
                if start_idx < num_orders:
                    sub_df = self.order_df.iloc[start_idx:end_idx]
                    for _, row in sub_df.iterrows():
                        day_orders.append({
                            "order_id": row['Order_ID'],
                            "order_date": row['Order_Date'],
                            "customer": row['Customer'],
                            "plant_code": row['Plant_Code'],
                            "product_id": int(row['Product_ID']),
                            "quantity": float(row['Unit_Quant']),
                            "weight_per_unit": float(row['Weight']) / max(1.0, float(row['Unit_Quant'])),
                            "orig_port": row['Orig_Port'],
                            "dest_port": row['Dest_Port'],
                            "carrier": row['Carrier'],
                            "tpt_day_count": int(row['TPT_Day_Count'])
                        })
                self.daily_demand_schedule[day] = day_orders

    def get_orders_for_day(self, day: int) -> List[dict]:
        return self.daily_demand_schedule.get(day, [])

    def get_total_historical_demand() -> float:
        if self.order_df is not None:
            return float(self.order_df['Unit_Quant'].sum())
        return 0.0