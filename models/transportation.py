from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import os
import pandas as pd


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
    Handles only transportation logic for the Digital Twin.

    Important design rule:
    We never invent a carrier, route, lead time, or freight rate when
    the cleaned dataset does not contain one.
    """

    def __init__(self, data_dir: str = "."):
        self.data_dir = data_dir
        self.freight_df = self._load_csv("FreightRates.csv")
        self.order_df = self._load_csv("OrderList.csv")

        self.active_shipments: List[Shipment] = []
        self.completed_shipments: List[Shipment] = []
        self.shipment_counter = 0

        # The source dataset has one destination port (PORT09).
        # We derive it from the data instead of hard-coding it.
        destinations = (
            self.order_df["Dest_Port"]
            .dropna()
            .astype(str)
            .str.strip()
            .unique()
        )
        self.default_dest_port = destinations[0] if len(destinations) else None

        # Data-derived average unit weight for each product.
        # Weight/Unit_Quant is used because OrderList contains both fields.
        orders = self.order_df.copy()
        orders["Unit_Quant"] = pd.to_numeric(
            orders["Unit_Quant"], errors="coerce"
        )
        orders["Weight"] = pd.to_numeric(
            orders["Weight"], errors="coerce"
        )
        orders = orders[
            (orders["Unit_Quant"] > 0) &
            (orders["Weight"] > 0)
        ].copy()

        orders["unit_weight"] = (
            orders["Weight"] / orders["Unit_Quant"]
        )

        self.product_unit_weight = (
            orders.groupby("Product_ID")["unit_weight"]
            .median()
            .to_dict()
        )

        # Normalize and index freight data once, rather than for every shipment.
        self._freight_normalized = self.freight_df.copy()
        self._freight_normalized["_orig_port"] = (
            self._freight_normalized["Orig_Port"].astype(str).str.strip()
        )
        self._freight_normalized["_dest_port"] = (
            self._freight_normalized["Dest_Port"].astype(str).str.strip()
        )
        self._freight_normalized["_carrier"] = (
            self._freight_normalized["Carrier"].astype(str).str.strip()
        )

        for source_col, cache_col in [
            ("Min_Weight_Quant", "_min_weight"),
            ("Max_Weight_Quant", "_max_weight"),
            ("Rate", "_rate"),
            ("Min_Cost", "_min_cost"),
            ("TPT_Day_Count", "_lead_time"),
        ]:
            self._freight_normalized[cache_col] = pd.to_numeric(
                self._freight_normalized[source_col], errors="coerce"
            )

        # Cache route rows as lightweight tuples. This avoids rebuilding
        # pandas DataFrames for every shipment during simulation.
        self._route_records_by_ports = {}
        route_columns = [
            "_orig_port", "_dest_port", "_carrier", "_min_weight",
            "_max_weight", "_rate", "_min_cost", "_lead_time",
        ]
        for record in self._freight_normalized[route_columns].itertuples(
            index=False, name=None
        ):
            (orig_port, dest_port, carrier, min_weight, max_weight,
             rate, min_cost, lead_time) = record

            # Freight data was already numerically normalized above.
            # Filter invalid cost/lead-time records ONCE here, not on every
            # shipment. The cleaned project dataset has no missing freight
            # values, so valid-route behavior remains unchanged.
            if pd.isna(rate) or pd.isna(min_cost) or pd.isna(lead_time):
                continue

            key = (orig_port, dest_port)
            self._route_records_by_ports.setdefault(key, []).append(
                (orig_port, carrier, min_weight, max_weight,
                 rate, min_cost, lead_time)
            )

    def _get_path(self, filename: str) -> str:
        candidates = [
            os.path.join(self.data_dir, filename),
            os.path.join(self.data_dir, "data", filename),
            os.path.join(self.data_dir, "cleaned", filename),
            os.path.join(self.data_dir, "data", "cleaned", filename),
            os.path.join("data", "cleaned", filename),
            filename,
        ]

        for path in candidates:
            if os.path.exists(path):
                return path

        raise FileNotFoundError(
            f"Could not find {filename}. Checked: {candidates}"
        )

    def _load_csv(self, filename: str) -> pd.DataFrame:
        path = self._get_path(filename)
        return pd.read_csv(path)

    def _get_unit_weight(self, product_id: int) -> float:
        weight = self.product_unit_weight.get(product_id)

        if weight is None or weight <= 0:
            raise ValueError(
                f"No valid unit weight is available for Product_ID={product_id}."
            )

        return float(weight)

    def select_route(
        self,
        orig_ports: List[str],
        weight: float,
        dest_port: Optional[str] = None,
    ) -> Tuple[str, str, float, float]:
        """Select a valid route without per-shipment DataFrame operations.

        Returns:
            orig_port, carrier, lead_time, transport_cost

        Weight-range preference, fallback behavior, cost calculation, and
        lead-time tie-break are kept consistent with the previous method.
        """
        if dest_port is None:
            dest_port = self.default_dest_port

        if dest_port is None:
            raise ValueError("No destination port exists in the dataset.")

        destination = str(dest_port).strip()
        cleaned_ports = list(dict.fromkeys(str(port).strip() for port in orig_ports))

        # Gather only route records for the requested origin/destination pairs.
        candidates = []
        for port in cleaned_ports:
            candidates.extend(
                self._route_records_by_ports.get((port, destination), ())
            )

        if not candidates:
            raise ValueError(
                f"No valid freight route exists from plant ports "
                f"{orig_ports} to destination {dest_port}."
            )

        # If any route matches the shipment weight, prefer matching routes.
        # NaN bounds naturally fail comparisons, so no pandas missing-value
        # checks are needed inside this hot path.
        weight_matches = [
            row for row in candidates
            if row[2] <= weight <= row[3]
        ]
        if weight_matches:
            candidates = weight_matches

        # Cost and lead-time validity was checked once during initialization.
        if not candidates:
            raise ValueError(
                "Matching freight rows contain invalid cost/lead-time data."
            )

        # Select the lowest calculated cost, then shortest lead time.
        # Keeping this as a Python min avoids constructing/sorting DataFrames.
        best = min(
            candidates,
            key=lambda row: (max(float(row[4]) * weight, float(row[5])), float(row[6])),
        )
        orig_port, carrier, _min_weight, _max_weight, rate, min_cost, lead_time = best
        calculated_cost = max(float(rate) * weight, float(min_cost))

        return (
            str(orig_port),
            str(carrier),
            float(lead_time),
            float(calculated_cost),
        )

    def create_shipment(
        self,
        plant_code: str,
        product_id: int,
        quantity: float,
        unit_weight: Optional[float] = None,
        orig_port: Optional[str] = None,
        dest_port: Optional[str] = None,
        carrier: Optional[str] = None,
        current_day: int = 0,
    ) -> Shipment:
        """
        Create a physically valid shipment.

        Routing/cost information is always taken from FreightRates.csv.
        """
        if quantity <= 0:
            raise ValueError("Shipment quantity must be positive.")

        if unit_weight is None:
            unit_weight = self._get_unit_weight(product_id)

        weight = float(quantity) * float(unit_weight)

        # If caller did not provide a complete valid route, select one
        # from the cleaned freight table.
        if orig_port is None or carrier is None or dest_port is None:
            if orig_port is None:
                raise ValueError(
                    "orig_port must be supplied so the shipment can be "
                    "matched to the plant's valid ports."
                )

            selected_orig, selected_carrier, lead_time, cost = (
                self.select_route(
                    [orig_port],
                    weight,
                    dest_port=dest_port,
                )
            )

            orig_port = selected_orig
            carrier = selected_carrier
            dest_port = dest_port or self.default_dest_port
        else:
            matches = self.freight_df[
                (self.freight_df["Carrier"].astype(str).str.strip() == str(carrier).strip())
                & (self.freight_df["Orig_Port"].astype(str).str.strip() == str(orig_port).strip())
                & (self.freight_df["Dest_Port"].astype(str).str.strip() == str(dest_port).strip())
                & (self.freight_df["Min_Weight_Quant"] <= weight)
                & (self.freight_df["Max_Weight_Quant"] >= weight)
            ].copy()

            if matches.empty:
                # Do not silently accept an invalid route/carrier.
                return self._create_from_selected_route(
                    plant_code,
                    product_id,
                    quantity,
                    unit_weight,
                    [orig_port],
                    dest_port,
                    current_day,
                )

            row = matches.sort_values(
                ["Min_Cost", "Rate", "TPT_Day_Count"]
            ).iloc[0]

            lead_time = float(row["TPT_Day_Count"])
            rate = float(row["Rate"])
            min_cost = float(row["Min_Cost"])
            cost = max(min_cost, rate * weight)

        self.shipment_counter += 1

        shipment = Shipment(
            shipment_id=f"SHP_{self.shipment_counter:06d}",
            plant_code=str(plant_code),
            product_id=int(product_id),
            quantity=float(quantity),
            weight=float(weight),
            orig_port=str(orig_port),
            dest_port=str(dest_port),
            carrier=str(carrier),
            dispatch_day=int(current_day),
            arrival_day=int(current_day + lead_time),
            transport_cost=float(cost),
        )

        self.active_shipments.append(shipment)
        return shipment

    def _create_from_selected_route(
        self,
        plant_code,
        product_id,
        quantity,
        unit_weight,
        orig_ports,
        dest_port,
        current_day,
    ):
        weight = float(quantity) * float(unit_weight)

        orig_port, carrier, lead_time, cost = self.select_route(
            orig_ports=orig_ports,
            weight=weight,
            dest_port=dest_port,
        )

        self.shipment_counter += 1

        shipment = Shipment(
            shipment_id=f"SHP_{self.shipment_counter:06d}",
            plant_code=str(plant_code),
            product_id=int(product_id),
            quantity=float(quantity),
            weight=weight,
            orig_port=orig_port,
            dest_port=str(dest_port or self.default_dest_port),
            carrier=carrier,
            dispatch_day=int(current_day),
            arrival_day=int(current_day + lead_time),
            transport_cost=float(cost),
        )

        self.active_shipments.append(shipment)
        return shipment

    def get_arriving_shipments(self, current_day: int) -> List[Shipment]:
        arriving = [
            s for s in self.active_shipments
            if s.arrival_day <= current_day
        ]

        self.active_shipments = [
            s for s in self.active_shipments
            if s.arrival_day > current_day
        ]

        self.completed_shipments.extend(arriving)
        return arriving

    def reset(self):
        self.active_shipments.clear()
        self.completed_shipments.clear()
        self.shipment_counter = 0
