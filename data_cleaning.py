import pandas as pd
from pathlib import Path

# Original CSV files
DATA_DIR = Path("data/raw")

# Folder for cleaned CSV files
OUT_DIR = Path("data/cleaned")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "FreightRates.csv",
    "OrderList.csv",
    "PlantPorts.csv",
    "ProductsPerPlant.csv",
    "VmiCustomers.csv",
    "WhCapacities.csv",
    "WhCosts.csv"
]

data = {}

# Load and inspect each file
for file in FILES:
    df = pd.read_csv(DATA_DIR / file)
    data[file] = df

    print(f"\n--- {file} ---")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Missing values:", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))

# Remove exact duplicate rows
cleaned = {}

for file, df in data.items():
    df = df.drop_duplicates().copy()
    cleaned[file] = df
    df.to_csv(OUT_DIR / file, index=False)

# Numerical validation
orders = cleaned["OrderList.csv"]
freight = cleaned["FreightRates.csv"]

print("\n--- NUMERICAL CHECKS ---")

print("Order weights <= 0:",
      int((orders["Weight"] <= 0).sum()))

print("Order quantities <= 0:",
      int((orders["Unit_Quant"] <= 0).sum()))

print("Order transit times < 0:",
      int((orders["TPT_Day_Count"] < 0).sum()))

print("Freight rates < 0:",
      int((freight["Rate"] < 0).sum()))

print("Freight transit times < 0:",
      int((freight["TPT_Day_Count"] < 0).sum()))

# Cross-file validation
print("\n--- CROSS-FILE CHECKS ---")

# Service levels
order_services = set(orders["Service_Level"].dropna())
freight_services = set(freight["Service_Level"].dropna())

print(
    "Order service levels missing in freight table:",
    sorted(order_services - freight_services)
)

# Carriers
order_carriers = set(orders["Carrier"].dropna())
freight_carriers = set(freight["Carrier"].dropna())

print(
    "Order carriers missing in freight table:",
    sorted(order_carriers - freight_carriers)
)

# Plants
order_plants = set(orders["Plant_Code"].dropna())

capacity_plants = set(
    cleaned["WhCapacities.csv"]["Plant_Code"].dropna()
)

print(
    "Order plants missing in capacity table:",
    sorted(order_plants - capacity_plants)
)

# Plant + Product relationship
allowed_pairs = set(
    zip(
        cleaned["ProductsPerPlant.csv"]["Plant_Code"],
        cleaned["ProductsPerPlant.csv"]["Product_ID"]
    )
)

order_pairs = set(
    zip(
        orders["Plant_Code"],
        orders["Product_ID"]
    )
)

missing_pairs = order_pairs - allowed_pairs

print(
    "Order Plant+Product pairs missing in ProductsPerPlant:",
    len(missing_pairs)
)

# Plant + Port relationship
plant_ports = set(
    cleaned["PlantPorts.csv"]["Plant_Code"]
)

print(
    "Order plants missing in PlantPorts:",
    len(order_plants - plant_ports)
)

# Plant + warehouse cost relationship
cost_plants = set(
    cleaned["WhCosts.csv"]["Plant_Code"]
)

print(
    "Order plants missing in WhCosts:",
    len(order_plants - cost_plants)
)

# Plant + VMI relationship
vmi_plants = set(
    cleaned["VmiCustomers.csv"]["Plant_Code"]
)

print(
    "Order plants missing in VmiCustomers:",
    len(order_plants - vmi_plants)
)

# Date validation
orders["Order_Date"] = pd.to_datetime(
    orders["Order_Date"],
    errors="coerce"
)

print("Invalid dates:",
      int(orders["Order_Date"].isna().sum()))

print("Unique order dates:",
      orders["Order_Date"].nunique())

print("\nCleaning complete.")
print("Cleaned files saved in:", OUT_DIR)