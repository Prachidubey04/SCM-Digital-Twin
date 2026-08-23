import numpy as np


# -------------------------
# SUPPLY CHAIN PARAMETERS
# -------------------------

# Supplier
supplier_capacity = 150

# Factory
factory_capacity = 100
factory_raw_material = 200

# Warehouse
warehouse_capacity = 500
warehouse_inventory = 300

# Simulation
number_of_days = 30


# -------------------------
# 30-DAY SIMULATION
# -------------------------

for day in range(1, number_of_days + 1):

    # -------------------------
    # CUSTOMER DEMAND
    # -------------------------

    customer_demand = np.random.randint(60, 121)


    # -------------------------
    # SUPPLIER
    # -------------------------

    # Supplier sends raw material to factory
    raw_material_received = supplier_capacity

    factory_raw_material += raw_material_received


    # -------------------------
    # FACTORY
    # -------------------------

    # Factory can only produce according to:
    # 1. Its production capacity
    # 2. Available raw material

    production = min(
        factory_capacity,
        factory_raw_material
    )

    # Use raw material for production
    factory_raw_material -= production


    # -------------------------
    # WAREHOUSE
    # -------------------------

    # Send finished products to warehouse
    warehouse_inventory += production

    # Warehouse cannot exceed capacity
    if warehouse_inventory > warehouse_capacity:
        warehouse_inventory = warehouse_capacity


    # -------------------------
    # CUSTOMER
    # -------------------------

    # Warehouse supplies customer
    fulfilled_demand = min(
        warehouse_inventory,
        customer_demand
    )

    # Remove products from warehouse
    warehouse_inventory -= fulfilled_demand


    # Calculate unmet demand
    unfulfilled_demand = (
        customer_demand - fulfilled_demand
    )


    # -------------------------
    # DISPLAY RESULTS
    # -------------------------

    print(
        "Day:", day,
        "| Demand:", customer_demand,
        "| Raw Material:", factory_raw_material,
        "| Production:", production,
        "| Inventory:", warehouse_inventory,
        "| Fulfilled:", fulfilled_demand,
        "| Unfulfilled:", unfulfilled_demand
    )