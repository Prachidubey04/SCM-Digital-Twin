from pathlib import Path
import pandas as pd


class PlantManager:
    """
    Manages plant information for the Supply Chain Digital Twin.

    Important:
    WhCapacities.csv defines Daily_Capacity as the maximum
    NUMBER OF ORDERS that a plant can process per day.

    It is NOT interpreted as physical production units.
    """

    def __init__(self, data_dir="."):
        self.data_dir = Path(data_dir)

        # Store all plant information here
        self.plants = {}

        # Load the required datasets
        self.products_per_plant = pd.read_csv(
            self._get_path("ProductsPerPlant.csv")
        )

        self.capacities = pd.read_csv(
            self._get_path("WhCapacities.csv")
        )

        self.vmi_customers = pd.read_csv(
            self._get_path("VmiCustomers.csv")
        )

        self.plant_ports = pd.read_csv(
            self._get_path("PlantPorts.csv")
        )

        # Build the plant structure
        self._initialize_plants()

    # =========================================================
    # PATH HELPER
    # =========================================================

    def _get_path(self, filename):
        """
        Return the path of a dataset.

        The project can use either:
            data_dir/
                filename

        or:
            data_dir/
                cleaned/
                filename
        """

        direct_path = self.data_dir / filename

        if direct_path.exists():
            return direct_path

        cleaned_path = (
            self.data_dir
            / "cleaned"
            / filename
        )

        if cleaned_path.exists():
            return cleaned_path

        # Return the direct path so that pandas
        # produces the normal file-not-found error.
        return direct_path

    # =========================================================
    # INITIALIZE PLANTS
    # =========================================================

    def _initialize_plants(self):
        """
        Build the internal plant dictionary from the
        seven dataset relationships.
        """

        # -----------------------------------------------------
        # Products supported by each plant
        # -----------------------------------------------------

        products_by_plant = (
            self.products_per_plant
            .groupby("Plant_Code")["Product_ID"]
            .apply(
                lambda values: set(
                    pd.to_numeric(
                        values,
                        errors="coerce"
                    )
                    .dropna()
                    .astype(int)
                )
            )
            .to_dict()
        )

        # -----------------------------------------------------
        # Daily order-processing capacity
        # -----------------------------------------------------

        capacities = (
            self.capacities
            .set_index("Plant_Code")["Daily_Capacity"]
            .to_dict()
        )

        # -----------------------------------------------------
        # Ports connected to each plant
        # -----------------------------------------------------

        ports_by_plant = (
            self.plant_ports
            .groupby("Plant_Code")["Ports"]
            .apply(
                lambda values: [
                    str(value).strip()
                    for value in values
                ]
            )
            .to_dict()
        )

        # -----------------------------------------------------
        # VMI customers
        # -----------------------------------------------------

        customers_by_plant = (
            self.vmi_customers
            .groupby("Plant_Code")["Customer"]
            .apply(
                lambda values: set(
                    str(value).strip()
                    for value in values
                )
            )
            .to_dict()
        )

        # -----------------------------------------------------
        # Collect all plants appearing in the plant-product
        # relationship.
        # -----------------------------------------------------

        all_plants = set(
            products_by_plant.keys()
        )

        # -----------------------------------------------------
        # Create plant records
        # -----------------------------------------------------

        for plant_code in all_plants:

            plant_code = str(
                plant_code
            ).strip()

            capacity = capacities.get(
                plant_code,
                0
            )

            self.plants[plant_code] = {

                # Products this plant is allowed
                # to handle.
                "products": products_by_plant.get(
                    plant_code,
                    set()
                ),

                # Maximum number of orders
                # that can be processed per day.
                "daily_capacity": int(
                    float(capacity)
                ),

                # Number of replenishment orders
                # already processed today.
                "used_capacity_today": 0,

                # Shipping ports connected
                # to this plant.
                "ports": ports_by_plant.get(
                    plant_code,
                    []
                ),

                # VMI customer restrictions.
                "customers": customers_by_plant.get(
                    plant_code,
                    set()
                )
            }

    # =========================================================
    # RESET DAILY CAPACITY
    # =========================================================

    def reset_daily_capacity(self):
        """
        Reset the number of processed orders for every
        plant at the beginning of a new simulation day.
        """

        for plant in self.plants.values():

            plant[
                "used_capacity_today"
            ] = 0

    # =========================================================
    # PRODUCT CHECK
    # =========================================================

    def can_produce(
        self,
        plant_code,
        product_id
    ):
        """
        Check whether the plant is allowed to handle
        the requested product.

        ProductsPerPlant.csv defines this relationship.
        """

        plant = self.plants.get(
            str(plant_code).strip()
        )

        if plant is None:
            return False

        try:
            product_id = int(
                product_id
            )
        except (TypeError, ValueError):
            return False

        return (
            product_id
            in plant["products"]
        )

    # =========================================================
    # ALLOCATE ONE ORDER SLOT
    # =========================================================

    def allocate_capacity(
        self,
        plant_code
    ):
        """
        Reserve ONE order-processing slot.

        Important:
        The quantity of units in the replenishment order
        does not determine plant capacity.

        One replenishment shipment/order consumes
        one order-processing slot.
        """

        plant = self.plants.get(
            str(plant_code).strip()
        )

        if plant is None:
            return False

        # Check whether all daily order slots
        # have already been used.
        if (
            plant["used_capacity_today"]
            >= plant["daily_capacity"]
        ):
            return False

        # Consume one order slot.
        plant[
            "used_capacity_today"
        ] += 1

        return True

    # =========================================================
    # REMAINING CAPACITY
    # =========================================================

    def get_remaining_capacity(
        self,
        plant_code
    ):
        """
        Return the number of order-processing
        slots remaining today.
        """

        plant = self.plants.get(
            str(plant_code).strip()
        )

        if plant is None:
            return 0

        return max(
            0,
            plant["daily_capacity"]
            - plant["used_capacity_today"]
        )

    # =========================================================
    # GET DAILY CAPACITY
    # =========================================================

    def get_daily_capacity(
        self,
        plant_code
    ):
        """
        Return the documented daily order-processing
        capacity of the plant.
        """

        plant = self.plants.get(
            str(plant_code).strip()
        )

        if plant is None:
            return 0

        return plant[
            "daily_capacity"
        ]

    # =========================================================
    # GET PLANT PORTS
    # =========================================================

    def get_plant_ports(
        self,
        plant_code
    ):
        """
        Return the shipping ports connected
        to a plant.
        """

        plant = self.plants.get(
            str(plant_code).strip()
        )

        if plant is None:
            return []

        return plant[
            "ports"
        ]

    # =========================================================
    # GET VMI CUSTOMERS
    # =========================================================

    def get_vmi_customers(
        self,
        plant_code
    ):
        """
        Return customers associated with the plant
        through VMI constraints.
        """

        plant = self.plants.get(
            str(plant_code).strip()
        )

        if plant is None:
            return set()

        return plant[
            "customers"
        ]

    # =========================================================
    # GET ALL PLANTS
    # =========================================================

    def get_all_plants(self):
        """
        Return the complete plant dictionary.
        """

        return self.plants