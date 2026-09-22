class Supplier:

    def __init__(self, name, capacity, lead_time):
        self.name = name
        self.capacity = capacity
        self.lead_time = lead_time
        self.shipments = []

    def send_material(self):
        return self.capacity

    def receive_shipments(self, current_day):

        arriving = []
        remaining = []

        for shipment in self.shipments:

            if shipment["arrival_day"] == current_day:
                arriving.append(shipment)
            else:
                remaining.append(shipment)

        self.shipments = remaining

        return arriving