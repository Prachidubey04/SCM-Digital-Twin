class Factory:

    def __init__(self, name, production_capacity, initial_raw_material=0):
        self.name = name
        self.production_capacity = production_capacity
        self.raw_material = initial_raw_material
        self.production = 0 

    def receive_material(self, quantity):
        self.raw_material += quantity

    def produce(self):
        self.production = min(
            self.production_capacity,
            self.raw_material
        )

        self.raw_material -= self.production

        return self.production