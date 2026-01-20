class BottleCounter:
    def __init__(self):
        self.total_count = 0
        self.present = False

    def update(self, detected):
        if detected and not self.present:
            self.total_count += 1
            self.present = True
        if not detected:
            self.present = False
