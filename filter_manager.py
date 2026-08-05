from effects import *

class FilterManager:

    def __init__(self):

        self.index = 0

        self.filters = [

            original,

            thermal,

            blur,

            edge,

            sharpen,

            invert,

            bw

        ]

        self.names = [

            "Original",

            "Thermal",

            "Blur",

            "Edge",

            "Sharpen",

            "Invert",

            "B&W"

        ]

    def next(self):

        self.index += 1
        self.index %= len(self.filters)

    def apply(self, frame, quad):

        return self.filters[self.index](frame, quad)

    def current_name(self):

        return self.names[self.index]