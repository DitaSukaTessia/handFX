import numpy as np

class QuadTracker:

    def __init__(self, alpha=0.75):

        self.alpha = alpha
        self.prev = None

    def update(self, quad):

        quad = quad.astype(np.float32)

        if self.prev is None:
            self.prev = quad
            return quad

        self.prev = (
            self.prev * self.alpha +
            quad * (1-self.alpha)
        )

        return self.prev