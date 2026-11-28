import numpy as np

class MiniBatchSGD:
    def __init__(self, batch_size: int, learning_rate: float, max_iters=1e4, epsilon=1e-8, record_history=False, random_seed = 1234):
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_iters = max_iters
        self.epsilon = epsilon
        self.record_history = record_history
        self.random_seed = random_seed
        if record_history:
            self.w_history = []

    def run(self, gradient_fn, x, y, w):
        grad = np.inf
        t = 1
        N, D = x.shape
        rng = np.random.default_rng(self.random_seed)
        while True:
            # Generates a new epoch in a random order
            indices = np.arange(N)
            rng.shuffle(indices)
            
            for start in range (0, N, self.batch_size):
                end = start + self.batch_size
                batch_idx = indices[start:end]
                xb, yb = x[batch_idx], y[batch_idx]

                grad = gradient_fn(xb, yb, w)
                w -= self.learning_rate*grad
                t += 1

                if (self.record_history):
                    self.w_history.append(w.copy())

                # Termination checks
                if (np.linalg.norm(grad) <= self.epsilon or t >= self.max_iters):
                    return w