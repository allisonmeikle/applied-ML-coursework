import numpy as np

class GradientDescent:
    def __init__(self, learning_rate=.001, max_epochs=5000, record_history=False):
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.record_history = record_history
        if record_history:
            self.w_history = [] 

    def run(self, gradient_fn, x, y, w, l1 = 0.0, l2 = 0.0):
        grad = np.inf
        num_epochs = 0
        has_bias = np.all(x[:, 0] == 1)
        while num_epochs < self.max_epochs:
            grad = gradient_fn(x, y, w)

            # L1 regularization gradient: λ * sign(w)
            if l1 != 0.0:
                l1_grad = l1 * np.sign(w)
                if has_bias:
                    l1_grad[0] = 0  # Don't regularize bias term
                grad += l1_grad
                
            # L2 regularization gradient: λ * w
            if l2 != 0.0:
                l2_grad = l2 * w
                if has_bias:
                    l2_grad[0] = 0  # Don't regularize bias term
                grad += l2_grad

            w = w - self.learning_rate * grad 
            if self.record_history:
                self.w_history.append(np.array(w))

            num_epochs += 1
        
        return w