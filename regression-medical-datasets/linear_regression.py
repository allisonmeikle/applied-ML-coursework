import numpy as np
class LinearRegression:
    def __init__(self, add_bias=True):
        self.add_bias = add_bias
    
    def fit(self, x, y, optimizer=None):
        if x.ndim == 1:
            x = x[:, None]
        if self.add_bias:
            N = x.shape[0]
            x = np.column_stack([x,np.ones(N)])
        N,D = x.shape

        if optimizer is None:
            # Use analytical closed-form solution
            self.w = np.linalg.inv(x.T @ x)@x.T@y
        else: 
            def gradient(x, y, w):
                yh = x @ w
                N, D = x.shape
                grad = np.dot(yh - y, x)/N
                return grad
            w0 = np.zeros(D)  
            self.w = optimizer.run(gradient, x, y, w0)
        return self
    
    def predict(self, x):
        if self.add_bias:
            x = np.column_stack([x, np.ones(x.shape[0])])
        yh = x@self.w
        return yh