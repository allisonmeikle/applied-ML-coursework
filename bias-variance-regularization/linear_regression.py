import numpy as np
class LinearRegression:
    def __init__(self, add_bias=True, l1=0.0, l2=0.0):
        self.add_bias = add_bias
        self.l1 = l1
        self.l2 = l2
    
    def fit(self, x, y, optimizer=None):
        if x.ndim == 1:
            x = x[:, None]
        if self.add_bias:
            N = x.shape[0]
            x = np.column_stack([np.ones(N), x])
        N,D = x.shape

        if optimizer is None:
            # Use analytical closed-form solution
            if self.l1 == 0.0 and self.l2 == 0.0:
                self.w = np.linalg.pinv(x.T @ x + self.l2*np.eye(D))@x.T@y
            else:
                self.w = np.linalg.inv(x.T @ x + self.l2*np.eye(D))@x.T@y
            # note there's no closed-form solution w/ l1 regularization
        else: 
            def gradient(x, y, w):
                yh = x @ w
                N, D = x.shape
                grad = np.dot(yh - y, x)/N
                return grad
            w0 = np.zeros(D)  
            self.w = optimizer.run(gradient, x, y, w0, self.l1, self.l2)
        return self
    
    def predict(self, x):
        if self.add_bias:
            x = np.column_stack([np.ones(x.shape[0]), x])
        yh = x@self.w
        return yh
