import numpy as np

class LogisticRegression:
    
    def __init__(self, add_bias=True, l2_reg=0):
        self.add_bias = add_bias
        self.l2_reg = l2_reg
        
    def fit(self, x, y, optimizer):
        if x.ndim == 1:
            x = x[:, None]
        if self.add_bias:
            N = x.shape[0]
            x = np.column_stack([x,np.ones(N)])
        N,D = x.shape

        def gradient(x, y, w):
            logistic = lambda z: 1./ (1 + np.exp(-z))
            yh = logistic(np.dot(x,w))
            grad = np.dot(yh - y, x)/N
            # Do not regularize the bias
            reg = self.l2_reg * np.concatenate([w[:-1], [0]])
            grad += reg
            return grad
        w0 = np.zeros(D)  
        self.w = optimizer.run(gradient, x, y, w0)
        return self
    
    def predict(self, x):
        if x.ndim == 1:
            x = x[:, None]
        Nt = x.shape[0]
        if self.add_bias:
            x = np.column_stack([x,np.ones(Nt)])
        logistic = lambda z: 1./ (1 + np.exp(-z))       #logistic function
        yh = logistic(np.dot(x,self.w))            #predict output
        return yh