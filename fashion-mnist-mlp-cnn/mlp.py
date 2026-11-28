import numpy as np

# Activation functions
def sigmoid(z): return 1 / (1 + np.exp(-z))
def sigmoid_deriv(z):
    s = sigmoid(z)
    return s * (1 - s)
def relu(z): return np.maximum(0, z)
def relu_deriv(z): return (z > 0).astype(float)
def tanh_deriv(z): return 1 - np.tanh(z)**2
def leaky_relu(z): return np.where(z > 0, z, 0.01*z)
def leaky_deriv(z): return np.where(z > 0, 1, 0.01)

activations = {
    "sigmoid": (sigmoid, sigmoid_deriv),
    "tanh": (np.tanh, tanh_deriv),
    "relu": (relu, relu_deriv),
    "leaky_relu": (leaky_relu, leaky_deriv)
}

class MLP:
    def __init__(self, activation_function, num_hidden_layers, units_per_layer, input_dim, output_dim, reg=None, l=0.0):
        np.random.seed(33)
        self.num_layers = num_hidden_layers
        self.output_dim = output_dim
        self.activation, self.activation_deriv = activations[activation_function]
        self.reg_type = reg
        self.lda = l
        
        
        # Build layer sizes: [input] + hidden + [output]
        sizes = [input_dim] + units_per_layer + [output_dim]
        
        # Initialize weights and biases
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            n_in, n_out = sizes[i], sizes[i+1]
            
            if i == len(sizes) - 2:
                W = np.random.randn(n_out, n_in)
            else:
                # He initialization for ReLU variants
                if activation_function.lower() in ['relu', 'leaky_relu']:
                    W = np.random.randn(n_out, n_in) * np.sqrt(2.0 / n_in) 

                # Xavier initialization for tanh/sigmoid
                elif activation_function.lower() in ['tanh', 'sigmoid']:
                    W = np.random.randn(n_out, n_in) * np.sqrt(2.0 / (n_in + n_out)) 

                # Generic fallback (1/sqrt(n))
                else:
                    W = np.random.randn(n_out, n_in) / np.sqrt(n_in) 
            
            b = np.zeros((n_out, 1))

            self.W.append(W)
            self.b.append(b)
    
    def _softmax(self, z):
        z_stable = z - np.max(z, axis=0, keepdims=True)
        exp_z = np.exp(z_stable)
        return exp_z / np.sum(exp_z, axis=0, keepdims=True)
    
    def _forward(self, X):
        activations = [X.T]  # Start with input
        z_values = []
        
        # Forward through all layers
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = W @ activations[-1] + b
            z_values.append(z)
            
            # Apply activation (softmax for last layer, chosen activation for others)
            if i == len(self.W) - 1:  # Output layer
                a = self._softmax(z)
            else:  # Hidden layers
                a = self.activation(z)
            activations.append(a)
        
        return activations, z_values
    
    def _backward(self, X, y, activations, z_values, lr):
        batch_size = X.shape[0]
        y_onehot = np.eye(self.output_dim)[y].T if y.ndim == 1 else y.T
        
        # Start with output error
        delta = (activations[-1] - y_onehot) / batch_size
        
        # Backward through all layers
        for i in reversed(range(len(self.W))):
            # Compute gradients
            dW = delta @ activations[i].T
            db = np.sum(delta, axis=1, keepdims=True)
            
            
            #regularization
            if self.reg_type == "l1":
                dW += self.lda * np.sign(self.W[i])
            if self.reg_type == "l2":
                dW += self.lda * self.W[i]
            
            
            # Update weights
            self.W[i] -= lr * dW
            self.b[i] -= lr * db
            
            # Propagate error to previous layer (if not at input)
            
            if i > 0:
                delta = self.W[i].T @ delta
                delta *= self.activation_deriv(z_values[i-1])
    
    def fit(self, X, y, X_val=None, y_val=None, learning_rate=1e-4, epochs=100, batch_size=32, verbose=True):
        n_samples = X.shape[0]
        history = {"train_loss": [], "val_loss": []}
        
        for epoch in range(epochs):
            # Shuffle data
            idx = np.random.permutation(n_samples)
            X_shuffled, y_shuffled = X[idx], y[idx]
            
            epoch_loss = 0
            for i in range(0, n_samples, batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]
                
                # Forward and backward pass
                activations, z_values = self._forward(X_batch)
                
                
                self._backward(X_batch, y_batch, activations, z_values, learning_rate)
                
                # Compute loss
                y_pred = activations[-1].T
                y_true = np.eye(self.output_dim)[y_batch] if y_batch.ndim == 1 else y_batch
                loss = -np.mean(np.sum(y_true * np.log(y_pred + 1e-15), axis=1))
                
                # need to include the regularization in the loss
                # might want to scale depending on batch size
                if self.reg_type == "l1":
                    loss += self.lda * sum(np.sum(np.abs(W)) for W in self.W)
                if self.reg_type == "l2":
                    loss += (self.lda / 2.0) * sum(np.sum(W ** 2) for W in self.W)
                
                epoch_loss += loss * len(X_batch)
            
            train_loss = epoch_loss / n_samples
            history["train_loss"].append(train_loss)
            
            # validation loss
            if X_val is not None and y_val is not None:
                val_pred = self._forward(X_val)[0][-1].T
                y_val_true = np.eye(self.output_dim)[y_val] if y_val.ndim == 1 else y_val
                val_loss = -np.mean(np.sum(y_val_true * np.log(val_pred + 1e-15), axis=1))
                if self.reg_type == "l1":
                    val_loss += self.lda * sum(np.sum(np.abs(W)) for W in self.W)
                if self.reg_type == "l2":
                    val_loss += (self.lda / 2.0) * sum(np.sum(W ** 2) for W in self.W)
                history["val_loss"].append(val_loss)
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {history['train_loss'][-1]:.4f}")
        
        return history

    def predict(self, X):
        activations, _ = self._forward(X)
        return np.argmax(activations[-1], axis=0)
    
    def evaluate_hyperparameters(self, X_train, y_train, X_val, y_val, learning_rates, epochs, batch_sizes, num_hidden_layers, num_hidden_units):
        # implement a grid search on validation error here
        pass

def evaluate_acc(y_true, y_pred):
    return np.mean(y_true == y_pred)

if __name__ == "__main__":
    # test the implementation
    from sklearn.datasets import make_classification
    from sklearn.preprocessing import StandardScaler

    # Generate test data 
    X_test, y_test = make_classification(n_samples=200, n_features=10, n_classes=3, 
                                        n_informative=8, n_redundant=2, random_state=42)
    X_test = StandardScaler().fit_transform(X_test)

    print("Testing MLP :")

    # Test different architectures
    configs = [(0, []), (1, [16]), (2, [16, 8])]
    for layers, units in configs:
        mlp = MLP("relu", layers, units, 10, 3)
        losses = mlp.fit(X_test, y_test, epochs=20, verbose=False)
        preds = mlp.predict(X_test)
        acc = evaluate_acc(y_test, preds)
        print(f"{layers} layers: Loss={losses['train_loss'][-1]:.3f}, Acc={acc:.3f}")
