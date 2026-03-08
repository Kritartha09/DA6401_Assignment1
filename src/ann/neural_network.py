"""
Main Neural Network Model class
Handles forward and backward propagation loops
"""

import numpy as np
from .neural_layer import NeuralLayer
from .objective_functions import cross_entropy_loss, cross_entropy_der

class NeuralNetwork:
    """
    Main model class that orchestrates the neural network training and inference.
    """

    def __init__(self, cli_args):
        """
        Initialize the neural network.

        Args:
            cli_args: Command-line arguments for configuring the network
        """

        self.layers = []
 
        # network structure
        input_size = 784

        hidden_layers = cli_args.hidden_layers
        num_neurons = cli_args.num_neurons
        output_size = cli_args.output_size

        activation = cli_args.activation

        hidden_sizes = [num_neurons] * hidden_layers

        layer_sizes = [input_size] + hidden_sizes + [output_size]
        # loop for creating layers
        len_layer = len(layer_sizes)
        for i in range(len_layer - 1):

            if i == len_layer - 2:
                act = None
            else:
                act = activation

            layer = NeuralLayer(
                input_size=layer_sizes[i],
                output_size=layer_sizes[i+1],
                activation=act
            )

            self.layers.append(layer)

        self.optimizer = cli_args.optimizer
        self.learning_rate = cli_args.learning_rate


    def forward(self, X):
        """
        Forward propagation through all layers.
        
        Args:
            X: Input data
            
        Returns:
            Output logits
        """

        out = X

        for layer in self.layers:
            out = layer.forward(out)

        return out


    def backward(self, y_true, y_pred):
        """
        Backward propagation to compute gradients.
        
        Args:
            y_true: True labels
            y_pred: Predicted outputs
            
        Returns:
            return grad_w, grad_b
        """

        grads_w = []
        grads_b = []

        # derivative of loss
        grad = cross_entropy_der(y_true, y_pred)

        # reverse layer order
        for layer in reversed(self.layers):

            grad, grad_w, grad_b = layer.backward(grad)

            grads_w.insert(0, grad_w)
            grads_b.insert(0, grad_b)

        return grads_w, grads_b


    def update_weights(self, grad_w, grad_b):
        """
        Update weights using the optimizer.
        """

        for i, layer in enumerate(self.layers):

            layer.W -= self.learning_rate * grad_w[i]
            layer.b -= self.learning_rate * grad_b[i]


    def train(self, X_train, y_train, epochs, batch_size):
        """
        Train the network for specified epochs.
        """

        n = X_train.shape[0]

        for epoch in range(epochs):

            permutation = np.random.permutation(n)
            X_train = X_train[permutation]
            y_train = y_train[permutation]

            for i in range(0, n, batch_size):

                X_batch = X_train[i:i+batch_size].T
                y_batch = y_train[i:i+batch_size].T

                # forward
                y_pred = self.forward(X_batch)

                # backward
                grad_w, grad_b = self.backward(y_batch, y_pred)
                import wandb
                grad_norm =np.linalg.norm(grad_w[0])
                wandb.log({"grad_norm_layer1": grad_norm})

                # update
                self.update_weights(grad_w, grad_b)

            # compute loss for monitoring
            y_pred = self.forward(X_train.T)
            loss = cross_entropy_loss(y_pred, y_train.T)

            print(f"Epoch {epoch+1}, Loss: {loss}")
            import wandb
            wandb.log({"loss": loss, "epoch": epoch + 1})


    def evaluate(self, X, y):

        # forward pass
        y_pred = self.forward(X.T)

        # predicted class indices
        predictions = np.argmax(y_pred, axis=0)

        # true labels
        labels = np.argmax(y.T, axis=0)
        accuracy = np.mean(predictions == labels)

        return accuracy
    
    def get_weights(self):
        """
        Return all weights and biases as a dictionary.
        """
        weights = {}

        for i, layer in enumerate(self.layers):
            weights[f"W{i}"] = layer.W
            weights[f"b{i}"] = layer.b

        return weights


    def set_weights(self, weights):
        """
        Load weights into the network.
        """

        for i, layer in enumerate(self.layers):
            layer.W = weights[f"W{i}"]
            layer.b = weights[f"b{i}"]