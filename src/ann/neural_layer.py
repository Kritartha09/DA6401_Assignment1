"""
Neural Layer Implementation
Handles weight initialization, forward pass, and gradient computation
"""
import numpy as np
from .activations import relu_fnc, relu_der, sig, sig_der, tanhf, tanh_der

class NeuralLayer:

    def __init__(self, input_size, output_size, activation = None, weight_init="xavier"):

        self.input_size = input_size
        self.output_size = output_size
        self.activation_name = activation.lower() if isinstance(activation, str) else activation
        activation = self.activation_name
        #Activations
        if activation == "relu":
            self.activation = relu_fnc
            self.activation_der = relu_der
        elif activation == "sigmoid":
            self.activation = sig
            self.activation_der = sig_der
        elif activation == "tanh":
            self.activation = tanhf
            self.activation_der = tanh_der
        elif activation is None:
            self.activation = None
            self.activation_der = None
        else:
            raise ValueError("Invalid Actiavtion")

        # Weight Initialization
        if weight_init == "random":
            self.W = np.random.randn(output_size, input_size) * 0.05
        # Xavier initialztion prevents gradient vanishing problem    
        elif weight_init == "xavier":
            self.W = np.random.randn(output_size, input_size) * np.sqrt(1 / input_size)
        # preferred for ReLU activations
        elif weight_init == "he":
            self.W = np.random.randn(output_size, input_size) * np.sqrt(2 / input_size)    
        else:
            raise ValueError("weight initialization invalid")

        self.b = np.zeros((output_size, 1))

    def forward(self, X):

        """
        Forward pass through layers and returning the A value
        """

        self.X = X

        # Linear step
        self.Z = self.W @ X + self.b

        # Activation
        if self.activation_name == "relu":
            self.A = relu_fnc(self.Z)

        elif self.activation_name == "sigmoid":
            self.A = sig(self.Z)

        elif self.activation_name == "tanh":
            self.A = tanhf(self.Z)

        elif self.activation_name is None:
            self.A = self.Z

        else:
            raise ValueError("Invalid activation function")

        return self.A

    def backward(self, dA):

        """
        d's represent gradients coming from the next layers
        Backward pass through the layer
        """

        m = self.X.shape[1]

        # Activation gradient
        if self.activation_name == "relu":
            dZ = dA * relu_der(self.Z)

        elif self.activation_name == "sigmoid":
            dZ = dA * sig_der(self.Z)

        elif self.activation_name == "tanh":
            dZ = dA * tanh_der(self.Z)

        elif self.activation_name is None:
            dZ = dA

        else:
            raise ValueError("Unsupported activation function")

        # Gradients
        self.dW = (1/m) * np.dot(dZ, self.X.T)
        self.db = (1/m) * np.sum(dZ, axis=1, keepdims=True)

        # Gradient to previous layer
        dX = np.dot(self.W.T, dZ)

        #return the values to be used later

        return dX, self.dW, self.db