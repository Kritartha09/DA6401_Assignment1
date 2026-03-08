"""
Optimization Algorithms
Implements: SGD, Momentum, NAG, RMSProp
"""

import numpy as np
class SGD:
    def __init__(self, learning_rate=0.001):
        self.learningrate = learning_rate
     # Updates through the layers
    def update(self, layers):
        for layer in layers:
            layer.W = layer.W - self.learningrate * layer.dW
            layer.b = layer.b - self.learningrate * layer.db


class Momentum:
    def __init__(self, layers, learning_rate=0.01, beta=0.8):
        self.learningrate = learning_rate
        self.beta = beta

        self.vW = [np.zeros_like(layer.W) for layer in layers]
        self.vb = [np.zeros_like(layer.b) for layer in layers]

    def update(self, layers):
        for i, layer in enumerate(layers):

            self.vW[i] = self.beta * self.vW[i] + (1 - self.beta) * layer.dW
            self.vb[i] = self.beta * self.vb[i] + (1 - self.beta) * layer.db

            layer.W = layer.W - self.lr * self.vW[i]
            layer.b = layer.b - self.lr * self.vb[i]


class NAG:
    def __init__(self, layers, learning_rate=0.001, beta=0.9):
        self.learningrate = learning_rate
        self.beta = beta

        self.vW = [np.zeros_like(layer.W) for layer in layers]
        self.vb = [np.zeros_like(layer.b) for layer in layers]

    def update(self, layers):
        for i, layer in enumerate(layers):

            v_prev_W = self.vW[i]
            v_prev_b = self.vb[i]

            self.vW[i] = self.beta * self.vW[i] + (1 - self.beta) * layer.dW
            self.vb[i] = self.beta * self.vb[i] + (1 - self.beta) * layer.db

            layer.W = layer.W - self.learningrate * ((-self.beta * v_prev_W) + (1 + self.beta) * self.vW[i])
            layer.b = layer.b - self.learningrate * ((-self.beta * v_prev_b) + (1 + self.beta) * self.vb[i])


class RMSProp:
    def __init__(self, layers, learning_rate=0.001, beta=0.9, epsilon=1e-8):
        self.lr = learning_rate
        self.beta = beta
        self.epsilon = epsilon

        self.sW = [np.zeros_like(layer.W) for layer in layers]
        self.sb = [np.zeros_like(layer.b) for layer in layers]

    def update(self, layers):
        for i, layer in enumerate(layers):

            self.sW[i] = self.beta * self.sW[i] + (1 - self.beta) * (layer.dW ** 2)
            self.sb[i] = self.beta * self.sb[i] + (1 - self.beta) * (layer.db ** 2)

            layer.W -= self.lr * layer.dW / (np.sqrt(self.sW[i]) + self.epsilon)
            layer.b -= self.lr * layer.db / (np.sqrt(self.sb[i]) + self.epsilon)