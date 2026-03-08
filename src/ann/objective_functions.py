"""
Loss/Objective Functions and Their Derivatives
Implements: Cross-Entropy, Mean Squared Error (MSE)
"""

import numpy as np

def softmax(logits):
   
    #computing softmax probabilities from provided logits
    logits_acc = logits - np.max(logits, axis=0, keepdims=True)
    exp_val = np.exp(logits_acc)
    probabilities = exp_val / (np.sum(exp_val, axis=0, keepdims=True))
    return probabilities


def cross_entropy_loss(Y, logits):
    #computing the Cross entropy loss 
    
    M = Y.shape[1]
    prob = softmax(logits)
    loss = (1/M)*(-np.sum(Y*np.log(prob + 1e-12)))
    return loss


def cross_entropy_der(Y, logits):
    
    #Computing the Gradient of cross entropy loss 
    M = Y.shape[1]
    prob = softmax(logits)
    dZ = (prob - Y)/M
    return dZ


def mse_loss(predictions, Y):
    #Mean squared error loss
    M = Y.shape[1]
    loss = (1/(2*M))* np.sum((predictions - Y)**2) 
    return loss


def mse_der(predictions, Y):
    
    #Gradient of MSE loss

    M = Y.shape[1]
    dA = (predictions-Y)/M
    return dA