"""
Activation Functions and Their Derivatives
Implements: ReLU, Sigmoid, Tanh, Softmax
"""
import numpy as np
#definition of relu functioin
def relu_fnc(x):
    f1 = np.maximum(0, x)
    return f1
#writing the relufunction derivative
def relu_der(x):
    f2 = np.where(x > 0, 1, 0)
    return f2
#definition of sigmoid function
def sig(x):
    f3= 1 / (1 + np.exp(-x))
    return f3
#derivative of the sigoid function
def sig_der(x):
    s = sig(x)
    return s * (1 - s)
#definition of tanh func
def tanhf(x):
    t = np.tanh(x)
    return t
#tanh derivative
def tanh_der(x):
    return 1 - t*t

#Softmax for lossfunc
def softmax(x):
    max_val = np.max(x, axis=1).reshape(-1, 1)
    #softmax(z)=softmax(z-a); does not change the prob!!
    shifted_x = x - max_val
    
    exp_values = np.exp(shifted_x)
    
    row_sums = np.sum(exp_values, axis=1).reshape(-1, 1)
    
    probabilities = exp_values / row_sums
    
    return probabilities
