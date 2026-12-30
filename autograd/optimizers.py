import numpy as np
from typing import List
from abc import ABC, abstractmethod

from autograd.core import Tensor

class Optimizer:
    def __init__(self, parameters: List[Tensor], learning_rate: float):
        self.learning_rate = learning_rate
        self.parameters = parameters
    
    def zero_grad(self):
        for param in self.parameters:
            param.grad = None

    @abstractmethod
    def step(self):
        raise NotImplementedError("Optimizer step method must be implemented in child class")


class BasicOptimizer(Optimizer):

    """
    Just a simple SGD optimizer
    param -= lr * grad
    """
    
    def __init__(self, parameters: List[Tensor], learning_rate: float):
        super().__init__(parameters, learning_rate)
    
    def step(self):
        for param in self.parameters:
            if param.requires_grad:
                if param.grad is None: 
                    print(f"WARN: Param {param.name} requires grad but has None gradient")
                    continue
                param -= self.learning_rate * param.grad.view(np.ndarray)


class RMSProp(Optimizer):    

    """
    RMS optimizer
    Calculates a velocity to adjust learning speed
    """

    def __init__(self, parameters: List[Tensor], learning_rate: float, beta: float = 0.9, epsilon: float = 1e-6):
        super().__init__(parameters, learning_rate)
        self.beta = beta
        self.epsilon = epsilon
        self.v = [0. for _ in range(len(parameters))]
    
    def step(self):
        for i, param in enumerate(self.parameters):
            if param.requires_grad:
                if param.grad is None: 
                    print(f"WARN: Param {param.name} requires grad but has None gradient")
                    continue
                # Update moving average of squared gradients
                self.v[i] = self.beta * self.v[i] + (1 - self.beta) * param.grad.view(np.ndarray) ** 2
                # Update parameters
                param -= self.learning_rate * param.grad.view(np.ndarray) / (np.sqrt(self.v[i]) + self.epsilon)

class Adam(Optimizer):

    """
    Adam optimizer
    Momentum based parameter updates
    """
    
    def __init__(
            self, 
            parameters: List[Tensor], 
            learning_rate: float, 
            beta_1: float = 0.9, 
            beta_2: float = 0.999, 
            epsilon: float = 1e-7
        ):
            super().__init__(parameters, learning_rate)
            self.beta_1 = beta_1
            self.beta_2 = beta_2
            self.epsilon = epsilon
            
            self.m = [0 for _ in range(len(parameters))]
            self.v = [0 for _ in range(len(parameters))]
            self.t = 0  # Time step

    def step(self):
        self.t += 1
        
        for i, param in enumerate(self.parameters):
            if param.requires_grad:
                if param.grad is None: 
                    print(f"WARN: Param {param.name} requires grad but has None gradient: {param.grad}")
                    continue
                # Update biased first moment estimate
                self.m[i] = self.beta_1 * self.m[i] + (1.0 - self.beta_1) * param.grad.view(np.ndarray)
                # Update biased second moment estimate
                self.v[i] = self.beta_2 * self.v[i] + (1.0 - self.beta_2) * param.grad.view(np.ndarray) ** 2
                
                # Compute bias-corrected moment estimates
                m_hat = self.m[i] / (1.0 - self.beta_1 ** self.t)
                v_hat = self.v[i] / (1.0 - self.beta_2 ** self.t)
                
                # Update parameters
                param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)