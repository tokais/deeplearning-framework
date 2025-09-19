import numpy as np
from abc import ABC, abstractmethod
from .Constraints import BaseRegularizer

class BaseOptimizer(ABC):
    def __init__(self, learning_rate:float):
        super().__init__()
        self.learning_rate = learning_rate
        self.regularizer = None
    
    @abstractmethod
    def calculate_update(self, weight_tensor:np.ndarray, gradient_tensor:np.ndarray) -> np.ndarray:
        pass
    
    def add_regularizer(self, regularizer:BaseRegularizer):
        self.regularizer = regularizer


class Sgd(BaseOptimizer):
    def __init__(self, learning_rate:float):
        super().__init__(learning_rate)
    
    def calculate_update(self, weight_tensor:np.ndarray, gradient_tensor:np.ndarray) -> np.ndarray:
        if self.regularizer:
            weight_tensor -= self.learning_rate * self.regularizer.calculate_gradient(weight_tensor)
        weight_tensor = weight_tensor - self.learning_rate * gradient_tensor
        return weight_tensor


class SgdWithMomentum(BaseOptimizer):
    def __init__(self, learning_rate:float, momentum_rate:float):
        super().__init__(learning_rate)
        self.momentum_rate = momentum_rate
        self.v = 0.
    
    def calculate_update(self, weight_tensor:np.ndarray, gradient_tensor:np.ndarray) -> np.ndarray:
        if self.regularizer:
            weight_tensor -= self.learning_rate * self.regularizer.calculate_gradient(weight_tensor)
        self.v = self.momentum_rate * self.v - self.learning_rate * gradient_tensor
        return weight_tensor + self.v


class Adam(BaseOptimizer):
    def __init__(self, learning_rate:float, mu:float, rho:float):
        super().__init__(learning_rate)
        self.mu = mu
        self.rho = rho
        self.v = 0.
        self.r = 0.
        self.k = 0
    
    def calculate_update(self, weight_tensor:np.ndarray, gradient_tensor:np.ndarray) -> np.ndarray:
        if self.regularizer:
            weight_tensor -= self.learning_rate * self.regularizer.calculate_gradient(weight_tensor)
        self.k += 1
        self.v = self.mu * self.v + (1 - self.mu) * gradient_tensor
        self.r = self.rho * self.r + (1 - self.rho) * np.multiply(gradient_tensor, gradient_tensor)
        v_hat = self.v / (1 - self.mu**self.k)
        r_hat = self.r / (1 - self. rho**self.k)
        weight_tensor -= self.learning_rate * (v_hat / (np.sqrt(r_hat) + np.finfo(float).eps))
        return weight_tensor
