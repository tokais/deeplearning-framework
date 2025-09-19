from .Base import *
from .Initializers import BaseInitializer
from ..Optimization.Optimizers import BaseOptimizer
import numpy as np

class FullyConnected(BaseLayer):
    def __init__(self, input_size:int, output_size:int):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.trainable = True
        self._optimizer = None
        self._weights = np.random.uniform(0, 1, (input_size + 1, output_size))
        self._gradient_weights = None
        self._input = None
            
    @property
    def optimizer(self) -> BaseOptimizer:
        return self._optimizer
    
    @optimizer.setter
    def optimizer(self, value:BaseOptimizer):
        self._optimizer = value
        
    @property
    def gradient_weights(self) -> np.ndarray:
        return self._gradient_weights
    
    @gradient_weights.setter
    def gradient_weights(self, value:np.ndarray):
        self._gradient_weights = value
    
    @property
    def weights(self) -> np.ndarray:
        return self._weights
    
    @weights.setter
    def weights(self, value:np.ndarray):
        self._weights = value
    
    @property
    def input(self) -> np.ndarray:
        return self._input
    
    @input.setter
    def input(self, value:np.ndarray):
        self._input = value
    
    def initialize(self, weights_initializer:BaseInitializer, bias_initializer:BaseInitializer):
        fan_in, fan_out = self.weights[:-1,:].shape
        self.weights[:-1,:] = weights_initializer.initialize((fan_in, fan_out), fan_in, fan_out)
        self.weights[-1,:] = bias_initializer.initialize((1,fan_out), 1, fan_out)
    
    def forward(self, input_tensor:np.ndarray) -> np.ndarray:
        batch_size = input_tensor.shape[0]
        self.input = np.concatenate([input_tensor, np.ones((batch_size, 1))], axis=1)
        return self.input @ self.weights
    
    def backward(self, error_tensor:np.ndarray, update_weights:bool=True) -> np.ndarray:
        previous_error_tensor = error_tensor @ self.weights[:-1,:].T
        self.gradient_weights = self.input.T @ error_tensor
        if update_weights:
            self.weights = self.calculate_update(self.weights, self.gradient_weights)
        return previous_error_tensor
    
    def calculate_update(self, weight_tensor:np.ndarray, gradient_tensor:np.ndarray) -> np.ndarray:
        if self.optimizer is None:
            return weight_tensor
        else:
            return self.optimizer.calculate_update(weight_tensor, gradient_tensor)