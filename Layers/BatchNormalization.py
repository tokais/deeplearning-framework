import numpy as np
from .Base import BaseLayer
from .Helpers import compute_bn_gradients
from ..Optimization.Optimizers import BaseOptimizer


class BatchNormalization(BaseLayer):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.trainable = True
        self.epsilon = np.finfo(float).eps
        self.alpha = 0.8
        self.is_convolutional = False
        self._optimizer = None
        self.weights = None
        self.bias = None
        self._gradient_weights = None
        self._gradient_bias = None
        self.moving_mean = None
        self.moving_var = None
        self.input = None
        self.input_norm = None
        self.mean = None
        self.var = None
        self.b, self.h, self.m, self.n = 0, 0, 0, 0
        self.initialize()
    
    @property
    def testing_phase(self) -> str:
        return self._testing_phase
    
    @testing_phase.setter
    def testing_phase(self, value):
        self._testing_phase = value
    
    @property
    def optimizer(self) -> BaseOptimizer:
        return self._optimizer
    
    @optimizer.setter
    def optimizer(self, value:BaseOptimizer):
        self._optimizer = value
    
    @property
    def gradient_weights(self) -> np.ndarray:
        return self._gradient_weights
    
    @property
    def gradient_bias(self) -> np.ndarray:
        return self._gradient_bias
    
    def initialize(self, _=None, __=None):
        self.weights = np.ones(self.channels)
        self.bias = np.zeros(self.channels)
        self._gradient_weights = np.zeros_like(self.weights)
        self._gradient_bias = np.zeros_like(self.bias)
    
    def reformat(self, tensor:np.ndarray) -> np.ndarray:
        if len(tensor.shape) == 4:
            b, h, m, n = tensor.shape
            tensor = tensor.reshape(b, h, m*n).transpose(0, 2, 1).reshape(b*m*n, h)
            self.b, self.h, self.m, self.n = b, h, m, n
        elif len(tensor.shape) == 2 and self.is_convolutional:
            b, h, m, n = self.b, self.h, self.m, self.n
            tensor = tensor.reshape(b, m*n, h).transpose(0, 2, 1).reshape(b, h, m, n)
        return tensor
    
    def forward(self, input_tensor:np.ndarray) -> np.ndarray:
        self.is_convolutional = len(input_tensor.shape) == 4
        self.input = self.reformat(input_tensor)
        
        if self.testing_phase:
            self.mean = self.moving_mean
            self.var = self.moving_var
        else:
            self.mean = np.mean(self.input, axis=0)
            self.var = np.var(self.input, axis=0)
            
            if self.moving_mean is None or self.moving_var is None:
                self.moving_mean = self.mean
                self.moving_var = self.var
            else:
                self.moving_mean = self.alpha * self.moving_mean + (1 - self.alpha) * self.mean
                self.moving_var = self.alpha * self.moving_var + (1 - self.alpha) * self.var
        
        self.input_norm = (self.input - self.mean) / np.sqrt(self.var + self.epsilon)
        output = self.weights * self.input_norm + self.bias
        
        return self.reformat(output)
    
    def backward(self, error_tensor:np.ndarray) -> np.ndarray:
        error = self.reformat(error_tensor)
        
        self._gradient_bias = np.sum(error, axis=0)
        self._gradient_weights = np.sum(error * self.input_norm, axis=0)
        
        input_gradient = compute_bn_gradients(error, self.input, self.weights, self.mean, self.var)
        
        if self.optimizer:
            self.weights = self.optimizer.calculate_update(self.weights, self._gradient_weights)
            self.bias = self.optimizer.calculate_update(self.bias, self._gradient_bias)
        
        return self.reformat(input_gradient)