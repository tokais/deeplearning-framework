import numpy as np
from .Base import BaseLayer


class Dropout(BaseLayer):
    def __init__(self, probability:float):
        super().__init__()
        self.probability = probability
        self.mask = None
    
    def forward(self, input_tensor:np.ndarray) -> np.ndarray:
        if self.testing_phase:
            return input_tensor
        self.mask = np.random.rand(*input_tensor.shape) < self.probability
        return input_tensor * self.mask / self.probability
    
    def backward(self, error_tensor:np.ndarray) -> np.ndarray:
        if self.testing_phase:
            return error_tensor
        return error_tensor * self.mask / self.probability
