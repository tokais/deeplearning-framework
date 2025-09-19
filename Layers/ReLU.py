from .Base import *
import numpy as np


class ReLU(BaseLayer):
    def __init__(self):
        super().__init__()
        self.input = None
        
    def forward(self, input_tensor:np.ndarray) -> np.ndarray:
        self.input = input_tensor.copy()
        return np.maximum(input_tensor, np.zeros(input_tensor.shape))
    
    def backward(self, error_tensor:np.ndarray) -> np.ndarray:
        error_tensor[self.input <= 0] = 0
        return error_tensor