from .Base import BaseLayer
import numpy as np

class Flatten(BaseLayer):
    def __init__(self):
        super().__init__()
        self.input_shape = None
    
    def forward(self, input_tensor:np.ndarray) -> np.ndarray:
        self.input_shape = input_tensor.shape
        return input_tensor.reshape(self.input_shape[0], -1)
    
    def backward(self, error_tensor:np.ndarray) -> np.ndarray:
        return error_tensor.reshape(self.input_shape)