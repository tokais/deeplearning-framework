from .Base import *
import numpy as np


class SoftMax(BaseLayer):
    def __init__(self):
        super().__init__()
        self.prediction = None
    
    def forward(self, input_tensor:np.ndarray) -> np.ndarray:
        input_shifted = input_tensor - np.amax(input_tensor)
        input_exp = np.exp(input_shifted)
        denominators = np.sum(input_exp, axis=1)
        y = input_exp / denominators[:, None]
        self.prediction = y.copy()
        return y
        
    def backward(self, error_tensor:np.ndarray) -> np.ndarray:
        y = self.prediction
        sum = np.sum(error_tensor * y, axis=1)
        return y * (error_tensor - sum[:, None])