import numpy as np
from .Base import BaseLayer


class TanH(BaseLayer):
    def __init__(self):
        super().__init__()
        self._activations = None
    
    @property
    def activations(self) -> np.ndarray:
        return self._activations
    
    @activations.setter
    def activations(self, value:np.ndarray):
        self._activations = value
    
    def forward(self, input_tensor:np.ndarray) -> np.ndarray:
        activations = np.tanh(input_tensor)
        self.activations = activations.copy()
        return activations
    
    def backward(self, error_tensor:np.ndarray) -> np.ndarray:
        return (1. - self.activations**2) * error_tensor