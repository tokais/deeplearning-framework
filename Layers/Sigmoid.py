import numpy as np
from .Base import BaseLayer



class Sigmoid(BaseLayer):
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
        activations = 1. / (1 + np.exp(-input_tensor))
        self.activations = activations.copy()
        return activations
    
    def backward(self, error_tensor:np.ndarray) -> np.ndarray:
        return self.activations * (1-self.activations) * error_tensor