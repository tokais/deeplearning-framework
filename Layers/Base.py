from abc import ABC, abstractmethod
import numpy as np

class BaseLayer(ABC):
    def __init__(self):
        self.trainable = False
        self.weights = None
        self.testing_phase = False
    
    @abstractmethod
    def forward(self, input_tensor:np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def backward(self, error_tensor:np.ndarray) -> np.ndarray:
        pass
