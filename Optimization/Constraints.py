import numpy as np
from abc import ABC, abstractmethod


class BaseRegularizer(ABC):
    def __init__(self, alpha:float):
        super().__init__()
        self.alpha = alpha
    
    @abstractmethod
    def calculate_gradient(self, weights:np.ndarray) -> np.ndarray:
        pass
    
    @abstractmethod
    def norm(self, weights:np.ndarray) -> float:
        pass



class L2_Regularizer(BaseRegularizer):
    def __init__(self, alpha:float):
        super().__init__(alpha)
    
    def calculate_gradient(self, weights:np.ndarray) -> np.ndarray:
        return self.alpha * weights
    
    def norm(self, weights:np.ndarray) -> float:
        return self.alpha * np.linalg.norm(weights)**2



class L1_Regularizer(BaseRegularizer):
    def __init__(self, alpha:float):
        super().__init__(alpha)
    
    def calculate_gradient(self, weights:np.ndarray) -> np.ndarray:
        return self.alpha * np.sign(weights)
    
    def norm(self, weights:np.ndarray) -> float:
        return self.alpha * np.sum(np.abs(weights))


