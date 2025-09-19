import numpy as np
from abc import ABC, abstractmethod


class BaseInitializer(ABC):
    def __init__(self):
        pass
    
    @abstractmethod
    def initialize(self, weights_shape:tuple, fan_in:int, fan_out:int) -> np.ndarray:
        pass


class Constant(BaseInitializer):
    def __init__(self, initialization_value:float=0.1):
        super().__init__()
        self.initialization_value = initialization_value
    
    def initialize(self, weights_shape:tuple, fan_in:int, fan_out:int) -> np.ndarray:
        return np.ones(weights_shape) * self.initialization_value


class UniformRandom(BaseInitializer):
    def __init__(self):
        super().__init__()
    
    def initialize(self, weights_shape:tuple, fan_in:int, fan_out:int) -> np.ndarray:
        return np.random.uniform(0, 1, weights_shape)


class Xavier(BaseInitializer):
    def __init__(self):
        super().__init__()
    
    def initialize(self, weights_shape:tuple, fan_in:int, fan_out:int) -> np.ndarray:
        std = np.sqrt(2. / (fan_in + fan_out))
        return np.random.normal(0, std, weights_shape)


class He(BaseInitializer):
    def __init__(self):
        super().__init__()
    
    def initialize(self, weights_shape:tuple, fan_in:int, fan_out:int) -> np.ndarray:
        std = np.sqrt(2. / fan_in)
        return np.random.normal(0, std, weights_shape)