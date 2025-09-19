import numpy as np


class CrossEntropyLoss:
    def __init__(self):
        self.prediction = None
        self._eps = np.finfo(float).eps
    
    def forward(self, prediction_tensor:np.ndarray, label_tensor:np.ndarray) -> float:
        self.prediction = prediction_tensor.copy()
        return np.sum(-np.log(prediction_tensor[label_tensor == 1] + self._eps))
    
    def backward(self, label_tensor:np.ndarray) -> np.ndarray:
        return -label_tensor / (self.prediction + self._eps)