from .Base import BaseLayer
import numpy as np


class Pooling(BaseLayer):
    def __init__(self, stride_shape, pooling_shape):
        super().__init__()
        if isinstance(stride_shape, int):
            self.stride = (stride_shape, stride_shape)
        else:
            self.stride = stride_shape
        self.pooling_shape = pooling_shape
        self.input_shape = None
        self.max_indices = None
    
    def forward(self, input_tensor:np.ndarray) -> np.ndarray:
        batch_size, channels, y, x = input_tensor.shape
        self.input_shape = input_tensor.shape
        y_out = 1 + (y - self.pooling_shape[0]) // self.stride[0]
        x_out = 1 + (x - self.pooling_shape[1]) // self.stride[1]
        output = np.zeros((batch_size, channels, y_out, x_out))
        self.max_indices = np.zeros(output.shape, dtype=np.int32)
        for b in range(batch_size):
            for k in range(channels):
                for i in range(y_out):
                    for j in range(x_out):
                        y_start = i * self.stride[0]
                        x_start = j * self.stride[1]
                        flattened_window = input_tensor[b, k, y_start:y_start + self.pooling_shape[0], x_start:x_start + self.pooling_shape[1]].flatten()
                        flattened_index = np.argmax(flattened_window)
                        self.max_indices[b, k, i, j] = flattened_index
                        output[b, k, i, j] = flattened_window[flattened_index]
        return output
    
    def backward(self, error_tensor:np.ndarray) -> np.ndarray:
        batch_size, channels, _, __ = self.input_shape
        _, __, y_out, x_out = error_tensor.shape
        prev_error_tensor = np.zeros(self.input_shape)
        for b in range(batch_size):
            for k in range(channels):
                for i in range(y_out):
                    for j in range(x_out):
                        y_start = i * self.stride[0]
                        x_start = j * self.stride[1]
                        flattened_index = self.max_indices[b, k, i, j]
                        y_offset = flattened_index // self.pooling_shape[1]
                        x_offset = flattened_index % self.pooling_shape[1]
                        prev_error_tensor[b, k, y_start + y_offset, x_start + x_offset] += error_tensor[b, k, i, j]
        return prev_error_tensor