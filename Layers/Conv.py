from .Base import BaseLayer
from .Initializers import BaseInitializer
from ..Optimization.Optimizers import BaseOptimizer
import numpy as np
from scipy.signal import correlate, correlate2d, convolve, convolve2d
from copy import deepcopy


class Conv(BaseLayer):
    def __init__(self, stride_shape:tuple, convolution_shape:tuple, num_kernels:int):
        super().__init__()
        self.trainable = True
        self.num_kernels = num_kernels
        
        if isinstance(stride_shape, int):
            self.stride_shape = (stride_shape,)
        else:
            self.stride_shape = stride_shape
        
        self.convolution_shape = convolution_shape
        self.input_channels = convolution_shape[0]
        self.kernel_shape = convolution_shape[1:]
        
        self.weights = np.random.uniform(0, 1, (num_kernels, *convolution_shape))
        self.bias = np.random.uniform(0, 1, num_kernels)
        
        self._gradient_weights = np.zeros_like(self.weights)
        self._gradient_bias = np.zeros_like(self.bias)
        self._optimizer_weights = None
        self._optimizer_bias = None
        
        self.input_tensor = None
        self.input_shape = None
    
    @property
    def gradient_weights(self) -> np.ndarray:
        return self._gradient_weights
    
    @property
    def gradient_bias(self) -> np.ndarray:
        return self._gradient_bias
    
    @property
    def optimizer(self) -> BaseOptimizer:
        return self._optimizer_weights
    
    @optimizer.setter
    def optimizer(self, value:BaseOptimizer):
        self._optimizer_weights = value
        self._optimizer_bias = deepcopy(value)
    
    def initialize(self, weights_initializer:BaseInitializer, bias_initializer:BaseInitializer):
        fan_in = np.prod(self.convolution_shape)
        fan_out = self.num_kernels * np.prod(self.kernel_shape)
        self.weights = weights_initializer.initialize(self.weights.shape, fan_in, fan_out)
        self.bias = bias_initializer.initialize(self.bias.shape, fan_in, fan_out)
    
    def forward(self, input_tensor:np.ndarray) -> np.ndarray:
        self.input_tensor = input_tensor
        self.input_shape = input_tensor.shape
        
        if len(self.convolution_shape) == 2:
            return self.forward_1d(input_tensor)
        else:
            return self.forward_2d(input_tensor)
    
    def forward_1d(self, input_tensor:np.ndarray) -> np.ndarray:
        batch_size, num_channels, y = input_tensor.shape
        stride = self.stride_shape[0]
        output_length = (y + self.kernel_shape[0] - 1) // stride
        output = np.zeros((batch_size, self.num_kernels, output_length))
        for b in range(batch_size):
            for k in range(self.num_kernels):
                for c in range(num_channels):
                    corr = correlate(input_tensor[b, c], self.weights[k, c], mode='same')
                    output[b, k] += corr[::stride]
                output[b, k] += self.bias[k]
        return output
    
    def forward_2d(self, input_tensor:np.ndarray) -> np.ndarray:
        batch_size, num_channels, y, x = input_tensor.shape
        stride_y, stride_x = self.stride_shape
        output_y = int(np.ceil(y / stride_y))
        output_x = int(np.ceil(x / stride_x))
        output = np.zeros((batch_size, self.num_kernels, output_y, output_x))
        for b in range(batch_size):
            for k in range(self.num_kernels):
                for c in range(num_channels):
                    corr = correlate2d(input_tensor[b, c], self.weights[k, c], mode='same')
                    output[b, k] += corr[::stride_y, ::stride_x]
                output[b, k] += self.bias[k]
        return output
    
    def backward(self, error_tensor:np.ndarray) -> np.ndarray:
        self._gradient_weights.fill(0)
        self._gradient_bias = np.sum(error_tensor, axis=(0,) + tuple(range(2, error_tensor.ndim)))
        
        if len(self.convolution_shape) == 2:
            input_gradient = self.backward_1d(error_tensor)
        else:
            input_gradient = self.backward_2d(error_tensor)
        
        if self._optimizer_weights:
            self.weights = self._optimizer_weights.calculate_update(self.weights, self._gradient_weights)
        if self._optimizer_bias:
            self.bias = self._optimizer_bias.calculate_update(self.bias, self._gradient_bias)
        
        return input_gradient
    
    def backward_1d(self, error_tensor:np.ndarray) -> np.ndarray:
        input = self.input_tensor
        batch_size, num_channels, _ = input.shape
        stride = self.stride_shape[0]
        self._gradient_bias = np.sum(error_tensor, axis=(0, 2))
        self._gradient_weights.fill(0)
        upsampled_error = np.zeros((error_tensor.shape[2] - 1) * stride + 1)
        input_gradient = np.zeros_like(input)
        for b in range(batch_size):
            for k in range(self.num_kernels):
                for c in range(num_channels):
                    upsampled_error[::stride] = error_tensor[b, k]
                    self._gradient_weights[k, c] += correlate(input[b, c], upsampled_error, mode='same')
                    input_gradient[b, c] += convolve(upsampled_error, self.weights[k, c], mode='full')
        return input_gradient
    
    def backward_2d(self, error_tensor:np.ndarray) -> np.ndarray:
        input = self.input_tensor
        batch_size, num_channels, _, __ = input.shape
        stride_y, stride_x = self.stride_shape
        self._gradient_bias = np.sum(error_tensor, axis=(0, 2, 3))
        self._gradient_weights.fill(0)
        up_height = (error_tensor.shape[2] - 1) * stride_y + 1
        up_width = (error_tensor.shape[3] - 1) * stride_x + 1
        input_gradient = np.zeros_like(input)
        for b in range(batch_size):
            for k in range(self.num_kernels):
                upsampled_error = np.zeros((up_height, up_width))
                upsampled_error[::stride_y, ::stride_x] = error_tensor[b, k]
                for c in range(num_channels):
                    corr = correlate2d(input[b, c], upsampled_error, mode='same')
                    self._gradient_weights[k, c] += corr[:self._gradient_weights.shape[2], :self._gradient_weights.shape[3]]
                    input_gradient[b, c] += convolve2d(upsampled_error, self.weights[k, c], mode='full')
        return input_gradient