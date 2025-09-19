import numpy as np
from .FullyConnected import FullyConnected
from .TanH import TanH
from .Sigmoid import Sigmoid
from ..Optimization.Optimizers import BaseOptimizer
from .Initializers import BaseInitializer
from copy import deepcopy



class RNN:
    def __init__(self, input_size:int, hidden_size:int, output_size:int):
        self.trainable = True
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.hidden_state = np.zeros(hidden_size)
        self._memorize = False
        self.linear_input = FullyConnected(input_size+hidden_size, hidden_size)
        self.inputs_linear_input = []
        self.tanh = TanH()
        self.tanh_activations = []
        self.linear_output = FullyConnected(hidden_size, output_size)
        self.sigmoid = Sigmoid()
        self.sigmoid_activations = []
        self._optimizer = None
    
    @property
    def memorize(self) -> bool:
        return self._memorize
    
    @memorize.setter
    def memorize(self, value:bool):
        self._memorize = value
    
    @property
    def gradient_weights(self) -> np.ndarray:
        return self.linear_input.gradient_weights
    
    @property
    def weights(self) -> np.ndarray:
        return self.linear_input.weights
    
    @weights.setter
    def weights(self, value:np.ndarray):
        self.linear_input.weights = value
    
    @property
    def optimizer(self) -> BaseOptimizer:
        return self._optimizer
    
    @optimizer.setter
    def optimizer(self, value:BaseOptimizer):
        self._optimizer = value
        self.linear_input.optimizer = deepcopy(value)
        self.linear_output.optimizer = deepcopy(value)
    
    def initialize(self, weights_initializer:BaseInitializer, bias_initializer:BaseInitializer):
        self.linear_input.initialize(weights_initializer, bias_initializer)
        self.linear_output.initialize(weights_initializer, bias_initializer)
    
    def forward(self, input_tensor:np.ndarray) -> np.ndarray:
        time_steps = input_tensor.shape[0]
        output = np.zeros((time_steps, self.output_size))
        self.inputs_linear_input = []
        self.tanh_activations = []
        self.sigmoid_activations = []
        
        if not self.memorize:
            self.hidden_state = np.zeros(self.hidden_size)
        
        for t in range(time_steps):
            # put input vector together
            combined_input = np.concatenate([input_tensor[t], self.hidden_state])
            self.inputs_linear_input.append(combined_input.copy())
            
            # calculate next hidden state
            pre_tanh = self.linear_input.forward(combined_input[np.newaxis, :])
            h_t = self.tanh.forward(pre_tanh).flatten()
            self.hidden_state = h_t
            self.tanh_activations.append(h_t.copy())
            
            # calculate current output
            pre_sigmoid = self.linear_output.forward(h_t[np.newaxis, :])
            y_t = self.sigmoid.forward(pre_sigmoid).flatten()
            self.sigmoid_activations.append(y_t.copy())
            output[t] = y_t
        
        return output
    
    def backward(self, error_tensor:np.ndarray) -> np.ndarray:
        time_steps = error_tensor.shape[0]
        input_gradient = np.zeros((time_steps, self.input_size))
        next_hidden_gradient = np.zeros(self.hidden_size)
        
        # accumulate gradients over time steps
        linear_input_gradient_weights = np.zeros_like(self.linear_input.weights)
        linear_output_gradient_weights = np.zeros_like(self.linear_output.weights)
        
        for t in reversed(range(time_steps)):
            # gradient of sigmoid layer
            self.sigmoid.activations = self.sigmoid_activations[t]
            sigma_gradient = self.sigmoid.backward(error_tensor[t])
            
            # gradient of linear output layer
            h_t = self.tanh_activations[t]
            h_t = np.concatenate([h_t, [1]])[np.newaxis, :]
            self.linear_output.input = h_t
            linear_output_gradient = self.linear_output.backward(
                sigma_gradient.reshape(1, -1), 
                update_weights=False
            ).flatten()
            hidden_gradient = linear_output_gradient + next_hidden_gradient
            linear_output_gradient_weights += self.linear_output.gradient_weights
            
            # gradient of tanh layer
            self.tanh.activations = self.tanh_activations[t]
            tanh_gradient = self.tanh.backward(hidden_gradient)
            
            # gradient of linear input layer
            combined_input = self.inputs_linear_input[t]
            combined_input = np.concatenate([combined_input, [1]])[np.newaxis, :]
            self.linear_input.input = combined_input
            linear_input_gradient = self.linear_input.backward(
                tanh_gradient.reshape(1, -1), 
                update_weights=False
            ).flatten()
            linear_input_gradient_weights += self.linear_input.gradient_weights
            
            input_gradient[t] = linear_input_gradient[:self.input_size]
            next_hidden_gradient = linear_input_gradient[self.input_size:]
        
        # set accumulated gradients in linear layers to update weights
        self.linear_input.gradient_weights = linear_input_gradient_weights
        self.linear_output.gradient_weights = linear_output_gradient_weights
        
        self.linear_input.weights = self.linear_input.calculate_update(
            self.linear_input.weights, linear_input_gradient_weights
        )
        
        self.linear_output.weights = self.linear_output.calculate_update(
            self.linear_output.weights, linear_output_gradient_weights
        )
        
        return input_gradient