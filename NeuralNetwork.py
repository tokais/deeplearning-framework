from copy import deepcopy
import numpy as np
from Layers.Base import BaseLayer

class NeuralNetwork:
    def __init__(self, optimizer, weights_initializer, bias_initializer):
        self.optimizer = optimizer
        self.weights_initializer = weights_initializer
        self.bias_initializer = bias_initializer
        self.loss = []
        self.layers = []
        self.data_layer = None
        self.loss_layer = None
        self.label_tensor = None
        self._phase = 'train'
    
    @property
    def phase(self) -> str:
        return self._phase
    
    @phase.setter
    def phase(self, value:str):
        if value == 'train':
            for layer in self.layers:
                layer.testing_phase = False
        elif value == 'test':
            for layer in self.layers:
                layer.testing_phase = True
        else:
            raise ValueError("Invalid phase")
        self._phase = value
    
    def forward(self) -> float:
        input_tensor, label_tensor = self.data_layer.next()
        self.label_tensor = label_tensor
        regularization_loss = 0.
        for layer in self.layers:
            input_tensor = layer.forward(input_tensor)
            if layer.trainable and layer.optimizer.regularizer:
                regularization_loss += layer.optimizer.regularizer.norm(layer.weights)
        loss = self.loss_layer.forward(input_tensor, label_tensor) + regularization_loss
        return loss
    
    def backward(self):
        error_tensor = self.loss_layer.backward(self.label_tensor)
        for layer in reversed(self.layers):
            error_tensor = layer.backward(error_tensor)
    
    def append_layer(self, layer:BaseLayer):
        if layer.trainable:
            layer.optimizer = deepcopy(self.optimizer)
            layer.initialize(self.weights_initializer, self.bias_initializer)
        self.layers.append(layer)
    
    def train(self, iterations:int):
        self.phase = 'train'
        for i in range(iterations):
            loss = self.forward()
            self.loss.append(loss)
            self.backward()        
    
    def test(self, input_tensor:np.ndarray) -> np.ndarray:
        self.phase = 'test'
        for layer in self.layers:
            input_tensor = layer.forward(input_tensor)
        return input_tensor