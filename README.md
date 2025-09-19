# Deep Learning Framework

This repository contains a custom, layer-based deep learning framework implemented in Python. The framework is designed to provide modular and extensible components for building, training, and evaluating neural networks from scratch. It was originally implemented as an exercise accompanying the course Deep Learning at Friedrich-Alexander-Universität Erlangen-Nürnberg.

## Features

- **Optimization**: Includes various optimization algorithms and regularization techniques (such as L1 and L2 regularizers).
- **Layer Abstractions**: Modular layer classes for constructing neural network architectures.
- **Loss Functions**: Common loss functions for supervised learning tasks.

## Directory Structure

```
deeplearning-framework/
│
├── Optimization/
│   └── Constraints.py              # L2 and L1 regularization
│   └── Loss.py                     # Cross-Entropy-Loss
│   └── Optimizers.py               # SGD (with and without momentum) and Adam optimizer
│
└── Layers/
│   └── Base.py                     # Base layer
│   └── BatchNormalization.py       # Batch normalization layer
│   └── Conv.py                     # Convolutional layer for 1d and 2d input data
│   └── Dropout.py                  # Inverted dropout layer
│   └── Flatten.py                  # Flatten layer
│   └── FullyConnected.py           # Fully connected layer
│   └── Helpers.py                  # Helper function
│   └── Initializers.py             # Constant, Uniform, Xavier and He initializer
│   └── Pooling.py                  # Pooling layer
│   └── ReLU.py                     # ReLU layer
│   └── RNN.py                      # Elman cell
│   └── Sigmoid.py                  # Sigmoid layer
│   └── SoftMax.py                  # Softmax layer
│   └── TanH.py                     # TanH layer
│
└── NeuralNetwork.py                # Neural network class for training and testing
```

## License

This project is licensed under the MIT License.