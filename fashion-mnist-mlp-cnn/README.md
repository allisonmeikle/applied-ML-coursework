# MLPs and CNNs on Fashion-MNIST

## Overview

This project studies how architecture and data-processing choices affect image classification on Fashion-MNIST. I implemented a multilayer perceptron (MLP) from scratch in NumPy and a convolutional neural network (CNN) in PyTorch, ran a series of controlled experiments on both, and compared them against a pretrained ResNet18 using transfer learning.

## Dataset

Fashion-MNIST contains 60,000 training and 10,000 test images of 28x28 grayscale clothing items across 10 balanced classes (6,000 training and 1,000 test examples per class). I computed the mean and standard deviation of the raw training data, normalized to zero mean and unit variance, and split off a validation set from the training data.

## Methods

**MLP (NumPy, from scratch).**
- Configurable depth, width and activation function (sigmoid, tanh, ReLU, leaky ReLU).
- Softmax output with cross-entropy loss, backpropagation and mini-batch gradient descent.
- He initialization for ReLU variants and Xavier initialization for tanh and sigmoid.
- Optional L1 and L2 regularization.

**CNN (PyTorch).** Two convolutional layers, each followed by ReLU and 2x2 max pooling, then a 256-unit fully connected layer and a 10-way output. The number of filters, kernel size, stride and padding are configurable. Trained with SGD and momentum 0.9.

## Experiments and Results

**MLP experiments**

| Experiment | Finding |
| --- | --- |
| Depth (0, 1 and 2 hidden layers) | A linear model reached only 0.776 test accuracy. One hidden layer reached 0.873, and two layers did slightly worse (0.858), suggesting mild overfitting. |
| Activation function (2-layer MLP) | Tanh performed best (0.867), ahead of ReLU (0.855) and leaky ReLU (0.854). Tanh is zero-centered, like the normalized inputs. |
| Regularization (L1 and L2, lambda = 0.0001) | All variants performed within about 0.3 points of each other, and the unregularized model scored highest. |
| Input scaling | On unnormalized data, the original learning rate made training numerically unstable and accuracy fell to chance (10%). With a much smaller learning rate it reached 0.783, compared with 0.855 on normalized data. Scaling by 255 gave 0.853. |
| Data augmentation | Horizontal flips, small rotations and brightness and contrast shifts doubled the training set. Training accuracy dropped slightly while test accuracy rose, so generalization improved. |

**CNN experiments**
- **Learning rate:** a sweep showed 0.01 gave the lowest validation loss and highest validation accuracy.
- **Architecture:** a sweep over filter counts, kernel size and padding selected 64 and 128 filters with 3x3 kernels. Larger 5x5 kernels did not help, and the smallest network underfit.
- **Final comparison:** all CNN variants clearly beat the best MLP (about 86%).

| Model | Test accuracy | Training time |
| --- | --- | --- |
| MLP (augmented) | 0.862 | 68 s |
| CNN, 28x28 | 0.917 | 436 s |
| CNN, 128x128 upsampled | 0.919 | 613 s |
| CNN, augmented | 0.920 | 1,049 s |

- **Upsampling to 128x128** added a lot of compute without adding information, and gave almost no accuracy gain.
- **Training curves** showed mild overfitting after epoch 6 to 8 for the plain CNN. Augmentation kept the training and test curves closer together for longer.
- **Transfer learning:** a ResNet18 with frozen convolutional layers and a new 256-unit head reached only 0.748 test accuracy and took the longest to train, so on this grayscale dataset it did not beat the simpler task-specific models.

## Key Takeaways

- Convolutions exploit spatial structure that MLPs ignore, which is worth about 6 points of accuracy here.
- Input normalization is not optional. It decided whether the MLP trained at all.
- Augmentation and regularization trade extra compute for a small gain in generalization.
- A pretrained model with frozen layers is not automatically better than a small model trained for the task.

## My Contributions

- Data preprocessing and exploratory analysis.
- CNN learning rate and hyperparameter tuning, the MLP vs. CNN comparison, and the CNN training-curve analysis (experiments 6, 7 and 9), including the corresponding report sections.
- The discussion and conclusion of the report.

## Files

- `mlp.py`: the from-scratch MLP
- `cnn.py`: the CNN model
- `task1.ipynb`: data loading, normalization, splits and augmentation
