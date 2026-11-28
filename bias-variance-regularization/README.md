# Bias-Variance Tradeoff and Regularization

## Overview

This project uses linear regression with Gaussian basis functions to study underfitting, overfitting and regularization on synthetic data, where the true function is known. That makes it possible to measure bias and variance directly, choose regularization strength with cross-validation, and check the choice against a bias-variance decomposition. It ends with a visual look at how L1 and L2 penalties reshape the loss surface and the path of gradient descent.

## Data

Data was generated from a non-linear target function with Gaussian noise (mean 0, variance 1):

`y = ln(x + 1) * cos(x) + sin(2x) + noise`, with `x` sampled uniformly from [0, 10].

## Methods

- **Model:** linear regression on a Gaussian basis expansion with D basis functions of width 1, evenly spaced over the input range. D = 0 is a bias-only model.
- **Linear regression class:** supports a closed-form solution (pseudo-inverse, or the ridge solution when L2 is used) and gradient descent.
- **Gradient descent class:** implements L1 and L2 penalty gradients, leaves the bias term unregularized, and can record the full weight trajectory for plotting.

## Experiments and Results

**Task 1: model complexity.** I fit models with D from 0 to 45 and compared training and validation sum of squared error on a 50/50 split. Validation error was lowest at **D = 10**. For small D the model underfit (high bias, low variance). For D of about 25 and above, the training error kept falling while validation error exploded into the millions, a clear case of overfitting.

**Task 2: bias and variance.** For each D, I resampled the data ten times and plotted all ten fits against their average and the true function. As D grows, the individual fits spread out (variance rises), while the average fit approaches the true function (bias falls). Average test error was erratic once D passed about 25 because some fits were very poor.

**Task 3: regularization with cross-validation.** With D = 45, I added L1 (Lasso) and L2 (Ridge) penalties and ran 10-fold cross-validation over ten log-spaced values of lambda from 0.001 to 10. I then repeated the experiment on 50 resampled datasets and computed bias squared, variance and noise at each lambda.

| Method | Best lambda (cross-validation) | Best lambda (bias-variance) | Bias squared | Variance | Total error |
| --- | --- | --- | --- | --- | --- |
| Ridge | about 0.06 | about 0.17 | 0.56 | 0.46 | 2.03 |
| Lasso | about 0.02 | about 0.06 | 0.60 | 0.55 | 2.15 |

Moderate regularization gave the best balance: variance falls as lambda grows while bias rises, producing a U-shaped error curve. Ridge achieved slightly lower total error.

**Task 4: loss surface and optimization.** On a simple linear dataset (30 points, `y = -3x + 8` plus noise), I plotted loss contours and the gradient descent path for a range of lambda values.
- **L1** turns the contours into a diamond shape with sharp corners at zero. The penalty pulls every weight toward zero with constant force, so some weights reach exactly zero, which gives sparse solutions.
- **L2** produces smooth, circular contours that shrink weights gradually without making them exactly zero.

**Extension: sigmoid basis functions.** I repeated the model selection experiment with sigmoid instead of Gaussian bases. The best validation error was lower (66.2 at D = 5, against 77.0 at D = 10 for Gaussians), and validation error at large D grew far more slowly (hundreds rather than millions).

## Key Takeaways

- Model complexity trades bias for variance, and validation error identifies the sweet spot (D = 10 here).
- Regularization lets a very flexible model (D = 45) generalize by trading a little bias for much lower variance.
- Cross-validation and the bias-variance decomposition agree on the general range of lambda, though not on the exact value.
- L1 and L2 behave differently for a geometric reason that the loss contour plots make visible.

## Files

- `linear_regression.py` and `gradient_descent.py`: the model and optimizer, including the regularization code
- `task_1.ipynb` to `task_4.ipynb`: one notebook per task
- `task_extra.ipynb`: the sigmoid basis extension
