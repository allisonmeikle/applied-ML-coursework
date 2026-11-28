# Linear and Logistic Regression on Medical Datasets

Assignment 1, COMP 551 (Applied Machine Learning), McGill University, Fall 2025

**Team:** Adelaide Row, Allison Meikle, Mohamed Abdelrahman

## Overview

This project implements linear and logistic regression from scratch and applies them to two benchmark medical datasets from the UCI Machine Learning Repository. It examines how the choice of optimizer, learning rate, batch size and preprocessing changes what these models learn, and where the models fall short.

## Datasets

- **Parkinson's Telemonitoring (regression):** biomedical voice measurements from patients with early-stage Parkinson's disease. The task is to predict the motor UPDRS score, which ranges from about 5 to 40.
- **Wisconsin Breast Cancer (classification):** features computed from digitized cell images. The task is to classify tumours as benign (357 samples) or malignant (212 samples).

**Preprocessing:** subject IDs were removed so the models could not use personal identifiers, the breast cancer diagnosis was encoded as a binary label, continuous features were z-score standardized, and 12 inconsistent entries were dropped from the Parkinson's data. Because the data is sensitive medical information, the report also discusses the need for clinical validation and for diverse, representative datasets.

## Methods

- **Linear regression** with an analytical (closed-form) solution and with gradient descent.
- **Logistic regression** trained with gradient descent and cross-entropy loss.
- **Optimization variants:** full-batch and mini-batch gradient descent with configurable batch size and learning rate, plus polynomial feature expansion and L2 regularization.

## Experiments and Results

| Experiment | Finding |
| --- | --- |
| Baseline models | Analytical linear regression reached a test MSE of 53.6 (RMSE 7.3) on Parkinson's. Given the 5 to 40 label range, that error is large, so the model is not expressive enough. Logistic regression reached a test loss of 0.161 against a training loss of 0.089 on breast cancer, a sign of mild overfitting. |
| Learned weights | Linear regression relied most on shimmer and jitter voice measures. Logistic regression relied most on tumour size and concavity features (radius, perimeter, area and concave points). |
| Training set size (20% to 80%, 10 repeats) | More data lowered test error and narrowed the confidence intervals, so results became more consistent. |
| Batch size (8 to 128 and full batch) | Mini-batch training converged faster than full-batch. Small batches oscillated on linear regression, and a batch size of 128 gave the best results on both datasets. |
| Learning rate (0.1, 0.01, 0.001) | 0.1 converged fastest and reached the lowest error. Smaller rates underfit within the fixed iteration budget. |
| Analytical vs. mini-batch SGD | Both reached nearly identical error (test MSE 53.6 vs. 54.0). The analytical solution was faster here, but SGD scales to datasets where a closed form is impractical. |
| Feature standardization | It did not matter for the closed-form solution, but was essential for gradient descent. Without it the learning rate had to drop by orders of magnitude and results were still worse (test MSE 58.2). |
| Polynomial features (up to degree 4) | They cut the Parkinson's test MSE from about 53.6 to 43.6, confirming that the linear model was too simple. |
| L2 regularization on logistic regression | It kept the weights from growing without bound and made convergence faster, but test cross-entropy rose as the penalty strengthened. On this dataset, regularization controlled the weights without improving test loss. |

## Key Takeaways

- Linear regression generalized reasonably on the Parkinson's data but was too simple to capture its structure, while logistic regression worked well on breast cancer.
- Preprocessing mattered as much as the model: standardization was the difference between stable and unstable gradient descent.
- Mini-batch SGD gave the best balance of convergence speed and stability.
- Feature weights give a first interpretation of which measurements drive a prediction.

## Running the Code

Set up a virtual environment and install the required libraries by running the following in your terminal:

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Task 1: Data cleaning

Click run all for `task_1.ipynb` to clean and save the datasets as CSV files.

### Task 2: Models

- Linear regression model: `linear_regression.py`
- Logistic regression model: `logistic_regression.py`
- Gradient descent: `gradient_descent.py`
- Mini-batch stochastic gradient descent: `mini_batch_sgd.py`

### Task 3: Experiments

Click run all for `task_3.ipynb` to look through the results for each of the performed experiments. The results are explained in more depth in the report.