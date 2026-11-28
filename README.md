# Project Overview

This repository collects the projects from my graduate-level Applied Machine Learning course at McGill University. Together they cover the main themes of the course: implementing models from scratch, understanding how optimization and regularization shape what a model learns, and fine-tuning pretrained models on real datasets.

The work moves from classical models to deep learning and NLP. It starts with linear models and the bias-variance tradeoff, applies regression to medical data, compares MLPs and CNNs on image classification, and ends with a comparison of an LSTM and a fine-tuned BERT model on scientific text. Every project includes the code, the experiment notebooks and the written report, and each folder has its own README with the methods, results and my contributions.

All projects were completed in a team of three.

## Projects

| Project | Focus | Highlights |
| --- | --- | --- |
| [LSTM vs. fine-tuned BERT](./nlp-bert-vs-lstm) | NLP, text classification | BERT reaches 94.1% / 86.4% accuracy on the 7- and 34-class labels, and attention analysis explains its errors |
| [MLPs and CNNs on Fashion-MNIST](./fashion-mnist-mlp-cnn) | Deep learning, computer vision | MLP built from scratch in NumPy, CNN in PyTorch, about 92% test accuracy |
| [Regression on medical datasets](./regression-medical-datasets) | Linear and logistic regression | Parkinson's and breast cancer data, analytical vs. gradient descent solutions |
| [Bias-variance and regularization](./bias-variance-regularization) | Model selection, regularization | Gaussian basis regression, L1 and L2 with cross-validation, loss surface visualization |

## Tools

Python, NumPy, PyTorch, scikit-learn, HuggingFace Transformers, pandas, Matplotlib

## Notes

Datasets are not included in this repository. They are available from the original sources: Fashion-MNIST, WOS-11967 and the UCI Machine Learning Repository.
