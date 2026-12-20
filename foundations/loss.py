import numpy as np
from numpy.typing import NDArray

class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        n = y_true.size
        floored = np.maximum(y_pred, 1e-7)
        ceilinged = np.minimum(y_pred, 1 - 1e-7)
        first_terms = y_true * np.log(floored)
        second_terms = (1 - y_true) * np.log(1 - ceilinged)
        summation = np.sum(first_terms + second_terms)
        return np.round(summation / -n, 4) + 0.0

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        n = y_true.shape[0]
        floored = np.maximum(y_pred, 1e-7)
        terms = y_true * np.log(floored)
        summation = np.sum(terms)
        return np.round(summation / -n, 4) + 0.0
