# contains functions to help us visualize our results

import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay


def print_metrics(y : torch.Tensor, y_hat : torch.Tensor) -> None:
    """
    Prints accuracy, precision, recall, and F1 scores.

    params
    ------
        y     : true labels
        y_hat : predicted labels
    """
    print("accuracy: ", accuracy_score(y, y_hat))
    print("precision:", precision_score(y, y_hat))
    print("recall:   ", recall_score(y, y_hat))
    print("F1 score: ", f1_score(y, y_hat))
