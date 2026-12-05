# contains functions to help us visualize our results

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import KFold, cross_validate
import tqdm
from typing import Any
from itertools import product

from sklearn.linear_model import LogisticRegression
from src.models.cnn import CNN1D
from sklearn.ensemble import RandomForestClassifier
from src.models.lstm import LSTM
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from src.models.ensemble import EnsembleClassifier


def print_metrics(y : torch.Tensor, y_hat : torch.Tensor) -> None:
    """
    Shows confusion matrix and prints accuracy, precision, recall, and F1 scores.

    params
    ------
        y     : true labels
        y_hat : predicted labels
    """
    fig, ax = plt.subplots(figsize=(2,2))
    cm = confusion_matrix(y, y_hat)
    cm_disp = ConfusionMatrixDisplay(cm)
    cm_disp.plot(ax=ax)
    plt.show()

    print("accuracy: ", accuracy_score(y, y_hat))
    print("precision:", precision_score(y, y_hat))
    print("recall:   ", recall_score(y, y_hat))
    print("F1 score: ", f1_score(y, y_hat))
