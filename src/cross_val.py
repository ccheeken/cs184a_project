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


def sweep(
        model_factory : function,
        X             : torch.Tensor,
        y             : torch.Tensor,
        hyperparams   : list | np.ndarray,
        k             : int=5) -> tuple[np.ndarray]:
    """
    Fit a classifier for each value in values and return train/test accuracy, precision, recall, and F1 score.

    params
    ------
        model_factory : function that takes a hyperparameter value (element from values) returns a classifier (Logistic)
        X             : training feature matrix; shape (n, d)
        y             : training label array; shape (n,)
        hyperparams   : a list of hyperparameter values to try
        k             : number of folds for cross validation

    returns
    ------
        acc_tr,  acc_te  : array of shape (len(values),) with training (tr) / test (te) accuracy rates.
        prec_tr, prec_te : array of shape (len(values),) with training (tr) / test (te) precision rates.
        rec_tr,  rec_te  : array of shape (len(values),) with training (tr) / test (te) recall rates.
        f1_tr,   f1_te   : array of shape (len(values),) with training (tr) / test (te) f1 score rates.
    
    examples
    ------
        acc_tr, acc_te, prec_tr, prec_te, rec_tr, rec_te, f1_tr, f1_te = compute_errors(lambda x : SVC(kernel=x), X_tr, y_tr, X_te, y_te, ["linear", "poly", "rbf"])
            or...
        metrics = compute_errors(lambda x : LSTM(lstm_layers=x), X_tr, y_tr, X_te, y_te, [1,3,5,10])
    """
    n = len(hyperparams)
    kfold = KFold(k)

    # # initialize return values
    # # tp/fp/tn/fn for training and test
    # tp_tr = np.zeros(n)
    # tp_te = np.zeros(n)
    # fp_tr = np.zeros(n)
    # fp_te = np.zeros(n)
    # tn_tr = np.zeros(n)
    # tn_te = np.zeros(n)
    # fn_tr = np.zeros(n)
    # fn_te = np.zeros(n)

    # accuracy
    acc_tr  = np.zeros(n)
    acc_te  = np.zeros(n)
    # precision
    prec_tr = np.zeros(n)
    prec_te = np.zeros(n)
    # recall
    rec_tr  = np.zeros(n)
    rec_te  = np.zeros(n)
    # f1 score
    f1_tr   = np.zeros(n)
    f1_te   = np.zeros(n)


    # find the train / test errors for each values
    for i in tqdm.tqdm(range(n)):
        # kfold cross validation
        for i_tr, i_te in kfold.split(X,y):
            X_tr = X[i_tr]
            y_tr = y[i_tr]
            X_te = X[i_te]
            y_te = y[i_te]

            # train classifier
            hp = hyperparams[i]
            model = model_factory(hp)
            model.fit(X_tr, y_tr)

            # predict
            yh_tr = model.predict(X_tr)
            yh_te = model.predict(X_te)

            # record metrics
            # tp_tr[i] += np.count_nonzero((y_tr == 1) & (yh_tr == 1))
            # tp_te[i] += np.count_nonzero((y_te == 1) & (yh_te == 1))
            # fp_tr[i] += np.count_nonzero((y_tr == 0) & (yh_tr == 1))
            # fp_te[i] += np.count_nonzero((y_te == 0) & (yh_te == 1))
            # tn_tr[i] += np.count_nonzero((y_tr == 0) & (yh_tr == 0))
            # tn_te[i] += np.count_nonzero((y_te == 0) & (yh_te == 0))
            # fn_tr[i] += np.count_nonzero((y_tr == 1) & (yh_tr == 0))
            # fn_te[i] += np.count_nonzero((y_te == 1) & (yh_te == 0))

            acc_tr[i]  += accuracy_score(y_tr, yh_tr)
            acc_te[i]  += accuracy_score(y_te, yh_te)
            prec_tr[i] += precision_score(y_tr, yh_tr, zero_division=0)
            prec_te[i] += precision_score(y_te, yh_te, zero_division=0)
            rec_tr[i]  += recall_score(y_tr, yh_tr, zero_division=0)
            rec_te[i]  += recall_score(y_te, yh_te, zero_division=0)
            f1_tr[i]   += f1_score(y_tr, yh_tr, zero_division=0)
            f1_te[i]   += f1_score(y_te, yh_te, zero_division=0)

    # average the sums
    acc_tr  /= k
    acc_te  /= k
    prec_tr /= k
    prec_te /= k
    rec_tr  /= k
    rec_te  /= k
    f1_tr   /= k
    f1_te   /= k

    # # accuracy = (tp + tn) / (tp + tn + fp + fn)
    # acc_tr = (tp_tr + tn_tr) / (tp_tr + tn_tr + fp_tr + fn_tr)
    # acc_te = (tp_te + tn_te) / (tp_te + tn_te + fp_te + fn_te)
    # # precision = tp / (tp + fp)
    # prec_tr = tp_tr / (tp_tr + fp_tr)
    # prec_te = tp_te / (tp_te + fp_te)
    # # recall = tp / (tp + fn)
    # rec_tr = tp_tr / (tp_tr + fn_tr)
    # rec_te = tp_te / (tp_te + fn_te)
    # # f1 score = 2 * precision * recall / (precision + recall) = 2 * tp / (2 * tp + fp + fn)
    # f1_tr = 2 * prec_tr * rec_tr / (prec_tr + rec_tr)
    # f1_te = 2 * prec_te * rec_te / (prec_te + rec_te)

    return acc_tr, acc_te, prec_tr, prec_te, rec_tr, rec_te, f1_tr, f1_te

def plot_metrics(
        title       : str,
        x_label     : str,
        hyperparams : tuple | list | np.ndarray,
        acc_tr      : np.ndarray,
        acc_te      : np.ndarray,
        prec_tr     : np.ndarray,
        prec_te     : np.ndarray,
        rec_tr      : np.ndarray,
        rec_te      : np.ndarray,
        f1_tr       : np.ndarray,
        f1_te       : np.ndarray
) -> None:
    """
    Plots accuracy, precision, recall, and f1 score.

    params
    ------
        title            : name of the model ur sweeping the hyperparameters for; to be set as the figure title
        x_label          : the name of the hyperparameter you are varying; will show up on the x-axis of the graph
        hyperparams      : the list of hyperparameter values you have tried
        acc_tr,  acc_te  : array of shape (len(values),) with training (tr) / test (te) accuracy rates.
        prec_tr, prec_te : array of shape (len(values),) with training (tr) / test (te) precision rates.
        rec_tr,  rec_te  : array of shape (len(values),) with training (tr) / test (te) recall rates.
        f1_tr,   f1_te   : array of shape (len(values),) with training (tr) / test (te) f1 score rates.
    """
    metrics = ("Accuracy", "Precision", "Recall", "F1 Score")

    figure, axes = plt.subplots(1, 4, figsize=(15,4))
    figure.suptitle(title)

    # plot train and test metrics
    for col, (met_tr, met_te) in enumerate(((acc_tr, acc_te), (prec_tr, prec_te), (rec_tr, rec_te), (f1_tr, f1_te))):
        # scale x-axis to be logarithmic
        # axes[col].set_xscale("log")

        # plot training errors
        axes[col].plot(hyperparams, met_tr, 'r', label=f"Training {metrics[col]}")

        # plot testing errors
        axes[col].plot(hyperparams, met_te, 'g', label=f"Validation {metrics[col]}")

        # labeling the graph
        axes[col].set_xlabel(x_label)
        axes[col].set_ylabel(metrics[col])
        axes[col].legend()

    # plot
    plt.tight_layout()
    plt.show()

def plot_hyperparam(
        title         : str,
        model_factory : function,
        X             : torch.Tensor,
        y             : torch.Tensor,
        x_label       : str,
        hyperparams   : list | np.ndarray,
        k             : int=5) -> None:
    """
    Sweeps the model's hyperparamter's value, and then plots accuracy, precision, recall, and f1 curves.

    params
    ------
        title         : name of the model ur sweeping the hyperparameters for; to be set as the figure title
        model_factory : function that takes a hyperparameter value (element from values) returns a classifier (Logistic)
        X             : training feature matrix; shape (n, d)
        y             : training label array; shape (n,)
        x_label       : the name of the hyperparameter you are varying; will show up on the x-axis of the graph
        hyperparams   : a list of hyperparameter values to try
        k             : number of folds for cross validation
    """
    # get training and test accuracy / precision / recall / f1 score
    metrics = sweep(model_factory, X, y, hyperparams, k)
    # plot curves
    plot_metrics(title, x_label, hyperparams, *metrics)


def grid_search(model : LogisticRegression | CNN1D | LSTM | MLPClassifier | SVC | RandomForestClassifier | EnsembleClassifier,
                X     : torch.Tensor,
                y     : torch.Tensor,
                k     : int=5,
                **hp  : list[Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    grid

    params
    ------
        model : model class type with fit() and predict() methods
        k     : number of folds in k-fold cross validation
        hp    : hyperparmeter keys and a list of their values to sweep over, eg: `alpha=[0.001,0.01,0.1]`
    returns
    ------
        best_hp : best hyperparameters based on validation accuracy
        results : dataframe containing hyperparameter combinations and training / validation accuracy, precision, recall, and f1 score metrics
    example
    ------
        best_hp, results = grid_search(LSTM, X_tr, y_tr, lstm_layers=[1,3,6], hidden_size=[(64,),(16,16),(32,16)], lr=[0.001])
    """
    if len(hp) < 1:
        return {}, pd.DataFrame([])
    
    kfold = KFold(k, shuffle=True)
    results = []

    def add_result(config : dict[str, list]) -> None:
        """
        Updates `results` given the hyperparameters, `config`, for the model
        """
        acc_tr   = 0
        acc_val  = 0
        prec_tr  = 0
        prec_val = 0
        rec_tr   = 0
        rec_val  = 0
        f1_tr    = 0
        f1_val   = 0

        # cross validation
        for i_tr, i_val in kfold.split(X,y):
            X_tr  = X[i_tr]
            y_tr  = y[i_tr]
            X_val = X[i_val]
            y_val = y[i_val]

            # train
            m = model(**config).fit(X_tr, y_tr)

            # predict
            yh_tr  = m.predict(X_tr)
            yh_val = m.predict(X_val)

            # record metrics
            acc_tr   += accuracy_score(y_tr, yh_tr)
            acc_val  += accuracy_score(y_val, yh_val)
            prec_tr  += precision_score(y_tr, yh_tr, zero_division=0)
            prec_val += precision_score(y_val, yh_val, zero_division=0)
            rec_tr   += recall_score(y_tr, yh_tr, zero_division=0)
            rec_val  += recall_score(y_val, yh_val, zero_division=0)
            f1_tr    += f1_score(y_tr, yh_tr, zero_division=0)
            f1_val   += f1_score(y_val, yh_val, zero_division=0)

        # add to results
        results.append({
            "config"   : config,
            "acc_tr"   : acc_tr / k, # divide by k bc want average of the sum
            "prec_tr"  : prec_tr / k,
            "rec_tr"   : rec_tr / k,
            "f1_tr"    : f1_tr / k,
            "acc_val"  : acc_val / k,
            "prec_val" : prec_val / k,
            "rec_val"  : rec_val / k,
            "f1_val"   : f1_val / k,
        })

    #  configure hyperparameter combinations
    combinations = [dict(zip(hp.keys(), combination)) for combination in product(*hp.values())]

    # train, validate, and record each hyperparameter combination
    for config in tqdm.tqdm(combinations):
        add_result(config)

    # pick by best validation accuracy
    results.sort(key=lambda lst : lst["acc_val"], reverse=True)
    best_hp = results[0]["config"]

    # to dataframe
    results = pd.DataFrame([
        {   **r['config'],
            "train accuracy"  : r["acc_tr"],
            "train precision" : r["prec_tr"],
            "train recall"    : r["rec_tr"],
            "train f1 score"  : r["f1_tr"],
            "val accuracy"    : r["acc_val"],
            "val precision"   : r["prec_val"],
            "val recall"      : r["rec_val"],
            "val f1 score"    : r["f1_val"]
        } for r in results
    ])

    return best_hp, results
