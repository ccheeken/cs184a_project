# implementing our custom ensemble model

import torch
import numpy as np
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.models.lstm import LSTM

class EnsembleClassifier:
    """ Heterogeneous Ensemble Classifier that uses a majority vote between MLP, LSTM, and SVM to predict. """
    def __init__(self, lstm_layers : int=3, hidden_size : tuple=(64,)) -> None:
        """
        params
        ------
            lstm_layers : number of LSTM encoder layers
            hidden_size : number of hidden units per layer
        """
        # majority vote between MLP, LSTM, SVM
        self.mlp = MLPClassifier(
            hidden_layer_sizes=hidden_size,
            activation="relu",
            solver="adam",
            alpha=0.0001, # for L2 regularization
            shuffle=True,
            verbose=False # change to False later
        )
        self.lstm = LSTM(
            lstm_layers=lstm_layers,
            hidden_size=hidden_size,
            activation=torch.nn.ReLU,
            optimizer=torch.optim.Adam,
            lr=0.005,
            max_iter=200,
            batch_size=20
        )
        self.svm = SVC(
            C=0.8, # regularization parameter (strength is inversely proportional to C)
            kernel="poly",
            degree=3,
            verbose=False # change to False later
        )
        # self.dt = DecisionTreeClassifier(
        #     criterion="gini",
        #     splitter="best",
        #     max_depth=5,
        #     max_leaf_nodes=100,
        #     min_samples_split=5,
        #     min_samples_leaf=10
        # )
   
    def fit(self, X : torch.Tensor, y : torch.Tensor) -> EnsembleClassifier:
        """
        Training loop; trains each classifier separately.

        params
        ------
            X : training input  (2D)
            y : training output (1D)
        returns
        -----
            self : returns the instance
        """
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            
            self.mlp.fit(X,y)
            self.lstm.fit(X,y)
            self.svm.fit(X,y)

        return self

    @torch.no_grad()
    def predict(self, X : torch.Tensor) -> torch.Tensor:
        """
        Predict output class using forward().

        params
        ------
            X     : test input data
        returns
        ------
            y_hat : predicted class {0,1} based on majority vote between MLP, LSTM, and SVM
        """
        # predict using all 3 models
        yh_mlp  = self.mlp.predict(X)           # 1d ndarray
        yh_lstm = self.lstm.predict(X).numpy()  # 1d tensor -> ndarray
        yh_svm  = self.svm.predict(X)           # 1d ndarray

        # majority vote
        y_hat = np.stack((yh_mlp, yh_lstm, yh_svm)).astype(np.int8)
        y_hat = np.apply_along_axis(lambda col : np.bincount(col).argmax(), axis=0, arr=y_hat)

        return y_hat
