# implementing our custom ensemble model

import torch
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from src.models.lstm import LSTM

class EnsembleClassifier(torch.nn.Module):
    """ Heterogeneous Ensemble Classifier that uses a majority vote between MLP, LSTM, and SVM to predict. """
    def __init__(self, input_size : int, hidden_size : int=64) -> None:
        """
        params
        ------
            input_size  : number of features in input
            hidden_size : number of hidden units per layer
        """
        super().__init_()

        # majority vote between MLP, LSTM, SVM
        self.mlp  = MLPClassifier(
            hidden_layer_sizes=(hidden_size,hidden_size),
            activation="relu",
            solver="adam",
            alpha=0.0001, # for L2 regularization
            shuffle=True,
            verbose=True # change to False later
        )
        self.lstm = LSTM(
            input_size=input_size,
            hidden_size=(hidden_size,hidden_size),
            activation=torch.nn.ReLU,
            optimizer=torch.optim.Adam,
            lr=0.005,
            max_iter=200,
            batch_size=20
        )
        self.svm  = SVC(
            C=1, # regularization parameter (strength is inversely proportional to C)
            kernel="poly",
            degree=3,
            verbose=True # change to False later
        )

        raise NotImplementedError
    
    def forward(self, X : torch.Tensor):
        # pass through each network seperately
        raise NotImplementedError
    
    def fit(self, X : torch.Tensor, y : torch.Tensor) -> EnsembleClassifier:
        """
        Training loop.

        params
        ------
            X : input
            y : output
        """
        self.mlp.fit(X,y)
        self.lstm.fit(X,y)

        raise NotImplementedError
        return self

    @torch.no_grad()
    def predict(self, X : torch.Tensor) -> torch.Tensor:
        """
        Predict output class using forward().

        params
        ------
            X     : training input data
        returns
        ------
            y_hat : predicted class {0,1}
        """
        raise NotImplementedError
