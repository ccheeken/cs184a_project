# implementing our custom ensemble model

import torch
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


class LSTM(torch.nn.Module):
    """ LSTM module for binary classification """
    def __init__(self,
                 input_size  : int,
                 hidden_size : tuple=(64,),
                 activation  : torch.nn.Module=torch.nn.ReLU,
                 optimizer   : torch.optim.Optimizer=torch.optim.Adam,
                 lr          : float=0.001,
                 max_iter    : int=200) -> None:
        """
        params
            input_size  : number of features in input
            hidden_size : number of hidden units per layer
            activation  : activation function (class type) for each layer
            optimizer   : optimizer (class type) to use during training
            lr          : learning rate
            max_iter    : max number of iterations / epochs
        """
        super().__init__()

        self.lstm = torch.nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True) # 1 layer
        self.mlp  = torch.nn.Sequential(*LSTM._get_mlp_layers(input_size, hidden_size, activation))

        self.optimizer  = optimizer(self.parameters(), lr)
        self.loss       = torch.nn.BCELoss()

        self.max_iter = max_iter

    @staticmethod
    def _get_mlp_layers(input_size  : int,
                        hidden_size : tuple[int],
                        activation  : torch.nn.Module) -> list[torch.nn.Module]:
        """
        Returns a list of layers used in MLP, to be unpacked in torch.nn.Sequential;
        the last layer's output is Softmax'd, representing probability of being class 1

        params
            input_size  : number of features in input
            hidden_size : number of hidden units per layer
            activation  : activation function (class type) for each layer
        returns
            mlp_layers  : a list of layers and their activation functions
        """
        mlp_layers = []
        for h in hidden_size:
            mlp_layers.append(torch.nn.Linear(in_features=input_size, out_features=h))
            mlp_layers.append(activation())
            input_size = h
        mlp_layers.append(torch.nn.Linear(in_features=input_size, out_features=1))
        mlp_layers.append(torch.nn.Softmax())
        return mlp_layers


    def forward(self, X : torch.Tensor) -> torch.Tensor:
        """
        Forward pass of module

        params
            X   : input
        returns
            out : predicted class, 0 or 1
        """
        # LSTM
        output, (hn, cn) = self.lstm(X) # output, (final hidden state, final cell state)
        out = hn[0] # the last (nth) hidden state in the last (0th) layer
        # MLP
        out = self.fc(out) # probability of class=1
        return out

    def fit(self, X : torch.Tensor, y : torch.Tensor) -> torch.Tensor:
        """
        Fit the model to data matrix X and target(s) y.

        params
            X : input data of shape (n_samples, n_features)
            y : target values of shape (n_samples,)
        """
        criterion = torch.nn.BCELoss() # binary cross entropy loss

        # training loop
        for i in range(self.max_iter):
            # forward pass
            y_hat = self.forward(X)
            loss = criterion(y_hat, y) # calculate loss

            # gradient descent
            self.optimizer.zero_grad()
            loss.backward()         # compute gradients
            self.optimizer.step()   # update weights / parameters

        return self

    def predict(self, X : torch.Tensor) -> torch.Tensor:
        """ Predict output class using forward() """
        y_hat = self.forward(X)   # class probabilities
        return torch.round(y_hat) # 0 or 1


class EnsembleClassifier(torch.nn.Module):
    """ Heterogeneous Ensemble Classifier that uses a majority vote between MLP, LSTM, and SVM to predict. """
    def __init__(self, input_size : int, hidden_size : int=64) -> None:
        """
        params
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
        self.lstm = torch.nn.Sequential(
            torch.nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True),
            torch.nn.Linear(in_features=hidden_size, out_features=hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(in_features=hidden_size, out_features=hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(in_features=hidden_size, out_features=1),
            torch.nn.Softmax()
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
            X : input
            y : output
        """
        self.mlp.fit(X,y)
        self.lstm.fit(X,y)

        raise NotImplementedError
        return self

