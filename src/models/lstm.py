# LSTM module for EnsembleClassifier

import torch
import tqdm
from src.dataset import NF1_Dataset


class LSTM(torch.nn.Module):
    """ LSTM module for binary classification """
    def __init__(self,
                 lstm_layers : int=3,
                 hidden_size : tuple=(64,),
                 activation  : torch.nn.Module=torch.nn.ReLU,
                 optimizer   : torch.optim.Optimizer=torch.optim.Adam,
                 lr          : float=0.001,
                 max_iter    : int=200,
                 batch_size  : int=32) -> None:
        """
        params
        ------
            input_size  : number of features in input
            hidden_size : number of hidden units per layer, first element is for the LSTM encoder, rest are for MLP half
            activation  : activation function (class type) for each layer
            optimizer   : optimizer (class type) to use during training
            lr          : learning rate
            max_iter    : max number of iterations / epochs
            batch_size  : batch size
        """
        super().__init__()

        self.lstm = torch.nn.LSTM(input_size=1, hidden_size=hidden_size[0], num_layers=lstm_layers, batch_first=True) # 3 layers
        self.mlp  = torch.nn.Sequential(*LSTM._get_mlp_layers(lstm_layers * hidden_size[0], hidden_size[1:], activation))

        self.optimizer  = optimizer(self.parameters(), lr)

        self.lstm_layers = lstm_layers
        self.max_iter = max_iter
        self.batch_size = batch_size

    @staticmethod
    def _get_mlp_layers(input_size  : int,
                        hidden_size : tuple[int],
                        activation  : torch.nn.Module) -> list[torch.nn.Module]:
        """
        Returns a list of layers used in MLP, to be unpacked in torch.nn.Sequential().

        params
        ------
            input_size  : number of features in input
            hidden_size : number of hidden units per layer
            activation  : activation function (class type) for each layer
        returns
        ------
            mlp_layers  : a list of layers and their activation functions
        """
        mlp_layers = []
        for h in hidden_size:
            mlp_layers.append(torch.nn.Linear(in_features=input_size, out_features=h))
            mlp_layers.append(activation())
            input_size = h
        mlp_layers.append(torch.nn.Linear(in_features=input_size, out_features=1))
        return mlp_layers


    def forward(self, X : torch.Tensor) -> torch.Tensor:
        """
        Forward pass of module, outputs logits.

        params
        ------
            X   : input matrix  (2D)
        returns
        ------
            out : output logits (2D, column vector)
        """
        # reshape to : (batch_size, sequence_length==feature dim, input_size==1)
        out = X.unsqueeze(-1)

        # LSTM
        output, (hn, cn) = self.lstm(out)  # output, (final hidden state, final cell state)
        out = torch.cat(tuple(hn), dim=-1) # hn.shape = (num_layers=3, batch_size, hidden_size)
        
        # MLP
        out = self.mlp(out) # logit
        return out

    def fit(self, X : torch.Tensor, y : torch.Tensor) -> LSTM:
        """
        Fit the model to data matrix X and target(s) y.

        params
        ------
            X : training input data of shape (num (batch) samples, feature dim)
            y : training target values (num (batch) samples,)
        """
        # convert to column vector
        y = y.unsqueeze(1)

        criterion = torch.nn.BCEWithLogitsLoss()
        dataset = NF1_Dataset(X, y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # training loop
        # for epoch in range(self.max_iter):
        for epoch in tqdm.tqdm(range(self.max_iter)):
            for Xb, yb in loader:
                # forward pass
                yb_hat = self.forward(Xb)     # logits
                loss = criterion(yb_hat, yb)  # calculate loss

                # gradient descent
                self.optimizer.zero_grad()
                loss.backward()         # compute gradients
                self.optimizer.step()   # update weights / parameters

        return self

    @torch.no_grad()
    def predict(self, X : torch.Tensor) -> torch.Tensor:
        """
        Predict output class using forward().

        params
        ------
            X     : 2D training input data
        returns
        ------
            y_hat : 1D predicted class {0,1}
        """
        y_hat = self.forward(X)      # logits (2d column vector)
        y_hat = torch.sigmoid(y_hat) # class probabilities
        y_hat = torch.round(y_hat)   # 0 or 1
        return y_hat.squeeze(1)      # convert to 1d row
