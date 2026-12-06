# implementing our own 1D CNN

import torch

from src.dataset import NF1_Dataset


class CNN1D(torch.nn.Module):
    """ 1D CNN model for binary classification """
    def __init__(self,
                 hidden_size : int=128,
                 channels    : int=8,
                 kernel_size : int=3,
                 optimizer   : torch.optim.Optimizer=torch.optim.Adam,
                 lr          : float=0.001,
                 max_iter    : int=200,
                 batch_size  : int=64) -> None:
        """
        params
        ------
            hidden_size  : number of hidden units in the fully connected layer
            channels     : number of channels to use for convolution
            kernel_size  : size of kernel for convolution
            optimizer   : optimizer (class type) to use during training
            lr          : learning rate
            max_iter    : max number of iterations / epochs
            batch_size  : batch size
        """
        super().__init__()

        # convolution layer
        self.conv = torch.nn.Sequential(
            torch.nn.Conv1d(in_channels=1, out_channels=channels, kernel_size=kernel_size),
            torch.nn.ReLU(),
            torch.nn.MaxPool1d(2),
            torch.nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=kernel_size),
            torch.nn.ReLU()
        )
        # fully connected layer
        self.fc = torch.nn.Sequential(
            torch.nn.LazyLinear(out_features=hidden_size), # LazyLinear to have in_features be inferred upon first forward pass
            torch.nn.ReLU(),
            torch.nn.Linear(in_features=hidden_size, out_features=1),
        )

        self.optimizer  = optimizer(self.parameters(), lr)

        self.max_iter = max_iter
        self.batch_size = batch_size
    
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
        # reshape : (batch_size, sequence_length) -> (batch_size, channels=1, sequence_length)
        out = X.unsqueeze(1)

        # convolution
        out = self.conv(out) # 3D : (batch_size, channels=out_channels, sequence_length (smaller after convolution and pooling))
        out = torch.flatten(out, start_dim=1, end_dim=2) # flatten the last 2 axes together -> (batch_size, new_features=out_channels*sequence_length)
        
        # fully connected layer
        out = self.fc(out) # logit
        out = out.squeeze(-1) # 2D column vector -> 1D vector
        return out

    def fit(self, X : torch.Tensor, y : torch.Tensor) -> CNN1D:
        """
        Fit the model to data matrix X and target(s) y.

        params
        ------
            X : training input data of shape (num (batch) samples, feature dim)
            y : training target values (num (batch) samples,)
        """

        criterion = torch.nn.BCEWithLogitsLoss()
        dataset = NF1_Dataset(X, y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # training loop
        for epoch in range(self.max_iter):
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
        y_hat = self.forward(X)      # logits
        y_hat = torch.sigmoid(y_hat) # class probabilities
        y_hat = torch.round(y_hat)   # 0 or 1
        return y_hat
