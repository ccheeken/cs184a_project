# implementing our own 1D CNN

import torch


class CNN1D(torch.nn.Module):
    def __init__(self):
        """
        params
        ------
            ...
        """
        super().__init_()
        raise NotImplementedError
    
    def forward(self, X : torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the module.

        params
        ------
            X   : input
        returns
        ------
            out : output logits
        """
        raise NotImplementedError

    def fit(self, X : torch.Tensor, y : torch.Tensor) -> CNN1D:
        """
        Fit the model to data matrix X and target(s) y.

        params
        ------
            X : training input data
            y : training target values
        """
        # TODO training loop
        raise NotImplementedError
        return self

    @torch.no_grad()
    def predict(self, X : torch.Tensor) -> torch.Tensor:
        """
        Predict output class using forward()

        params
        ------
            X     : training input data
        returns
        ------
            y_hat : predicted class {0,1}
        """
        raise NotImplementedError
