# helper module that handles and formats the dataset

import pandas as pd
import torch
from torch.utils.data import Dataset

# we want to predict the tumor case: 0 (without tumors), 1 (with tumors)
TARGET_COL = "Case Type"


def get_dataset(path : str="dataset.csv") -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns the input matrix and output labels from the given path.

    params
    ------
        path : name of path where the NF1 dataset's .csv file is
    returns
    ------
        X    : input matrix of shape (num samples, feature dim)
        y    : output target labels of shape (num samples, 1 class label)
    """
    data = pd.read_csv(path)
    
    # dataframe -> np array -> tensor
    X = torch.from_numpy(data.loc[:, data.columns != TARGET_COL].to_numpy(copy=True)).to(torch.float32)
    y = torch.from_numpy(data[TARGET_COL].to_numpy(copy=True)).to(torch.float32).unsqueeze(1)

    return X, y


class NF1_Dataset(Dataset):
    """ Dataset class helper to pass into torch.utils.data.DataLoader() to make training easier. """
    def __init__(self, X : torch.Tensor, y : torch.Tensor) -> None:
        """
        params
        ------
            X : name of path where the NF1 dataset's .csv file is
        """
        self.X = X
        self.y = y

    def __len__(self) -> int:
        """ return length of the dataset """
        return len(self.y)

    def __getitem__(self, index : int) -> tuple[torch.Tensor, torch.Tensor]:
        """ return X,y values at the given index"""
        return self.X[index], self.y[index]
