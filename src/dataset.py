import pandas as pd
import torch
from torch.utils.data import Dataset

# we want to predict the tumor case: 0 (without tumors), 1 (with tumors)
TARGET_COL = "Case Type"


def get_dataset(path : str="dataset.csv") -> tuple[torch.Tensor, torch.Tensor]:
    """
    returns the input matrix and output labels from the given path

    params
        path : name of path where the NF1 dataset's .csv file is
    returns
        X    : 2D input matrix
        y    : 1D output target labels
    """
    data = pd.read_csv(path)
    
    # dataframe -> np array -> tensor
    X = torch.from_numpy(data[TARGET_COL].values)
    y = torch.from_numpy(data.loc[:, data.columns != TARGET_COL].values)

    return X, y


class NF1_Dataset(Dataset):
    def __init__(self, X : torch.Tensor, y : torch.Tensor) -> None:
        """
        params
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
