# CS184A Project

Team members:

- Sarah Matsuura (matsuus1@uci.edu)
- Tanya Sastrasinh (tsastras@uci.edu)

## File Descriptions

- `project.ipynb` : Jupyter notebook that demonstrates our project, it's a shortened version of `full_project.ipynb` so that all cells execute in under 1 minute.
- `project.html` : An .html version of our notebook above.
- `full_project.ipynb` : A longer Jupyter notebook that demonstrates our project in full, but it takes more than 1 minute to execute.
- `full_project.html` : An .html version of the notebook above, so it's easier to see cell outputs.
- `dataset.csv` : The Neurofibromatosis Type 1 preprocessed dataset with columns with missing values removed.
- `README.md` : Contains 1 line descriptions of each file in this directory.
- `.gitignore` : Contains files to not track when using Git.
- **src/**
  - `process_dataset.py` : Run this file to download the Neurofibromatosis Type 1 dataset, extract our desired features, and save as `dataset.csv`.
  - `dataset.py` : Contains the `get_dataset` function, which extracts input and output tensors from the `dataset.csv` file, and the `NF1_Dataset` class, to be passed into `torch.utils.data.DataLoader` to help with batched training.
  - `cross_val.py` : Contains `grid_search` and `plot_hyperparam` functions, which are to be used when exploring hyperparameters in cross validation.
  - `eval.py` : Contains the `print_metrics` function, which prints the accuracy, precision, recall, and F1-score of the true and predicted labels.
  - **models/**
    - `cnn.py` : Contains the `CNN1D` class, along with `fit()` (training) and `predict()` methods.
    - `ensemble.py` : Contains the `EnsembleClassifier` class, along with `fit()` (training) and `predict()` methods.
    - `lstm.py` : contains the `LSTM` class, along with `fit()` (training) and `predict()` methods

## Requirements

- Python 3.11+

## Setup

Clone this repository into a folder called `project`:

```sh
git clone https://github.com/ccheeken/cs184a_project.git project
```

Create and use a virtual environment:

```sh
# using macOS
cd project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Download Dataset (optional)

Run this to download the dataset (and remove columns with missing values) from the UCI archive.
The preprocessed dataset is already include in this repository, though.

```sh
python src/process_dataset.py
```

## Results

See `project.ipynb`
