# CS184A Project

Team members:

- Sarah Matsuura (matsuus1@uci.edu)
- Tanya Sastrasinh (tsastras@uci.edu)

## File Descriptions (TODO)

- `project.ipynb` : Jupyter notebook that demonstrates our project.
- `project.html` : An .html version of our notebook above, so it's easier to see cell outputs.
- `dataset.csv` : The Neurofibromatosis Type 1 preprocessed dataset with columns with missing values removed.
- `README.md` : Contains 1 line descriptions of each file in this directory.
- `.gitignore` : Contains files to not track when using Git.
- `src/`
  - `process_dataset.py` : Run this file to download the Neurofibromatosis Type 1 dataset, extract our desired features, and save as `dataset.csv`.
  - `file` : 1 line descriptions TODO!!!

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
