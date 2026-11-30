# run this file to download the Neurofibromatosis Type 1 dataset (.xlsx) and save it as a dataset.csv
import pandas as pd
import requests
from zipfile import ZipFile
import os


def zip_to_xlsx(zip_file : str, xlsx_file : str):
    """ Extracts the xlsx file from the zip file """
    # loading the temp.zip and creating a zip object
    with ZipFile(zip_file, 'r') as zObject:
        # extracting  into a working directory
        zObject.extract(xlsx_file)


def xlsx_to_csv(xlsx_file : str, csv_file : str, excluded_cols : set):
    """ Saves the xlsx file as a csv file, after removing columns with missing values """    
    # load xlsx file
    df = pd.read_excel(xlsx_file, index_col=0, usecols=lambda c : c not in excluded_cols)
    # save as csv (so we can view it in VSCode)
    df.to_csv(csv_file, index=False)


def delete_files(*args):
    """ Deletes the given (temporary) files """
    for file in args:
        if os.path.exists(file):
            os.remove(file)


def download_dataset():
    xlsx_file = "dataset-uci.xlsx"
    csv_file  = "dataset.csv"
    zip_file  = 'dataset.zip'

    # download zip file from uci website
    url = "https://archive.ics.uci.edu/static/public/1162/neurofibromatosis+type+1+clinical+symptoms+of+familial+and+sporadic+cases.zip"
    response = requests.get(url)
    if response.status_code != 200:
        print("Failed to download zip file")
        return
    with open(zip_file, 'wb') as file:
        file.write(response.content)

    # unzip file, extract the xlsx file
    zip_to_xlsx(zip_file, xlsx_file)

    # save as csv file, exclude these columns that have missing values
    excluded_cols = {"Age of Mother", "Age of Father", "Age at First Diagnosis"}
    xlsx_to_csv(xlsx_file, csv_file, excluded_cols)

    # remove temporary zip and xlsx files
    delete_files(zip_file, xlsx_file)

    print("Successfully downloaded dataset as", csv_file)


if __name__ == "__main__":
    download_dataset()
