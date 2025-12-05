"""
Filename: getData.py

Description: This script downloads the Gutenberg dataset from Kaggle (if not already present locally) 
and creates a small sample subset of pickled text files for testing purposes.

It authenticates with the Kaggle API, downloads the dataset to a specified folder, and then 
copies a limited number of .pkl files into a separate sample folder for quick experiments.
"""


import os
from kaggle.api.kaggle_api_extended import KaggleApi
import shutil

##### PATHS ######


download_path = r"C:\data\gutenberg_full"      # full dataset folder
sample_path = r"C:\data\gutenberg_sample"      # small sample folder

os.makedirs(download_path, exist_ok=True)
os.makedirs(sample_path, exist_ok=True)

##### Kaggle ######

api = KaggleApi()
api.authenticate()

##### Download Data #####

dataset_name = "jasonheesanglee/gutenberg-over-70000"

# Only download once
if not os.listdir(download_path):
    print("Dataset not found locally. Downloading...")
    api.dataset_download_files(dataset_name, path=download_path, unzip=True)
    print("Download complete!")
else:
    print("Dataset already exists locally.")  

# Walk through all subfolders
all_files = []
for root, dirs, files in os.walk(download_path):
    for f in files:
        if f.endswith(".pkl"):
            all_files.append(os.path.join(root, f))

# Build small sample set
sample_size = 7
if not os.listdir(sample_path):
    print(f"Creating sample of {sample_size} .pkl files...")
    for f in all_files[:sample_size]:
        dest = os.path.join(sample_path, os.path.basename(f))
        if not os.path.exists(dest):
            shutil.copy(f, dest)
    print("Sample ready.")
else:
    print("Sample folder already populated.")

# Print sample files as test
print("Sample files:")
print(os.listdir(sample_path))
