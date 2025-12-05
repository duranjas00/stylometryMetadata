""" 
    Filename: test.py 
    
    Description: This script randomly samples a set number of pickled Gutenberg text files 
        from a local dataset and prints the first portion of each text.
         
        It also verifies Kaggle authentication and checks that the dataset has been properly pulled.
"""
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
print("Kaggle authentication successful!")


import os
import pickle
import random

dataset_path = r"C:\data\gutenberg_full"
MAX_FILES = 10   # number of files to sample
char_num = 1000  # how many characters to show from start

# Collect all .pkl files
all_files = []
for sub in os.listdir(dataset_path):
    sub_path = os.path.join(dataset_path, sub)
    if os.path.isdir(sub_path):
        for file in os.listdir(sub_path):
            if file.endswith('.pkl'):
                all_files.append(os.path.join(sub_path, file))

# Randomly sample
sample_files = random.sample(all_files, min(MAX_FILES, len(all_files)))

# Print snippet of each file
for file_path in sample_files:
    try:
        with open(file_path, 'rb') as f:
            text = pickle.load(f)
        snippet = text[:char_num].replace('\n', ' ') 
        print(f"\nFile: {os.path.basename(file_path)}")
        print(f"Snippet: {snippet}\n{'-'*80}")
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
