"""
Filename: getAuthor.py

Description: This script uses regex to pull the author from a Gutenberg text. Its main function "find_author(text)" 
    searches the first 100 lines of text for patterns like "Author: " and returns the author for the text. 

    The rest of this file tests the function by pulling N pickled files 
    from the Gutenberg dataset, applies find_author() and prints the findings.
"""
import os
import pickle
import re
import random
from collections import defaultdict

dataset_path = r"C:\data\gutenberg_full"
MAX_TEST_FILES = 10 # only test on first 10 random files

""" find_author takes in a text and returns the author stated in the first 100 lines of text"""
def find_author(text):
    lines = text.splitlines()[:100] 
    
    for line in lines:
        # Look for Author: <name>
        match = re.match(r'\s*[Aa]uthor:\s*([A-Za-z .\'-]+)', line)
        if match:
            return match.group(1).strip()
        
        # Look for "By <name>" at start of line
        match2 = re.match(r'\s*[Bb]y\s+([A-Za-z .\'-]+)', line)
        if match2:
            return match2.group(1).strip()
    
    return "unknown"

####### Test code #######

# Collect all .pkl files from subfolders
all_files = []
for sub in os.listdir(dataset_path):
    sub_path = os.path.join(dataset_path, sub)
    if os.path.isdir(sub_path):
        for file in os.listdir(sub_path):
            if file.endswith('.pkl'):
                all_files.append(os.path.join(sub_path, file))

# Randomly pick files
random_files = random.sample(all_files, min(MAX_TEST_FILES, len(all_files)))

test_files = defaultdict(list)

for file_path in random_files:
    try:
        with open(file_path, 'rb') as f:
            text = pickle.load(f)
        author = find_author(text)
        filename = os.path.basename(file_path)
        test_files[author].append(filename)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")

# Print text file outcomes
for author, works in test_files.items():
    print(f"\nAuthor: {author}")
    for w in works:
        print(f"  - {w}")

print(f"\n getAuthor Test complete")
