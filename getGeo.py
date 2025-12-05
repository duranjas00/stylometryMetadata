""" 
    Filename: getGeo.py 
    Description: This script uses regex to pull the publication location from a Gutenberg text.
         Its main function "find_region(text)" searches the first 2000 characters of text for city or country names and 
         returns the place from the text. 
         
         The rest of this file tests the function by pulling N pickled files 
         from the Gutenberg dataset, applies find_region() and prints the findings. 
"""
import os
import pickle
import re
import random
from collections import defaultdict

dataset_path = r"C:\data\gutenberg_full"
MAX_TEST_FILES = 10  # only test on first 10 random files

""" find_region takes in a text and returns the place"""
def find_region(text):
    text_snippet = text[:2000]

    # Remove common metadata/contributor lines
    ignore_patterns = [
        r'Produced by .*',
        r'Transcribed by .*',
        r'from page scans.*',
        r'Online Distributed.*',
        r'Project Gutenberg'
    ]
    for pat in ignore_patterns:
        text_snippet = re.sub(pat, '', text_snippet, flags=re.IGNORECASE)

    # Look for city/country mentions
    locations = [
        'Paris', 'London', 'New York', 'Berlin', 'Helsinki', 'Vienna', 'Rome', 'Madrid',
        'Moscow', 'Dublin', 'Edinburgh', 'Boston', 'Chicago', 'Philadelphia', 'Los Angeles',
        'San Francisco', 'Tokyo', 'Kyoto', 'Beijing', 'Shanghai', 'Seoul', 'Oslo', 'Stockholm',
        'Copenhagen', 'Amsterdam', 'Brussels', 'Warsaw', 'Budapest', 'Prague', 'Lisbon',
        'Athens', 'Istanbul', 'Cairo', 'Baghdad', 'Delhi', 'Calcutta', 'Mumbai', 'India',
        'France', 'England', 'United States', 'Germany', 'Finland', 'Italy', 'Spain', 'Russia'
    ]
    for loc in locations:
        if loc in text_snippet:
            return loc

    return "unknown"



####### Test code #######

# Collect all .pkl files from subfolders
all_files = []
for sub in sorted(os.listdir(dataset_path)):
    sub_path = os.path.join(dataset_path, sub)
    if os.path.isdir(sub_path):
        for file in sorted(os.listdir(sub_path)):
            if file.endswith('.pkl'):
                all_files.append(os.path.join(sub_path, file))


# Randomly pick files
random_files = random.sample(all_files, min(MAX_TEST_FILES, len(all_files)))

region_to_files = defaultdict(list)

for file_path in random_files:
    try:
        with open(file_path, 'rb') as f:
            text = pickle.load(f)
        region = find_region(text)
        region_to_files[region].append(os.path.basename(file_path))
    except Exception as e:
        print(f"Error reading {file_path}: {e}")

# Print test file outcomes
for region, files in region_to_files.items():
    print(f"\nRegion: {region}")
    for f in files:
        print(f"  - {f}")

print(f"\n getGeo Test complete")
