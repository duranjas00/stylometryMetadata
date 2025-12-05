"""
Filename: getTime.py

Description: This script uses regex to pull the publication year from a Gutenberg text. Its main function find_year()
    searches the first 200 lines of text for patterns like "Published in " and returns the year and the line it extracted it from. 
    Then that year is binned into centuries with year_to_century()

    The rest of this file tests the function by pulling N pickled files 
    from the Gutenberg dataset, applies find_year() and year_to_century() 
    and prints the findings, including the line that the year was found.
"""
import os
import pickle
import re
import random
from collections import defaultdict

dataset_path = r"C:\data\gutenberg_full"
MAX_TEST_FILES = 10 # only test on first 10 random files

"""Find_year takes a text file and returns the publication year found in the first 200 lines of text"""
def find_year(text):
    lines = text.splitlines()[:200]

    patterns = [
        r'[Ff]irst published in (\d{4})',
        r'[Pp]ublished in (\d{4})',
        r'[Cc]opyright (\d{4})',
        r'\b(1[5-9]\d{2}|20[0-1]\d)\b'
    ]

    for line in lines:
        # Skip lines that aren't the original publication date
        if re.search(r'ebook|release|update|updated|produced by|most recently', line, re.I):
            continue
        for pat in patterns:
            match = re.search(pat, line)
            if match:
                year = int(match.group(1))
                # Skip years that are too recent to be original publication date
                if year <= 1990:
                    return year, line.strip()


    return "unknown", ""

"""year_to_century takes a year and returns the century"""
def year_to_century(year):
    if isinstance(year, int):
        return f"{(year-1)//100 + 1}th_century"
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

century_to_works = defaultdict(list)

for file_path in random_files:
    try:
        with open(file_path, 'rb') as f:
            text = pickle.load(f)
        year, matched_line = find_year(text)
        century = year_to_century(year)
        century_to_works[century].append(os.path.basename(file_path))

        print(f"File: {os.path.basename(file_path)}")
        print(f"Year: {year}")
        if matched_line:
            print(f"Matched line: {matched_line}")
        print()

    except Exception as e:
        print(f"Error reading {file_path}: {e}")

# Print outcome
for century, works in century_to_works.items():
    print(f"\nCentury: {century}")
    for w in works:
        print(f"  - {w}")

print(f"getTime test complete")
