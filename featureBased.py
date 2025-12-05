"""
Filename: featureBased.py

Description: This script extracts stylometric features from Gutenberg text files 
and combines them with metadata on author, publication century, and region. 

It processes a dataset of pickled texts from Gutenberg, computes features such as average word 
and sentence length, function word frequencies, and punctuation usage. The extracted 
features are saved to a pickle file. 

The script then trains Random Forest classifiers to predict author, century, and region 
labels, evaluates their performance, and prints the top 5 most frequent labels for each.
"""

import os
import pickle
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Import author, century, and region extraction functions
from getAuthor import find_author
from getTime import year_to_century, find_year
from getGeo import find_region


# Clean data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

dataset_path = r"C:\data\gutenberg_full"
feature_file = r"C:\data\features_with_time_geo.pkl"
function_words = set(stopwords.words('english'))
punctuation_marks = ['.', ',', ';', ':', '!', '?', '"', "'", '(', ')', '-', '--']
MAX_DOCS = 700

##### Feature Extraction ##### 
def extract_features(text):
    features = {}
    words = word_tokenize(text)
    sentences = sent_tokenize(text)
    
    # Word length stats
    word_lengths = [len(w) for w in words if w.isalpha()]
    features['avg_word_len'] = sum(word_lengths)/len(word_lengths) if word_lengths else 0
    features['std_word_len'] = pd.Series(word_lengths).std() if word_lengths else 0
    
    # Sentence length stats
    sent_lengths = [len(word_tokenize(s)) for s in sentences]
    features['avg_sent_len'] = sum(sent_lengths)/len(sent_lengths) if sent_lengths else 0
    features['std_sent_len'] = pd.Series(sent_lengths).std() if sent_lengths else 0
    
    # Function word frequencies
    word_counts = Counter(w.lower() for w in words if w.isalpha())
    for fw in function_words:
        features[f'fw_{fw}'] = word_counts.get(fw, 0) / len(words) if words else 0
    
    # Punctuation frequencies
    for p in punctuation_marks:
        features[f'punct_{p}'] = text.count(p) / len(text) if text else 0
    
    return features

#### Process Files ####

all_features = []
all_authors = []
all_centuries = []
all_regions = []

subfolders = sorted([f for f in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, f))])
docs_processed = 0

for sub in subfolders:
    sub_path = os.path.join(dataset_path, sub)
    print(f"Processing subfolder: {sub}")
    
    files_in_sub = [f for f in os.listdir(sub_path) if f.endswith('.pkl')]
    
    import random
    random.shuffle(files_in_sub)
    
    for file in files_in_sub:
        if docs_processed >= MAX_DOCS:
            break

        file_path = os.path.join(sub_path, file)
        try:
            with open(file_path, 'rb') as f:
                text = pickle.load(f)
        except Exception as e:
            print(f"Error reading {file}: {e}")
            continue
        
        # Extract features
        all_features.append(extract_features(text))
        
        # Extract labels
        author = find_author(text)
        year, _ = find_year(text)
        century = year_to_century(year)
        region = find_region(text)
        
        all_authors.append(author)
        all_centuries.append(century)
        all_regions.append(region)
        
        # Print first 10 docs as a sanity check
        docs_processed += 1
        if docs_processed <= 10:
            print(f"{file} -> Author: {author}, Century: {century}, Region: {region}")
        
        # Log progress every 10 docs as a sanity check
        if docs_processed % 10 == 0 or docs_processed == MAX_DOCS:
            print(f"Processed {docs_processed}/{MAX_DOCS} documents")

    if docs_processed >= MAX_DOCS:
        break

#### Save to Dataframe #### 

df = pd.DataFrame(all_features)
df['author'] = all_authors
df['century'] = all_centuries
df['region'] = all_regions
df.to_pickle(feature_file)
print(f"Feature extraction complete! Processed {docs_processed} documents.")

#### Train Classifier ####

X = df.drop(columns=['author', 'century', 'region'])
y_author = df['author']
y_century = df['century']
y_region = df['region']

# Split for author
X_train_author, X_test_author, y_author_train, y_author_test = train_test_split(
    X, y_author, test_size=0.3, random_state=42
)

# Split for century (ignore unknown)
mask_known_century = y_century != "unknown"
X_century_known = X[mask_known_century]
y_century_known = y_century[mask_known_century]

X_train_century, X_test_century, y_century_train, y_century_test = train_test_split(
    X_century_known, y_century_known, test_size=0.3, random_state=42
)

# Split for region
X_train_region, X_test_region, y_region_train, y_region_test = train_test_split(
    X, y_region, test_size=0.3, random_state=42
)

### Train Random Forest classifiers
clf_author = RandomForestClassifier(n_estimators=100, random_state=42)
clf_author.fit(X_train_author, y_author_train)

clf_century = RandomForestClassifier(n_estimators=100, random_state=42)
clf_century.fit(X_train_century, y_century_train)

clf_region = RandomForestClassifier(n_estimators=100, random_state=42)
clf_region.fit(X_train_region, y_region_train)

##### Evaluation ##### 

def evaluate(clf, X_test, y_test, label_name):
    y_pred = clf.predict(X_test)
    print(f"\n--- {label_name} Classification ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print(f"Precision: {precision_score(y_test, y_pred, average='macro', zero_division=0):.3f}")
    print(f"Recall: {recall_score(y_test, y_pred, average='macro', zero_division=0):.3f}")
    print(f"F1 Score: {f1_score(y_test, y_pred, average='macro', zero_division=0):.3f}")

evaluate(clf_author, X_test_author, y_author_test, "Author")
evaluate(clf_century, X_test_century, y_century_test, "Century")
evaluate(clf_region, X_test_region, y_region_test, "Region")




#### Most Popular ####
most_common_author = df['author'].value_counts().head(5)
most_common_century = df['century'].value_counts().head(5)
most_common_region = df['region'].value_counts().head(5)

print("\n--- Top 5 Most Popular Labels ---")
print(f"Top 5 authors:\n{most_common_author}\n")
print(f"Top 5 centuries:\n{most_common_century}\n")
print(f"Top 5 regions:\n{most_common_region}\n")

