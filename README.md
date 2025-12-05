# Stylometry Metadata

Stylometry Metadata, explores the potential of stylometric analysis beyond predicting authorship to predicating publication date and geographical origin of texts. Using a dataset of 70,000 public domain works from a Project Gutenberg Kaggle database, feature-based and transformer-based approaches compare the three tasks, authorship, publication date and geographical origin. Feature-based stylometry computes traditional linguistic markers such as  word frequencies, punctuation usage, sentence and word length distributions, and other textual statistics using NLTK and pandas. Transformer-based stylometry leverages DistilBERT embeddings, employing a multi-task model with separate classifier heads for author, century, and region prediction. Evaluation metrics include accuracy, precision, recall, and F1 score for each classification task. The dataset ended up too large and spread out for consistent authorship predictions. Temporal and geographical data was more promising and shows that stylometry could be used to predict these tasks.  

## How to Run

1. Clone the repository:

```bash
git clone <your_repo_link>
```
2. Run the feature based:
```bash
python .\featureBased
```
3. Run the transformer based:
```bash
python .\transformerBased
```
In both feature and transformer based, you can select the number of files processed by changing the vaule after MAX_DOCS. 

getAuthor, getTime, and getGeo are also available to run in order to problem shoot the extracting functions. 

## Dependencies

- Python 3.9 +
- pandas 
- nltk
- sckit-learn
- transformers
- torch