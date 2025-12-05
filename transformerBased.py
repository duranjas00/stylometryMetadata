"""
Filename: transformerBaseds.py

Description: This script implements a multi-task DistilBERT model for stylometric analysis of Gutenberg texts. 

It loads pickled text files from a local dataset and extracts labels for author, publication century, 
and publication region. Labels are encoded and the texts are tokenized for BERT input.

A custom PyTorch Dataset and multi-task model are defined, with separate classifier heads for 
author, century, and region. The model is trained using Hugging Face's Trainer API and evaluated 
manually on a held-out test set. Metrics such as accuracy, precision, recall, and F1 score are reported 
for each task.
"""


import os 
import pickle
import torch
from torch.utils.data import Dataset
from transformers import DistilBertTokenizer, DistilBertModel, Trainer, TrainingArguments
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import torch.nn as nn

dataset_path = r"C:\data\gutenberg_full"
MAX_DOCS = 500
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Import label extraction functions
from getAuthor import find_author
from getTime import year_to_century as find_century, find_year
from getGeo import find_region


#### Load texts ####

texts, authors, centuries, regions = [], [], [], []
docs_processed = 0

subfolders = sorted([f for f in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, f))])

for sub in subfolders:
    sub_path = os.path.join(dataset_path, sub)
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
        
        # Label
        texts.append(text)
        authors.append(find_author(text))
        year, _ = find_year(text)
        centuries.append(find_century(year))
        regions.append(find_region(text))
        docs_processed += 1

#### Encode labels ####
label_encoders = {}
encoded_labels = {}

for name, values in zip(
    ["author", "century", "region"],
    [authors, centuries, regions]
):
    le = LabelEncoder()
    encoded_labels[name] = le.fit_transform(values)
    label_encoders[name] = le

y_author = encoded_labels["author"]
y_century = encoded_labels["century"]
y_region = encoded_labels["region"]

#### Train Models ####

X_train, X_test, y_author_train, y_author_test = train_test_split(
    texts, y_author, test_size=0.3, random_state=42
)
_, _, y_century_train, y_century_test = train_test_split(
    texts, y_century, test_size=0.3, random_state=42
)
_, _, y_region_train, y_region_test = train_test_split(
    texts, y_region, test_size=0.3, random_state=42
)


#### Dillbert Dataset ####

"""
    Custom Dataset for multi-task learning with DistilBERT.
    Returns tokenized input and labels for author, century, and region.
"""
class MultiTaskDataset(Dataset):
    def __init__(self, texts, y_author, y_century, y_region, tokenizer, max_len=512):
        self.texts = texts
        self.y_author = y_author
        self.y_century = y_century
        self.y_region = y_region
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels_author"] = torch.tensor(self.y_author[idx], dtype=torch.long)
        item["labels_century"] = torch.tensor(self.y_century[idx], dtype=torch.long)
        item["labels_region"] = torch.tensor(self.y_region[idx], dtype=torch.long)
        return item

tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

train_dataset = MultiTaskDataset(
    X_train, y_author_train, y_century_train, y_region_train, tokenizer
)
test_dataset = MultiTaskDataset(
    X_test, y_author_test, y_century_test, y_region_test, tokenizer
)

#### Multitask Model ####
class DistilBertMultiTask(nn.Module):
    def __init__(self, n_author, n_century, n_region):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained("distilbert-base-uncased")

        # Classification heads for each task
        self.author_head = nn.Linear(768, n_author)
        self.century_head = nn.Linear(768, n_century)
        self.region_head = nn.Linear(768, n_region)

        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, input_ids, attention_mask, labels_author=None, labels_century=None, labels_region=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0]

        logits_author = self.author_head(cls)
        logits_century = self.century_head(cls)
        logits_region = self.region_head(cls)

        loss = None
        # Compute combined loss if labels provided
        if labels_author is not None:
            loss_author = self.loss_fn(logits_author, labels_author)
            loss_century = self.loss_fn(logits_century, labels_century)
            loss_region = self.loss_fn(logits_region, labels_region)
            loss = loss_author + loss_century + loss_region

        return {
            "loss": loss,
            "logits_author": logits_author,
            "logits_century": logits_century,
            "logits_region": logits_region
        }

model = DistilBertMultiTask(
    n_author=len(label_encoders["author"].classes_),
    n_century=len(label_encoders["century"].classes_),
    n_region=len(label_encoders["region"].classes_)
).to(device)

### Trainer ###
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=2,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    logging_dir="./logs",
    save_strategy="no"
)


def data_collator(batch):
    return {
        "input_ids": torch.stack([x["input_ids"] for x in batch]),
        "attention_mask": torch.stack([x["attention_mask"] for x in batch]),
        "labels_author": torch.tensor([x["labels_author"] for x in batch]),
        "labels_century": torch.tensor([x["labels_century"] for x in batch]),
        "labels_region": torch.tensor([x["labels_region"] for x in batch]),
    }

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=data_collator
)

trainer.train()

#### Evaluation ####

model.eval()

def get_preds(test_dataset):
    loader = torch.utils.data.DataLoader(test_dataset, batch_size=4, collate_fn=data_collator)

    preds_author, preds_century, preds_region = [], [], []
    labels_author, labels_century, labels_region = [], [], []

    with torch.no_grad():
        for batch in loader:
            for k in batch:
                batch[k] = batch[k].to(device)

            out = model(**batch)

            preds_author.extend(out["logits_author"].argmax(dim=1).cpu().numpy())
            preds_century.extend(out["logits_century"].argmax(dim=1).cpu().numpy())
            preds_region.extend(out["logits_region"].argmax(dim=1).cpu().numpy())

            labels_author.extend(batch["labels_author"].cpu().numpy())
            labels_century.extend(batch["labels_century"].cpu().numpy())
            labels_region.extend(batch["labels_region"].cpu().numpy())

    return (
        preds_author, labels_author,
        preds_century, labels_century,
        preds_region, labels_region
    )

pa, la, pc, lc, pr, lr = get_preds(test_dataset)

def report(name, labels, preds):
    print(f"\n--- {name} ---")
    print("Accuracy:", accuracy_score(labels, preds))
    print("Precision:", precision_score(labels, preds, average="macro", zero_division=0))
    print("Recall:", recall_score(labels, preds, average="macro", zero_division=0))
    print("F1:", f1_score(labels, preds, average="macro", zero_division=0))

report("Author", la, pa)
report("Century", lc, pc)
report("Region", lr, pr)

#### Most Popular Labels ####
import numpy as np

def top_labels(encoded_labels, label_encoder, name, top_n=5):
    """
    Print the top N most frequent labels for a given task.
    """
    counts = np.bincount(encoded_labels)
    top_indices = counts.argsort()[::-1][:top_n]
    top_values = label_encoder.inverse_transform(top_indices)
    top_counts = counts[top_indices]

    print(f"\n--- Top {top_n} {name} ---")
    for val, cnt in zip(top_values, top_counts):
        print(f"{val}: {cnt}")

top_labels(y_author, label_encoders["author"], "Authors")
top_labels(y_century, label_encoders["century"], "Centuries")
top_labels(y_region, label_encoders["region"], "Regions")
