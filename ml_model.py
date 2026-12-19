import os
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline


def load_labels():
    pairs = pd.read_csv("data/pairs.tsv", sep="\t")
    labels = pairs[["pair_id", "label"]]
    if os.path.exists("data/labeling_sheet.csv"):
        sheet = pd.read_csv("data/labeling_sheet.csv", encoding="utf-8-sig")
        labels = pd.concat([labels, sheet[["pair_id", "label"]]])
    labels = labels.dropna().sort_values("pair_id")
    return dict(zip(labels["pair_id"], labels["label"].str.strip().str.lower()))


def pair_text(mentions, info):
    parts = []
    for _, mention in mentions.iterrows():
        sentence = re.sub(mention["gse"] + r"(?!\d)", " thisdataset ", mention["sentence"])
        sentence = re.sub(r"GSE\d+", " otherdataset ", sentence)
        parts.append(str(mention["section"]) + " " + sentence)
    parts.append("yeargap" + str(min(max(info["year_gap"], 0), 5)))
    if info["gse_count"] >= 5:
        parts.append("popularset")
    return " ".join(parts)


def make_model():
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    classifier = LogisticRegression(class_weight="balanced", max_iter=1000)
    return make_pipeline(vectorizer, classifier)


def main():
    pairs = pd.read_csv("data/pairs.tsv", sep="\t")
    mentions = pd.read_csv("data/mentions.tsv", sep="\t")
    info = pd.read_csv("data/pair_info.tsv", sep="\t").set_index("pair_id")
    texts = {}
    for pair_id in pairs["pair_id"]:
        texts[pair_id] = pair_text(mentions[mentions["pair_id"] == pair_id], info.loc[pair_id])
    labels = load_labels()
    train_ids = [pair_id for pair_id in labels if labels[pair_id] != "unclear"]
    train_texts = [texts[pair_id] for pair_id in train_ids]
    train_labels = [labels[pair_id] for pair_id in train_ids]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    test_probabilities = cross_val_predict(make_model(), train_texts, train_labels, cv=folds, method="predict_proba")
    tested = dict(zip(train_ids, test_probabilities))
    model = make_model()
    model.fit(train_texts, train_labels)
    rows = []
    for pair_id in pairs["pair_id"]:
        if pair_id in tested:
            probabilities = tested[pair_id]
        else:
            probabilities = model.predict_proba([texts[pair_id]])[0]
        best = probabilities.argmax()
        confidence = round(float(probabilities[best]), 2)
        label = str(model.classes_[best])
        if probabilities[best] < 0.55:
            label = "unclear"
        evidence = mentions[mentions["pair_id"] == pair_id].iloc[0]["sentence"]
        rows.append([pair_id, label, confidence, evidence])
    os.makedirs("results", exist_ok=True)
    predictions = pd.DataFrame(rows, columns=["pair_id", "label", "confidence", "evidence"])
    predictions.to_csv("results/ml_predictions.tsv", sep="\t", index=False)
    print("ML model trained on", len(train_ids), "labelled pairs:", predictions["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
