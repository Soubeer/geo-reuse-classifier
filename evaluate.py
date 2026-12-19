import os
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from ml_model import load_labels

METHODS = ["llm", "rules", "ml"]
FINAL_METHOD = "combined"
LABELS = ["primary", "secondary", "unclear"]


def load_predictions():
    predictions = {}
    for method in METHODS:
        path = "results/" + method + "_predictions.tsv"
        if os.path.exists(path):
            table = pd.read_csv(path, sep="\t")
            predictions[method] = table.set_index("pair_id").to_dict("index")
    return predictions


def combine(predictions, pair_ids):
    combined = {}
    for pair_id in pair_ids:
        votes = [predictions[m][pair_id] for m in METHODS if m in predictions and pair_id in predictions[m]]
        labels = [vote["label"] for vote in votes]
        best_label = max(labels, key=labels.count)
        agreeing = [vote for vote in votes if vote["label"] == best_label]
        confidence = sum(vote["confidence"] for vote in agreeing) / len(votes)
        combined[pair_id] = {"label": best_label, "confidence": round(confidence, 2), "evidence": agreeing[0]["evidence"]}
    return combined


def evaluate(name, method_predictions, labels, pair_ids):
    ids = [pair_id for pair_id in pair_ids if pair_id in method_predictions]
    if len(ids) == 0:
        return ""
    true = [labels[pair_id] for pair_id in ids]
    predicted = [method_predictions[pair_id]["label"] for pair_id in ids]
    lines = ["=== " + name + " (" + str(len(ids)) + " pairs) ==="]
    lines.append("Accuracy: " + str(round(accuracy_score(true, predicted), 3)))
    present = [label for label in LABELS if label in true or label in predicted]
    lines.append(classification_report(true, predicted, labels=present, zero_division=0))
    matrix = confusion_matrix(true, predicted, labels=present)
    table = pd.DataFrame(matrix, index=["true " + label for label in present], columns=["predicted " + label for label in present])
    lines.append(table.to_string())
    lines.append("")
    return "\n".join(lines)


def main():
    pairs = pd.read_csv("data/pairs.tsv", sep="\t")
    labels = load_labels()
    predictions = load_predictions()
    predictions["combined"] = combine(predictions, list(pairs["pair_id"]))
    nick_ids = list(pairs[pairs["label"].notna()]["pair_id"])
    my_ids = [pair_id for pair_id in labels if pair_id not in nick_ids]
    rows = []
    for _, pair in pairs.iterrows():
        if pair["pair_id"] in labels:
            labelled_by = "Nick" if pair["pair_id"] in nick_ids else "Soubeer"
            rows.append([pair["pair_id"], pair["gse"], pair["pmcid"], labels[pair["pair_id"]], labelled_by])
    label_table = pd.DataFrame(rows, columns=["pair_id", "gse", "pmcid", "label", "labelled_by"])
    label_table.to_csv("results/labels.tsv", sep="\t", index=False)
    report = []
    for method in METHODS + ["combined"]:
        if method in predictions:
            report.append(evaluate(method + " on Nick's 15 examples", predictions[method], labels, nick_ids))
            report.append(evaluate(method + " on Soubeer's labels", predictions[method], labels, my_ids))
    text = "\n".join(report)
    with open("results/evaluation.txt", "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    final = predictions[FINAL_METHOD]
    rows = []
    for pair_id in pairs[pairs["label"].isna()]["pair_id"]:
        rows.append([pair_id, final[pair_id]["label"], final[pair_id]["confidence"], final[pair_id]["evidence"]])
    output = pd.DataFrame(rows, columns=["pair_id", "label", "confidence", "evidence"])
    output.to_csv("predictions.tsv", sep="\t", index=False)
    print("predictions.tsv written with", len(output), "pairs:", output["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
