import os
import re
import pandas as pd

PRIMARY = [
    "deposited", "have been submitted", "were submitted", "uploaded", "generated in this study",
    "generated in this work", "generated for this study", "generated during", "produced in this study",
    "reported in this paper", "reported in this study", "made publicly available", "accession number for the",
]

WEAK_PRIMARY = [
    "under accession", "accession number", "accession code", "accession no", "are available",
    "is available", "can be found", "can be accessed", "our data", "this study", "the present study",
    "this paper", "this work", "this article", "this manuscript",
]

TABLE_PRIMARY = ["this study", "this paper", "this work"]

SECONDARY = [
    "download", "obtained from", "retrieved", "acquired from", "sourced from", "collected from",
    "extracted from", "derived from", "published data", "published dataset", "publicly available data",
    "publicly available rna", "publicly available scrna", "publicly available single",
    "publicly available gene", "publicly available transcriptom", "publicly available genom",
    "from publicly available", "of the publicly available", "public data", "public dataset", "reanaly",
    "re-analy", "were used", "was used", "we used", "et al", "were accessed", "datasets used",
    "were included", "was included", "were selected", "was selected", "were collected", "we analysed",
    "we analyzed", "we mined",
]

PREVIOUS = [
    "previously published", "previously described", "previously reported", "previously generated",
    "previously deposited", "previous study", "our previous",
]

POINTS = {"primary": 5, "weak": 1, "secondary": -3, "previous": -5, "citation": -2, "table": -1}


def has_phrase(text, phrases):
    text = text.lower()
    for phrase in phrases:
        if phrase in text:
            return True
    return False


def has_citation(sentence, gse):
    pattern = gse + r"\)?\s*(\[\d+|\(\d+|\d{1,3}\b)"
    return re.search(pattern, sentence) is not None


def sentence_kind(sentence, is_primary):
    is_secondary = has_phrase(sentence, SECONDARY)
    if has_phrase(sentence, PREVIOUS):
        return "previous"
    if is_primary and not is_secondary:
        return "primary"
    if is_secondary and not is_primary:
        return "secondary"
    if has_phrase(sentence, WEAK_PRIMARY) and not is_secondary:
        return "weak"
    return ""


def score_pair(mentions, info):
    found = []
    evidence = {}
    for _, mention in mentions.iterrows():
        sentence = mention["sentence"]
        is_primary = has_phrase(sentence, PRIMARY)
        if mention["where"] == "table" and has_phrase(sentence, TABLE_PRIMARY):
            is_primary = True
        kind = sentence_kind(sentence, is_primary)
        if kind != "":
            found.append(kind)
            if kind not in evidence or "availab" in str(mention["section"]).lower():
                evidence[kind] = sentence
        if mention["where"] == "text" and not is_primary and has_citation(sentence, mention["gse"]):
            found.append("citation")
            if "secondary" not in evidence:
                evidence["secondary"] = sentence
        if mention["where"] == "table" and not is_primary:
            found.append("table")
    score = 0
    for clue in set(found):
        score = score + POINTS[clue]
    if info["gse_count"] >= 5:
        score = score - 2
    if info["year_gap"] >= 3:
        score = score - 2
    if info["year_gap"] <= 0:
        score = score + 1
    confidence = min(0.5 + 0.08 * abs(score), 0.95)
    if score > 0:
        label = "primary"
        best = evidence.get("primary") or evidence.get("weak")
    elif score < 0:
        label = "secondary"
        best = evidence.get("previous") or evidence.get("secondary")
    else:
        label = "unclear"
        best = None
        confidence = 0.5
    if best is None:
        best = mentions.iloc[0]["sentence"]
    return label, round(confidence, 2), best


def main():
    pairs = pd.read_csv("data/pairs.tsv", sep="\t")
    mentions = pd.read_csv("data/mentions.tsv", sep="\t")
    info = pd.read_csv("data/pair_info.tsv", sep="\t").set_index("pair_id")
    rows = []
    for pair_id in pairs["pair_id"]:
        label, confidence, evidence = score_pair(mentions[mentions["pair_id"] == pair_id], info.loc[pair_id])
        rows.append([pair_id, label, confidence, evidence])
    os.makedirs("results", exist_ok=True)
    predictions = pd.DataFrame(rows, columns=["pair_id", "label", "confidence", "evidence"])
    predictions.to_csv("results/rules_predictions.tsv", sep="\t", index=False)
    print("Rules:", predictions["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
