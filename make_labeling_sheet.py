import pandas as pd


def mention_text(mentions):
    parts = []
    for _, mention in mentions.iterrows():
        parts.append("[" + str(mention["section"]) + "] " + mention["sentence"])
    return " || ".join(parts)


def main():
    pairs = pd.read_csv("data/pairs.tsv", sep="\t")
    mentions = pd.read_csv("data/mentions.tsv", sep="\t")
    unlabelled = pairs[pairs["label"].isna()]
    sample = unlabelled.sample(n=80, random_state=42).sort_values("pair_id")
    rows = []
    for _, pair in sample.iterrows():
        pair_mentions = mentions[mentions["pair_id"] == pair["pair_id"]]
        link = "https://pmc.ncbi.nlm.nih.gov/articles/" + pair["pmcid"] + "/"
        rows.append([pair["pair_id"], pair["gse"], pair["pmcid"], "", "", link, mention_text(pair_mentions)])
    columns = ["pair_id", "gse", "pmcid", "label", "note", "link", "mentions"]
    sheet = pd.DataFrame(rows, columns=columns)
    sheet.to_csv("data/labeling_sheet.tsv", sep="\t", index=False)
    print("Labelling sheet written with", len(sheet), "pairs")


if __name__ == "__main__":
    main()
