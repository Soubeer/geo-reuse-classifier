import os
import json
import requests
import pandas as pd

MODEL = "qwen3.5:9b"
OLLAMA_URL = "http://localhost:11434"
ANSWERS_PATH = "results/llm_predictions.tsv"

INSTRUCTIONS = """You read sentences from a scientific paper that mention one GEO dataset, and you decide how this paper uses that dataset.
primary: this paper produced the data and deposited it in GEO. Typical signs: the data "have been deposited", "were submitted", "were generated in this study", "data reported in this paper", or "This study" or "This paper" as the source in a table. A data availability statement such as "the sequencing data are available in GEO under accession X", with no words about downloading, obtaining or reusing, means the paper's own new data, so it is primary, even when it lists several accessions.
secondary: this paper reuses data that already existed. Typical signs: "downloaded", "obtained from", "retrieved", "publicly available datasets were used", "previously published", a citation to another paper next to the accession, or the accession listed among other public datasets that were downloaded or reused. The authors' own older datasets also count as secondary.
unclear: the sentences do not allow a decision. Use this only when really necessary.
Look only at the dataset named below, because the paper may mention other datasets too.
Base your reason only on the sentences given, and do not claim that they say something they do not say.
First write one short sentence with your reason, then give your label, your confidence between 0 and 1, and the number of the sentence that best supports your label."""

ANSWER_FORMAT = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "label": {"type": "string", "enum": ["primary", "secondary", "unclear"]},
        "confidence": {"type": "number"},
        "evidence_number": {"type": "integer"},
    },
    "required": ["reason", "label", "confidence", "evidence_number"],
}


def ollama_is_ready():
    try:
        response = requests.get(OLLAMA_URL + "/api/tags", timeout=5)
    except requests.RequestException:
        print("Ollama is not running, so the LLM step is skipped. Start the Ollama app and run again.")
        return False
    names = [model["name"] for model in response.json()["models"]]
    if MODEL not in names:
        print("The model", MODEL, "is not downloaded. Run: ollama pull", MODEL)
        return False
    return True


def choose_mentions(mentions):
    in_availability = mentions["section"].astype(str).str.lower().str.contains("availab")
    ordered = pd.concat([mentions[in_availability], mentions[~in_availability]])
    return ordered.head(8)


def short_text(mention, gse):
    if len(mention["context"]) <= 700:
        return mention["context"]
    sentence = mention["sentence"]
    position = max(sentence.find(gse), 0)
    start = max(position - 350, 0)
    return sentence[start:start + 700]


def make_question(gse, mentions, info):
    lines = ["Dataset: " + gse]
    lines.append("Paper published in: " + str(info["paper_year"]))
    lines.append("Dataset made public in GEO in: " + str(info["geo_year"]))
    lines.append("Sentences:")
    number = 1
    for _, mention in mentions.iterrows():
        lines.append(str(number) + ". [" + str(mention["section"]) + "] " + short_text(mention, gse))
        number = number + 1
    return "\n".join(lines)


def ask_model(question):
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": question},
        ],
        "format": ANSWER_FORMAT,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": 42},
    }
    response = requests.post(OLLAMA_URL + "/api/chat", json=body, timeout=300)
    return json.loads(response.json()["message"]["content"])


def classify_pair(gse, mentions, info):
    chosen = choose_mentions(mentions)
    question = make_question(gse, chosen, info)
    for attempt in range(2):
        try:
            answer = ask_model(question)
            number = int(answer["evidence_number"])
            if number < 1 or number > len(chosen):
                number = 1
            evidence = chosen.iloc[number - 1]["sentence"]
            confidence = min(max(float(answer["confidence"]), 0), 1)
            return answer["label"], round(confidence, 2), evidence, answer["reason"]
        except (requests.RequestException, KeyError, ValueError, TypeError):
            print("Problem with the answer for", gse, "- trying again")
    return "unclear", 0.0, chosen.iloc[0]["sentence"], ""


def main():
    if not ollama_is_ready():
        return
    pairs = pd.read_csv("data/pairs.tsv", sep="\t")
    mentions = pd.read_csv("data/mentions.tsv", sep="\t")
    info = pd.read_csv("data/pair_info.tsv", sep="\t").set_index("pair_id")
    os.makedirs("results", exist_ok=True)
    if os.path.exists(ANSWERS_PATH):
        answers = pd.read_csv(ANSWERS_PATH, sep="\t")
    else:
        answers = pd.DataFrame(columns=["pair_id", "label", "confidence", "evidence", "reason"])
    done = set(answers["pair_id"])
    rows = answers.values.tolist()
    for i, pair in pairs.iterrows():
        if pair["pair_id"] in done:
            continue
        pair_mentions = mentions[mentions["pair_id"] == pair["pair_id"]]
        label, confidence, evidence, reason = classify_pair(pair["gse"], pair_mentions, info.loc[pair["pair_id"]])
        rows.append([pair["pair_id"], label, confidence, evidence, reason])
        table = pd.DataFrame(rows, columns=["pair_id", "label", "confidence", "evidence", "reason"])
        table.to_csv(ANSWERS_PATH, sep="\t", index=False)
        print("LLM:", i + 1, "of", len(pairs), pair["pair_id"], label)
    print("LLM step finished")


if __name__ == "__main__":
    main()
