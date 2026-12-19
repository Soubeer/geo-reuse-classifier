import os
import re
import xml.etree.ElementTree as ET
import pandas as pd

PLACES = ["abstract", "ack", "fig", "table-wrap", "ref-list", "fn-group", "back", "front"]
ABBREVIATIONS = ["no.", "nos.", "al.", "Fig.", "vs."]


def collect_text(element):
    parts = [element.text or ""]
    for child in element:
        if child.tag not in ["table-wrap", "fig"]:
            parts.append(collect_text(child))
        parts.append(child.tail or "")
    return " ".join(parts)


def get_text(element):
    text = " ".join(collect_text(element).split())
    text = re.sub(r"\s+([,.;:)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    return text


def split_sentences(text):
    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text)
    sentences = []
    for piece in pieces:
        if sentences and sentences[-1].split()[-1].lstrip("([") in ABBREVIATIONS:
            sentences[-1] = sentences[-1] + " " + piece
        else:
            sentences.append(piece)
    return sentences


def ancestors(element, parents):
    result = []
    while element in parents:
        element = parents[element]
        result.append(element)
    return result


def find_section(element, parents):
    names = []
    for ancestor in reversed(ancestors(element, parents)):
        title = ancestor.find("title")
        if title is not None:
            names.append(get_text(title))
        elif ancestor.tag in PLACES:
            names.append(ancestor.tag)
    return " > ".join(names)


def table_caption(element, parents):
    for ancestor in ancestors(element, parents):
        if ancestor.tag == "table-wrap":
            caption = ancestor.find("caption")
            if caption is None:
                return ""
            return get_text(caption)
    return ""


def find_mentions(xml_path, gse):
    root = ET.parse(xml_path).getroot()
    parents = {}
    for parent in root.iter():
        for child in parent:
            parents[child] = parent
    pattern = re.compile(r"GSE\s?" + gse[3:] + r"(?!\d)")
    mentions = []
    for element in root.iter():
        if element.tag not in ["p", "tr", "ref"]:
            continue
        above = [ancestor.tag for ancestor in ancestors(element, parents)]
        if element.tag == "p" and ("tr" in above or "ref" in above):
            continue
        text = get_text(element)
        if not pattern.search(text):
            continue
        section = find_section(element, parents)
        if element.tag == "tr":
            context = table_caption(element, parents) + " " + text
            mentions.append(["table", section, text, context.strip()])
        elif element.tag == "ref":
            mentions.append(["reference", section, text, text])
        else:
            sentences = split_sentences(text)
            for i, sentence in enumerate(sentences):
                if pattern.search(sentence):
                    before = sentences[i - 1] if i > 0 else ""
                    after = sentences[i + 1] if i + 1 < len(sentences) else ""
                    context = " ".join([before, sentence, after]).strip()
                    mentions.append(["text", section, sentence, context])
    return mentions


def paper_year(xml_path):
    root = ET.parse(xml_path).getroot()
    meta = root.find(".//article-meta")
    years = []
    for date in meta.iter("pub-date"):
        year = date.find("year")
        if year is not None and year.text:
            years.append(int(year.text.strip()))
    return min(years)


def main():
    pairs = pd.read_csv("data/pairs.tsv", sep="\t")
    geo_dates = pd.read_csv("data/geo_dates.tsv", sep="\t")
    rows = []
    info_rows = []
    gse_counts = pairs["gse"].value_counts()
    geo_years = dict(zip(geo_dates["gse"], geo_dates["geo_year"]))
    for _, pair in pairs.iterrows():
        xml_path = os.path.join("data/papers", pair["pmcid"] + ".xml")
        for where, section, sentence, context in find_mentions(xml_path, pair["gse"]):
            rows.append([pair["pair_id"], pair["gse"], pair["pmcid"], where, section, sentence, context])
        year = paper_year(xml_path)
        geo_year = geo_years[pair["gse"]]
        info_rows.append([pair["pair_id"], year, geo_year, year - geo_year, gse_counts[pair["gse"]]])
    columns = ["pair_id", "gse", "pmcid", "where", "section", "sentence", "context"]
    mentions = pd.DataFrame(rows, columns=columns)
    mentions.to_csv("data/mentions.tsv", sep="\t", index=False)
    info_columns = ["pair_id", "paper_year", "geo_year", "year_gap", "gse_count"]
    info = pd.DataFrame(info_rows, columns=info_columns)
    info.to_csv("data/pair_info.tsv", sep="\t", index=False)
    print("Mentions found:", len(mentions))
    print("Pairs with at least one mention:", mentions["pair_id"].nunique(), "of", len(pairs))


if __name__ == "__main__":
    main()
