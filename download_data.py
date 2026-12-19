import os
import time
import requests
import pandas as pd

EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


def download_paper(pmcid, folder):
    path = os.path.join(folder, pmcid + ".xml")
    if os.path.exists(path) and os.path.getsize(path) > 5000:
        return
    number = pmcid.replace("PMC", "")
    params = {"db": "pmc", "id": number, "retmode": "xml"}
    for attempt in range(3):
        try:
            text = requests.get(EFETCH_URL, params=params, timeout=60).text
        except requests.RequestException:
            text = ""
        time.sleep(1)
        if len(text) > 5000:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            return
        time.sleep(3)
    print("Could not download", pmcid)


def download_geo_dates(gses, path):
    if os.path.exists(path):
        return
    rows = []
    for start in range(0, len(gses), 100):
        batch = gses[start:start + 100]
        ids = [str(200000000 + int(gse[3:])) for gse in batch]
        params = {"db": "gds", "id": ",".join(ids), "retmode": "json"}
        response = requests.get(ESUMMARY_URL, params=params, timeout=60)
        result = response.json()["result"]
        for uid in result["uids"]:
            record = result[uid]
            rows.append([record["accession"], record["pdat"][:4]])
        time.sleep(1)
    dates = pd.DataFrame(rows, columns=["gse", "geo_year"])
    dates.to_csv(path, sep="\t", index=False)


def main():
    folder = "data/papers"
    os.makedirs(folder, exist_ok=True)
    pairs = pd.read_csv("data/pairs.tsv", sep="\t")
    pmcids = sorted(set(pairs["pmcid"]))
    for i, pmcid in enumerate(pmcids):
        download_paper(pmcid, folder)
        if (i + 1) % 50 == 0:
            print("Papers:", i + 1, "of", len(pmcids))
    download_geo_dates(sorted(set(pairs["gse"])), "data/geo_dates.tsv")
    print("Download finished")


if __name__ == "__main__":
    main()
