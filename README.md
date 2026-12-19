# GEO reuse classifier

This project decides, for each (paper, GEO dataset) pair, whether the paper is the **primary** use of the dataset (the authors generated and deposited it in this study) or a **secondary** use (the paper analyses a dataset that was published before). If the text does not allow a decision, the label is **unclear**.

## What it does

1. `download_data.py` downloads the full text of every paper from NCBI PMC (E-utilities `efetch`) and the public date of every GEO series (E-utilities `esummary`). Only the accession and the public date are kept from GEO. The PubMed link stored in the GEO record is not used.
2. `extract_mentions.py` finds every sentence, table row and reference that mentions the dataset, together with the section it appears in (for example "Methods > Data availability"). It also stores the paper year, the GEO public year and how many pairs in `pairs.tsv` use the same dataset.
3. `rules.py` labels each pair with phrase rules ("deposited", "generated in this study" against "downloaded from", "previously published", and so on), plus the year gap and the dataset popularity.
4. `ml_model.py` trains a TF-IDF + logistic regression model on the labelled pairs. Labelled pairs get cross-validation predictions, so their scores are honest.
5. `llm.py` asks a local open model (`qwen3.5:9b` through Ollama, cost $0) to label each pair from the same sentences.
6. `evaluate.py` compares the methods on the labelled pairs (accuracy, per-class precision and recall, confusion matrix), combines them by majority vote and writes `predictions.tsv`.

## Labels

- `data/pairs.tsv` holds the 15 example labels from Nick.
- `data/labeling_sheet.csv` holds 80 more pairs that I labelled by hand from the paper text. `make_labeling_sheet.py` chose these 80 pairs at random (seed 42) from the unlabelled pairs, before any rules were written, and I filled in the labels in Excel. It is not part of `run_all.py`.
- `results/labels.tsv` lists every labelled pair with a `labelled_by` column (Nick or Soubeer).
- `results/evaluation.txt` reports every method separately on Nick's 15 examples and on my 80 labels.
- The ML model is trained on all labelled pairs with 5-fold cross-validation, so every labelled pair is scored by a model that did not see it.

## Setup

You need Python 3.10 or newer.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For the LLM step, install Ollama from https://ollama.com, open it, and download the model:

```
ollama pull qwen3.5:9b
```

## One command

```
python run_all.py
```

This writes `predictions.tsv`, `results/evaluation.txt` and `results/labels.tsv`. Downloading the papers takes about 10 minutes the first time, because NCBI allows only a few requests per second. Files that already exist are not downloaded again. The LLM answers are saved in `results/llm_predictions.tsv`, and pairs that are already answered are skipped. Delete that file to ask the model again. If Ollama is not running, the LLM step is skipped and the other methods still run.

## Output

`predictions.tsv` has one row for every pair that did not come with a label: `pair_id`, `label`, `confidence`, `evidence` (the sentence from the paper that supports the label).

## Results

On Nick's 15 examples every method gets 15/15. On my 80 labels: majority vote 71/80, LLM 71/80, rules 68/80, ML 65/80. Full scores are in `results/evaluation.txt`.

## License

MIT, see `LICENSE`.
