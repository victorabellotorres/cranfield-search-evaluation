# Document Retrieval

An information-retrieval benchmark that builds several document/query
representations — sparse (Binary, TF, TF-IDF, BM25) and dense
(sentence-transformer embeddings) — and evaluates them on the classic
[Cranfield](https://ir.dcs.gla.ac.uk/resources/test_collections/cran/) collection
with standard ranking metrics. Runs are tracked with [MLflow](https://mlflow.org/).

## Representations

**Sparse** (scikit-learn + rank-bm25):

- **Binary** — `CountVectorizer(binary=True)`
- **TF** — raw term counts
- **TF-IDF** — term frequency × inverse document frequency
- **BM25Okapi** — probabilistic weighting with TF saturation and length
  normalisation

**Dense** (Hugging Face sentence-transformers):

- **`nomic-embed-text-v1.5`** — chosen over a 512-token model because the longest
  Cranfield document is 611 words; this model supports up to 8192 tokens, so no
  truncation is needed. The recommended `"query: "` prefix is applied to both
  documents and queries (both with- and without-prefix variants are evaluated).

## Scoring & metrics

Each representation is ranked per query by **cosine similarity** and **Euclidean
distance** (plus direct BM25 scoring) — 11 combinations in total. Averaged over
all 225 queries:

- **Precision@k**, **Recall@k**, **F1@k** for k = 1, 3, 5, 10
- **MRR** (mean reciprocal rank)

## Key findings

- **Dense representations win** across MRR, Precision and F1 — semantic matching
  is highly effective here. The recommended prefix makes no meaningful difference.
- **TF-IDF slightly beats BM25**: Cranfield documents are fairly uniform in
  length, which blunts BM25's length-normalisation advantage.
- **Binary and raw TF are weak** — they lack any mechanism to down-weight common,
  uninformative words.
- Recall rises with k; Precision falls with k, as expected.

Full numbers are in `results/scores.csv`, with metric plots alongside.

## Dataset

The Cranfield collection (1400 aerodynamics documents, 225 queries, relevance
judgments). It is not committed — place it at the project root as:

If you already have a `cranfield.zip` file in the project root, decompress it
from the repository root with:

```bash
unzip cranfield.zip -d .
```

If the archive extracts into a nested folder, move the contents so the final
layout matches this structure:

```
cranfield/
  d/   # 1400 documents (1.txt .. 1400.txt)
  q/   # 225 queries
  r/   # relevance judgments
```

`average_words.sh` is a small helper to compute document-length statistics over
`cranfield/d`.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 src/main.py          # build all representations into representations/
```

Then evaluate and produce the metrics/plots via the notebook:

```bash
jupyter notebook src/evaluate.ipynb
```

View MLflow results:

```bash
mlflow ui --backend-store-uri sqlite:///results/mlflow_tracking/mlflow.db
```

## Layout

```
src/main.py        # builds all document/query representations
src/evaluate.ipynb # ranks, scores, plots, and logs to MLflow
results/           # scores.csv + metric plots
```

## License

[MIT](LICENSE)
