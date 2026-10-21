# Core Utility Package (`utils/`)

This package centralizes all shared preprocessing functions, offline dataset loaders, metric calculators (BLEU, Jaccard, MBR utility), intelligent path resolution, and assignment unit test suites utilized across the 13 sequential notebooks.

---

## Directory Architecture

```
utils/
├── __init__.py        # Top-level package exports & public API
├── utils.py           # Core implementation engine, path resolver & NLP helpers
├── utils_nb.py        # Backward-compatibility alias forwarding utils.py
├── w1_unittest.py     # Week 1 NMT with Attention assignment unit tests
├── w4_unittest.py     # Week 4 Reformer Chatbot assignment unit tests
└── README.md          # Package architecture & API reference
```

---

## Core Capabilities & API Reference

### 1. Dynamic Path Resolution (`resolve_path`)
Eliminates broken relative file paths regardless of whether code runs from repository root, subfolders, or Jupyter kernel sessions.
- Automatically normalizes legacy paths (`attraction_db.json`, `ende_32k.subword`, `weights`, `wmt19_src.txt`, etc.) to canonical `data/` subdirectories.
- Inspects root directory, parent directories, and package locations dynamically.

```python
from utils import resolve_path

db_path = resolve_path("attraction_db.json")  # Resolves to: data/features/attraction_db.json
vocab_path = resolve_path("ende_32k.subword")  # Resolves to: data/dictionaries/ende_32k.subword
```

### 2. Automatic Offline NLTK Registration
- Automatically detects and prepends `data/corpora/nltk_data` to `nltk.data.path`.
- Allows instant execution of `stopwords`, `twitter_samples`, `wordnet`, and `punkt` tokenizers in fully air-gapped, offline environments without downloading external data.

### 3. NLP Metrics & Decoding Primitives
- **`jaccard_similarity(candidate, reference)`**: Computes token-level intersection-over-union between candidate and reference token sets.
- **`weighted_avg_overlap(similarity_fn, samples, log_probs)`**: Computes probability-weighted overlap across candidate sentences for Minimum Bayes Risk (MBR) decoding.
- **`bleu_score(reference, candidate)`**: Calculates unigram BLEU precision penalized by brevity penalty (BP) for machine translation evaluation.
- **`get_conversation(file, data)`**: Parses turn-by-turn conversational utterances from Cambridge MultiWOZ dialogue logs.
- **`load_json(directory, file)`**: Safely loads JSON datasets with automatic path resolution.

### 4. Assignment Verification Suites
- **`utils.w1_unittest`**: Full unit test suite validating Assignment 1 (Neural Machine Translation with Attention):
  - `test_input_encoder_fn`
  - `test_pre_attention_decoder_fn`
  - `test_prepare_attention_input`
  - `test_NMTAttn`
  - `test_train_task`
  - `test_next_symbol`
  - `test_sampling_decode`
  - `test_rouge1_similarity`
  - `test_average_overlap`
  - `test_mbr_decode`
- **`utils.w4_unittest`**: Full unit test suite validating Assignment 4 (MultiWOZ Chatbot with Reformer):
  - `test_get_conversation`
  - `test_reversible_layer_forward`
  - `test_reversible_layer_reverse`
  - `test_ReformerLM`
  - `test_tasks`

---

## Usage in Notebooks

To import utilities in any root notebook:

```python
# Import from package
from utils import resolve_path, jaccard_similarity, bleu_score

# Import assignment test suites
from utils import w1_unittest
from utils import w4_unittest
```
