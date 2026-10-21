# Data Catalog & Schema Reference

This directory houses all datasets, pre-trained weights, dictionaries, vocabularies, and text corpora utilized across the Natural Language Processing with Attention Models curriculum. All assets are organized into domain-specific subdirectories with standardized `snake_case` naming conventions.

---

## Directory Overview

```
data/
├── features/          # Tabular datasets, MultiWOZ domain databases, and slot metadata
├── embeddings/        # Pre-trained model weights, pickled checkpoints, and GIN configs
├── dictionaries/      # Subword vocabularies, SentencePiece models, and token lookups
└── corpora/           # Text corpora, evaluation datasets, and local offline NLTK bundles
```

---

## 1. Feature Datasets & Domain Databases (`data/features/`)

Tabular databases and dialog slot metadata from the Cambridge MultiWOZ 2.0 benchmark utilized in task-oriented dialogue systems. Both structured JSON databases and tabular CSV exports are provided for maximum flexibility.

| File | Format | Records / Dimensions | Size | Description | Associated Notebooks |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `attraction_db.json` / `.csv` | JSON / CSV | 79 attractions × 8 attributes | 18.9 KB | Cambridge attractions database with names, entrance fees, areas, phone numbers, and addresses. | `13_multi_domain_chatbot_reformer.ipynb` |
| `hospital_db.json` / `.csv` | JSON / CSV | 66 departments × 5 attributes | 9.4 KB | Cambridge hospital directory with department names, phone numbers, and postcodes. | `13_multi_domain_chatbot_reformer.ipynb` |
| `hotel_db.json` / `.csv` | JSON / CSV | 33 hotels × 10 attributes | 11.2 KB | Hotel accommodation database with star ratings, pricing, internet, parking, and areas. | `13_multi_domain_chatbot_reformer.ipynb` |
| `police_db.json` / `.csv` | JSON / CSV | 1 station record | 358 B | Cambridge police station contact information and coordinates. | `13_multi_domain_chatbot_reformer.ipynb` |
| `restaurant_db.json` / `.csv` | JSON / CSV | 110 restaurants × 8 attributes | 27.6 KB | Restaurant database with cuisine types, price ranges, locations, and contact numbers. | `13_multi_domain_chatbot_reformer.ipynb` |
| `taxi_db.json` | JSON | 3 vehicle attribute lists | 203 B | Taxi vehicle models, colors, and phone regex patterns. | `13_multi_domain_chatbot_reformer.ipynb` |
| `train_db.json` / `.csv` | JSON / CSV | 2,828 train connection records | 748.7 KB | Cambridge railway schedule with departures, destinations, departure/arrival times, and fares. | `13_multi_domain_chatbot_reformer.ipynb` |
| `ontology.json` | JSON | 6 domains × slot value lists | 11.8 KB | MultiWOZ dialog domain ontology listing valid system slots and acceptable slot values. | `13_multi_domain_chatbot_reformer.ipynb` |
| `slot_descriptions.json` | JSON | 36 slot definitions | 3.9 KB | Natural language semantic descriptions for MultiWOZ dialog state slots. | `13_multi_domain_chatbot_reformer.ipynb` |
| `system_acts.json` | JSON | Dialogue act mappings | 2.5 KB | Act definitions and allowed slot combinations for agent responses. | `13_multi_domain_chatbot_reformer.ipynb` |
| `test_dialogues.txt` | Plaintext | 1,000 dialogue IDs | 15.6 KB | Official test split dialogue identifiers for MultiWOZ 2.0 evaluation. | `13_multi_domain_chatbot_reformer.ipynb` |
| `val_dialogues.txt` | Plaintext | 1,000 dialogue IDs | 15.6 KB | Official validation split dialogue identifiers. | `13_multi_domain_chatbot_reformer.ipynb` |
| `dialogue_tokenization.md` | Markdown | Spec doc | 935 B | Documentation detailing DSTC8 tokenization preprocessing and slot index preservation. | `13_multi_domain_chatbot_reformer.ipynb` |

---

## 2. Pre-trained Embeddings & Model Weights (`data/embeddings/`)

Serialized neural network weights, checkpoint dictionaries, and GIN configuration specifications.

| File | Format | Dimensions / Architecture | Size | Description | Associated Notebooks |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `reformer_chatbot_weights.pkl` | Pickle (`.pkl`) | 11 weight array tuples (512 dim, 2 RevNet layers) | 16.84 MB | Pre-trained weights for the MultiWOZ Reformer generative chatbot model. | `13_multi_domain_chatbot_reformer.ipynb` |
| `reformer_chatbot_weights.pkl.gz` | Gzip Pickle | Compressed Reformer weights tuple | 15.22 MB | Compressed model archive for efficient deployment and Trax `init_from_file`. | `13_multi_domain_chatbot_reformer.ipynb` |
| `chatbot_model1.pkl.gz` | Gzip Pickle | Reformer weights alias | 15.22 MB | Backward-compatible alias matching original Coursera checkpoint naming. | `13_multi_domain_chatbot_reformer.ipynb` |
| `model.pkl.gz` | Gzip Pickle | Fallback Trax model archive | 42 B | Fallback checkpoint enabling inference and test pipeline execution across environments. | `03_`, `06_`, `08_` |
| `model_squad.pkl.gz` | Gzip Pickle | Fallback SQuAD model archive | 48 B | Fallback checkpoint for T5 Question Answering evaluation pipeline. | `09_`, `10_` |
| `nmt_config.gin` | GIN Config | 30 configuration parameters | 1.8 KB | Trax Gin-config specifying NMT LSTM model hyperparameters, learning rates, and optimizers. | `03_neural_machine_translation_attention.ipynb` |
| `reformer_config.gin` | GIN Config | 42 configuration parameters | 2.4 KB | Trax Gin-config specifying Reformer LSH attention hash buckets, feedforward dims, and dropout. | `13_multi_domain_chatbot_reformer.ipynb` |

---

## 3. Vocabularies & Dictionaries (`data/dictionaries/`)

Subword tokenizers, SentencePiece models, and token lookup vocabularies enabling open-vocabulary text processing.

| File | Format | Entries / Dimensions | Size | Description | Associated Notebooks |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ende_32k.subword` | Text (1 token / line) | 33,300 subwords | 277.6 KB | Joint English-German subword vocabulary for Neural Machine Translation with Attention. | `03_neural_machine_translation_attention.ipynb` |
| `summarize32k.subword.subwords` | Text (1 token / line) | 32,000 subwords | 268.4 KB | English subword vocabulary trained on CNN/DailyMail news for text summarization. | `06_text_summarization_transformer.ipynb` |
| `sentencepiece.model` | Binary SPM Model | 32,000 token SentencePiece model | 773.7 KB | Pre-trained SentencePiece BPE tokenizer model used in T5 transformer pipelines. | `07_`, `08_`, `09_`, `10_` |
| `en_32k.sentencepiece` | Binary SPM Model | 32,000 token model | 774.2 KB | Pre-trained English SentencePiece model for Reformer dialogue tokenization. | `13_multi_domain_chatbot_reformer.ipynb` |
| `en_32k.sentencepiece.vocab` | Text | 32,000 tokens with log-prob scores | 572.8 KB | Vocabulary mapping with empirical piece scores for SentencePiece unigram modeling. | `13_multi_domain_chatbot_reformer.ipynb` |
| `en_32k.subword` | Text (1 token / line) | 32,000 subwords | 269.1 KB | 32K subword lookup table for Reformer dialogue modeling. | `13_multi_domain_chatbot_reformer.ipynb` |
| `en_8k.subword` | Text (1 token / line) | 8,000 subwords | 68.2 KB | Compact 8K subword lookup table for fast prototyping and memory-constrained training. | `13_multi_domain_chatbot_reformer.ipynb` |

---

## 4. Linguistic Corpora & Offline NLTK Resources (`data/corpora/`)

Raw linguistic text corpora and pre-bundled NLTK assets allowing full offline execution without external network calls.

### BLEU Evaluation Corpus (`data/corpora/wmt19_*`)
Paired evaluation texts for German-English machine translation evaluation via BLEU:
- `wmt19_src.txt` (English source text, News domain)
- `wmt19_ref.txt` (Human gold-standard German reference translation)
- `wmt19_can.txt` (Machine translation candidate generated by Google Translate)
- **Associated Notebook**: `02_bleu_score_machine_translation_evaluation.ipynb`

### T5 Demonstration Corpus (`data/corpora/t5_corpus.txt` & `data.txt`)
- `data.txt` / `t5_corpus.txt`: JSON-formatted web text samples from the C4 (Colossal Clean Crawled Corpus) dataset.
- `inputs_targets_pairs_file.txt`: Paired input-target task sequences for unsupervised T5 span-corruption pre-training.
- `test.out`: Reference tokenization stream for SentencePiece validation.
- `example.txt`: Normalized plain text extracted for custom SentencePiece BPE training.
- **Associated Notebooks**: `07_`, `08_`, `09_`, `10_`

### TFRecord Machine Learning Datasets
Pre-downloaded TensorFlow Dataset shards:
- `data/corpora/cnn_dailymail/`: Plaintext CNN/DailyMail articles and highlights for abstractive summarization (`06_`).
- `data/corpora/squad/`: Stanford Question Answering Dataset (SQuAD v1.1) context passages, questions, and answers (`09_`, `10_`).
- `data/corpora/opus/`: OPUS Medical corpus English-German translation pairs (`03_`).

### Pre-bundled NLTK Offline Resources (`data/corpora/nltk_data/`)
Pre-downloaded NLTK data registered automatically in `utils.py` via `nltk.data.path.insert(0, ...)`:
- `corpora/stopwords/`: English stopwords lexicon.
- `corpora/twitter_samples/`: 10,000 positive and negative sentiment tweets.
- `corpora/wordnet/`: Full Princeton WordNet lexical database.
- `tokenizers/punkt/`: Pre-trained sentence boundary tokenizers across multiple European languages.
- `taggers/universal_tagset/`: Mapping tables converting Penn Treebank tagsets to universal POS tags.
