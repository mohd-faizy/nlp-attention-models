<div align="center">
  <img src="assets/banner.png" width="750" alt="Natural Language Processing with Attention Models Banner">
</div>

<h3 align="center">Natural Language Processing with Attention Models</h3>

<p align="center">
  <em>Specialized Implementations in Neural Machine Translation, Multi-Head Self-Attention, Transformers, Transfer Learning (BERT & T5), and Efficient Reformers</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter Notebooks">
  <img src="https://img.shields.io/badge/Trax-Google%20Brain-FF6F00?style=for-the-badge&logo=google&logoColor=white" alt="Google Trax">
  <img src="https://img.shields.io/badge/JAX-Accelerated-0052CC?style=for-the-badge&logo=google&logoColor=white" alt="JAX Accelerated">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/NLTK-NLP%20Preprocessing-154C79?style=for-the-badge&logo=python&logoColor=white" alt="NLTK">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Domain-Attention%20Models%20%26%20Transformers-8A2BE2?style=for-the-badge" alt="Attention Models & Transformers">
  <a href="https://www.coursera.org/account/accomplishments/specialization/VY569JPZ3TZE">
    <img src="https://img.shields.io/badge/Certificate-Verified%20(VY569JPZ3TZE)-0056D2?style=for-the-badge&logo=coursera&logoColor=white" alt="Verified Certificate">
  </a>
</p>

<p align="center">
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-3DA639?style=for-the-badge&logo=opensourceinitiative&logoColor=white" alt="License: MIT">
  </a>
  <img src="https://img.shields.io/badge/Maintenance-Active-brightgreen?style=for-the-badge" alt="Maintenance: Active">
  <a href="https://github.com/mohd-faizy/nlp-attention-model/pulls">
    <img src="https://img.shields.io/badge/PRs-Welcome-2ea44f?style=for-the-badge&logo=github&logoColor=white" alt="PRs Welcome">
  </a>
  <img src="https://img.shields.io/github/repo-size/mohd-faizy/nlp-attention-model?style=for-the-badge&logo=github&color=30363D" alt="Repo Size">
</p>

---

## Table of Contents

- [Repository Overview](#repository-overview)
- [Architecture & Directory Layout](#architecture--directory-layout)
- [Curriculum Index & Learning Path](#curriculum-index--learning-path)
  - [Pedagogical Progression & Milestones](#pedagogical-progression--milestones)
- [Formatted Mathematical Course Notes](#formatted-mathematical-course-notes)
  - [Part 1: Neural Machine Translation & Attention Alignment](#part-1-neural-machine-translation--attention-alignment)
    - [1.1 The Information Bottleneck in Sequence-to-Sequence Models](#11-the-information-bottleneck-in-sequence-to-sequence-models)
    - [1.2 Attention Alignment & Dynamic Context Weighting](#12-attention-alignment--dynamic-context-weighting)
    - [1.3 Encoder-Decoder Architecture with Trax Combinators](#13-encoder-decoder-architecture-with-trax-combinators)
    - [1.4 Minimum Bayes Risk (MBR) Decoding & Translation Consensus](#14-minimum-bayes-risk-mbr-decoding--translation-consensus)
    - [1.5 Machine Translation Evaluation with the BLEU Metric](#15-machine-translation-evaluation-with-the-bleu-metric)
  - [Part 2: Multi-Head Self-Attention & Transformer Decoders](#part-2-multi-head-self-attention--transformer-decoders)
    - [2.1 Sequential Recurrence vs. Parallel Self-Attention](#21-sequential-recurrence-vs-parallel-self-attention)
    - [2.2 Scaled Dot-Product Attention Mechanics & Variance Scaling](#22-scaled-dot-product-attention-mechanics--variance-scaling)
    - [2.3 Causal Autoregressive Lookahead Masking](#23-causal-autoregressive-lookahead-masking)
    - [2.4 Multi-Head Attention Subspaces & Linear Projections](#24-multi-head-attention-subspaces--linear-projections)
    - [2.5 Position-Wise Feedforward Networks & Layer Normalization](#25-position-wise-feedforward-networks--layer-normalization)
    - [2.6 Abstractive News Summarization on CNN/DailyMail](#26-abstractive-news-summarization-on-cnndailymail)
  - [Part 3: Transfer Learning, BERT & T5 Architecture](#part-3-transfer-learning-bert--t5-architecture)
    - [3.1 Open-Vocabulary Subword Tokenization (BPE & SentencePiece)](#31-open-vocabulary-subword-tokenization-bpe--sentencepiece)
    - [3.2 Bidirectional Masked Language Modeling (BERT)](#32-bidirectional-masked-language-modeling-bert)
    - [3.3 Unified Text-to-Text Transfer Transformer (T5)](#33-unified-text-to-text-transfer-transformer-t5)
    - [3.4 Closed-Domain Question Answering with SQuAD](#34-closed-domain-question-answering-with-squad)
  - [Part 4: Reformers, Reversible Networks & Locality Sensitive Hashing](#part-4-reformers-reversible-networks--locality-sensitive-hashing)
    - [4.1 Computational & Memory Bottlenecks in Standard Transformers](#41-computational--memory-bottlenecks-in-standard-transformers)
    - [4.2 Reversible Residual Networks (RevNet)](#42-reversible-residual-networks-revnet)
    - [4.3 Locality Sensitive Hashing (LSH) Attention](#43-locality-sensitive-hashing-lsh-attention)
    - [4.4 Task-Oriented Dialogue Chatbot with Reformer Architecture](#44-task-oriented-dialogue-chatbot-with-reformer-architecture)
- [Core Utility Package (`utils/`)](#core-utility-package-utils)
- [Setup & Installation](#setup--installation)
  - [1. Clone the Repository](#1-clone-the-repository)
  - [2. Configure Virtual Environment](#2-configure-virtual-environment)
  - [3. Install Package Dependencies](#3-install-package-dependencies)
  - [4. Offline NLTK Execution](#4-offline-nltk-execution)
  - [5. Launch Jupyter Environment](#5-launch-jupyter-environment)
- [Certificate & Specialization Credential](#certificate--specialization-credential)
- [License](#license)
- [Connect with Me](#connect-with-me)

---

<a id="repository-overview"></a>

## Repository Overview

This repository includes the complete, production-grade codebase, standardized utilities, and comprehensive theoretical curriculum for **Attention Models in NLP** (Specialization Course 4) created by [DeepLearning.AI](https://www.deeplearning.ai/) and taught by Younes Bensouda Mourri, Åukasz Kaiser, and Eddy Shyu.

This repository includes:

- **Verified Specialization Credential**: [Coursera Verified Specialization Certificate (VY569JPZ3TZE)](https://www.coursera.org/account/accomplishments/specialization/VY569JPZ3TZE)
- **Sequential Jupyter Notebooks (`01_` to `13_`)**: 13 restructured tutorials and programming assignments styled with modern obsidian title cards, gradient section banners, and emerald badges.
- **Dedicated Utility Package (`utils/`)**: A consolidated package providing dynamic path resolution, offline NLTK auto-registration, NLP evaluation metrics, and unit test suites.
- **Domain-Categorized Datasets (`data/`)**: Isolated subdirectories for tabular MultiWOZ features, pre-trained weights, subword vocabularies, and text corpora.
- **Standardized Visual Assets (`assets/`)**: Centralized architectural schematics, neural network diagrams, and attention heatmaps.
- **Zero External Download Dependency**: Completely self-contained and runnable offline with pre-bundled NLTK tokenizers, models, and embeddings.

---

<a id="architecture--directory-layout"></a>
<a id="architecture-directory-layout"></a>

## Architecture & Directory Layout

The repository is organized into a modular, production-ready directory structure separating sequential notebooks, serialized model weights, linguistic corpora, centralized visual assets, and utility modules:

```
.
â”œâ”€â”€ 01_trax_stack_semantics.ipynb                       # [Part 1] Trax stack-oriented combinators (Serial, Select, Residual)
â”œâ”€â”€ 02_bleu_score_machine_translation_evaluation.ipynb  # [Part 1] BLEU score evaluation metric & brevity penalty
â”œâ”€â”€ 03_neural_machine_translation_attention.ipynb       # [Part 1] Assignment 1: English-to-German NMT with Attention & MBR
â”œâ”€â”€ 04_dot_product_and_causal_attention.ipynb           # [Part 2] Scaled dot-product affinity & causal mask mechanics
â”œâ”€â”€ 05_transformer_decoder_architecture.ipynb           # [Part 2] Multi-head attention concatenation & decoder sublayers
â”œâ”€â”€ 06_text_summarization_transformer.ipynb             # [Part 2] Assignment 2: CNN/DailyMail text summarization
â”œâ”€â”€ 07_sentencepiece_and_bpe_tokenization.ipynb         # [Part 3] Byte Pair Encoding (BPE) & SentencePiece tokenizers
â”œâ”€â”€ 08_bert_masked_language_model_loss.ipynb            # [Part 3] Self-supervised BERT Masked Language Model loss
â”œâ”€â”€ 09_t5_text_to_text_transformer.ipynb                # [Part 3] Unified text-to-text transfer transformer primer
â”œâ”€â”€ 10_question_answering_t5_transformer.ipynb          # [Part 3] Assignment 3: SQuAD Question Answering with T5
â”œâ”€â”€ 11_reversible_residual_networks.ipynb               # [Part 4] Reversible Residual Networks (RevNet) without activation caching
â”œâ”€â”€ 12_reformer_locality_sensitive_hashing.ipynb        # [Part 4] Locality Sensitive Hashing (LSH) random angular projection
â”œâ”€â”€ 13_multi_domain_chatbot_reformer.ipynb              # [Part 4] Assignment 4: MultiWOZ task-oriented dialogue agent
â”‚
â”œâ”€â”€ assets/                                             # Publication-quality architectural schematics & plots
â”‚   â”œâ”€â”€ README.md                                       # Detailed catalog of all visual figures & diagrams
â”‚   â”œâ”€â”€ banner.png                                      # Repository header banner
â”‚   â”œâ”€â”€ fig_01_attention_mechanism_overview.png         # Attention alignment between encoder and decoder
â”‚   â”œâ”€â”€ fig_02_seq2seq_information_bottleneck.png       # Information bottleneck in traditional Seq2Seq
â”‚   â”œâ”€â”€ fig_03_nmt_input_encoder.png                    # Stacked LSTM input encoder flow
â”‚   â”œâ”€â”€ fig_04_nmt_pre_attention_decoder.png            # Pre-attention decoder LSTM
â”‚   â”œâ”€â”€ fig_05_neural_machine_translation_model.png     # Full NMT model with attention combiner
â”‚   â”œâ”€â”€ fig_06_scaled_dot_product_attention.png         # Scaled dot-product attention schematic
â”‚   â”œâ”€â”€ fig_07_causal_attention_mask.png                # Lower-triangular causal attention mask
â”‚   â”œâ”€â”€ fig_08_masked_multihead_attention.png           # Multi-head attention projections
â”‚   â”œâ”€â”€ fig_09_transformer_decoder_detail.png           # Decoder sublayer residual normalization detail
â”‚   â”œâ”€â”€ fig_10_transformer_decoder_feedforward.png      # Position-wise feedforward network
â”‚   â”œâ”€â”€ fig_11_transformer_decoder_block.png            # Single Transformer decoder block
â”‚   â”œâ”€â”€ fig_12_transformer_decoder_stack.png            # Stacked multi-layer Transformer decoder
â”‚   â”œâ”€â”€ fig_13_transformer_encoder_decoder_architecture.png # Full Vaswani et al. Transformer architecture
â”‚   â”œâ”€â”€ fig_14_transformer_news_summarization.png       # CNN/DailyMail news summarization sequence format
â”‚   â”œâ”€â”€ fig_15_t5_question_answering_overview.png       # T5 text-to-text question answering pipeline
â”‚   â”œâ”€â”€ fig_16_bert_masked_lm_loss_computation.png      # BERT masked token cross-entropy loss computation
â”‚   â”œâ”€â”€ fig_17_full_transformer_text_to_text.png        # General text-to-text framework architecture
â”‚   â”œâ”€â”€ fig_18_t5_encoder_block.png                     # T5 relative-position encoder block
â”‚   â”œâ”€â”€ fig_19_colab_tpu_setup_step1.png                # TPU accelerator runtime configuration
â”‚   â”œâ”€â”€ fig_20_colab_tpu_setup_step2.png                # High-throughput accelerator allocation
â”‚   â”œâ”€â”€ fig_21_reversible_residual_layers.png           # RevNet dual-stream invertible equations
â”‚   â”œâ”€â”€ fig_22_reversible_transformer_decoder.png       # Reversible Transformer decoder layer
â”‚   â”œâ”€â”€ fig_23_reformer_efficient_architecture.jpg      # Reformer O(L log L) architecture
â”‚   â”œâ”€â”€ fig_24_multiwoz_dialogue_chatbot.jpg            # MultiWOZ task-oriented conversational agent
â”‚   â”œâ”€â”€ attention_lnb_figs/                             # Supplementary dot-product attention slides
â”‚   â””â”€â”€ transformer_decoder_lnb_figs/                   # Supplementary decoder schematics
â”‚
â”œâ”€â”€ data/                                               # Centralized datasets, checkpoints, and corpora
â”‚   â”œâ”€â”€ README.md                                       # Comprehensive schema & dimension catalog
â”‚   â”œâ”€â”€ features/                                       # Tabular databases & dialog slot metadata
â”‚   â”‚   â”œâ”€â”€ attraction_db.json / .csv                   # Cambridge attractions database (79 records)
â”‚   â”‚   â”œâ”€â”€ hospital_db.json / .csv                     # Hospital departments database (66 records)
â”‚   â”‚   â”œâ”€â”€ hotel_db.json / .csv                        # Hotel accommodations database (33 records)
â”‚   â”‚   â”œâ”€â”€ police_db.json / .csv                       # Police station directory (1 record)
â”‚   â”‚   â”œâ”€â”€ restaurant_db.json / .csv                   # Restaurant database (110 records)
â”‚   â”‚   â”œâ”€â”€ taxi_db.json                                # Taxi vehicle attributes and phone specs
â”‚   â”‚   â”œâ”€â”€ train_db.json / .csv                        # Train connection timetables (2,828 records)
â”‚   â”‚   â”œâ”€â”€ ontology.json                               # MultiWOZ dialog domain ontology
â”‚   â”‚   â”œâ”€â”€ slot_descriptions.json                      # Dialog state slot semantic descriptions
â”‚   â”‚   â”œâ”€â”€ system_acts.json                            # System dialogue acts and allowed slot mappings
â”‚   â”‚   â”œâ”€â”€ test_dialogues.txt                          # MultiWOZ test split dialogue IDs
â”‚   â”‚   â”œâ”€â”€ val_dialogues.txt                           # MultiWOZ validation split dialogue IDs
â”‚   â”‚   â””â”€â”€ dialogue_tokenization.md                    # DSTC8 slot index tokenization specification
â”‚   â”œâ”€â”€ embeddings/                                     # Serialized weights & model checkpoints
â”‚   â”‚   â”œâ”€â”€ reformer_chatbot_weights.pkl                # Pre-trained MultiWOZ Reformer weights (16.8 MB)
â”‚   â”‚   â”œâ”€â”€ reformer_chatbot_weights.pkl.gz             # Compressed Reformer weights (15.2 MB)
â”‚   â”‚   â”œâ”€â”€ chatbot_model1.pkl.gz                       # Checkpoint alias for Trax init_from_file
â”‚   â”‚   â”œâ”€â”€ model.pkl.gz                                # Fallback Transformer checkpoint archive
â”‚   â”‚   â”œâ”€â”€ model_squad.pkl.gz                          # Fallback T5 SQuAD checkpoint archive
â”‚   â”‚   â”œâ”€â”€ nmt_config.gin                              # NMT LSTM model Trax Gin-configuration
â”‚   â”‚   â””â”€â”€ reformer_config.gin                         # Reformer LSH attention Gin-configuration
â”‚   â”œâ”€â”€ dictionaries/                                   # Subword vocabularies & SentencePiece models
â”‚   â”‚   â”œâ”€â”€ ende_32k.subword                            # German-English 32K subwords for NMT (33.3K tokens)
â”‚   â”‚   â”œâ”€â”€ summarize32k.subword.subwords               # CNN/DailyMail 32K subwords for summarization
â”‚   â”‚   â”œâ”€â”€ sentencepiece.model                         # Pre-trained SentencePiece BPE tokenizer model
â”‚   â”‚   â”œâ”€â”€ en_32k.sentencepiece                        # 32K English SentencePiece model for Reformer
â”‚   â”‚   â”œâ”€â”€ en_32k.sentencepiece.vocab                  # SentencePiece token log-probabilities
â”‚   â”‚   â”œâ”€â”€ en_32k.subword                              # 32K English subword vocabulary
â”‚   â”‚   â””â”€â”€ en_8k.subword                               # 8K compact subword vocabulary
â”‚   â””â”€â”€ corpora/                                        # Raw text corpora & offline NLTK bundles
â”‚       â”œâ”€â”€ wmt19_src.txt                               # WMT19 English evaluation source text
â”‚       â”œâ”€â”€ wmt19_ref.txt                               # WMT19 German human reference translation
â”‚       â”œâ”€â”€ wmt19_can.txt                               # WMT19 German machine translation candidate
â”‚       â”œâ”€â”€ data.txt / t5_corpus.txt                    # C4 web text sample JSON corpus
â”‚       â”œâ”€â”€ inputs_targets_pairs_file.txt               # Unsupervised T5 span corruption pairs
â”‚       â”œâ”€â”€ test.out                                    # SentencePiece validation stream
â”‚       â”œâ”€â”€ cnn_dailymail/                              # CNN/DailyMail TFRecord shards
â”‚       â”œâ”€â”€ squad/                                      # SQuAD v1.1 question answering TFRecords
â”‚       â”œâ”€â”€ opus/                                       # OPUS Medical translation TFRecords
â”‚       â””â”€â”€ nltk_data/                                  # Offline NLTK resources (stopwords, punkt, wordnet)
â”‚
â”œâ”€â”€ utils/                                              # Consolidated Python utilities & test package
â”‚   â”œâ”€â”€ __init__.py                                     # Public API exports & package initialization
â”‚   â”œâ”€â”€ utils.py                                        # Core preprocessing, metrics & path resolution
â”‚   â”œâ”€â”€ utils_nb.py                                     # Backward-compatible wrapper module
â”‚   â”œâ”€â”€ w1_unittest.py                                  # Week 1 NMT with Attention assignment unit tests
â”‚   â”œâ”€â”€ w4_unittest.py                                  # Week 4 Reformer Chatbot assignment unit tests
â”‚   â””â”€â”€ README.md                                       # Package architecture & API reference
â”‚
â”œâ”€â”€ example.txt                                         # Normalized text for BPE tokenizer training
â”œâ”€â”€ requirements.txt                                    # Production dependencies specification
â”œâ”€â”€ .gitignore                                          # Git ignore specifications
â””â”€â”€ LICENSE                                             # MIT License
```

---

<a id="curriculum-index--learning-path"></a>
<a id="curriculum-index-learning-path"></a>

## Curriculum Index & Learning Path

| Notebook | Primary Topic | Dataset / Resource |
| :--- | :--- | :--- |
| [`01_trax_stack_semantics.ipynb`](01_trax_stack_semantics.ipynb) | Trax Stack Operations (`Serial`, `Select`, `Residual`) | Synthetic Stack Tensors |
| [`02_bleu_score_machine_translation_evaluation.ipynb`](02_bleu_score_machine_translation_evaluation.ipynb) | BLEU Metric, Modified N-gram Precision, Brevity Penalty | `data/corpora/wmt19_*` |
| [`03_neural_machine_translation_attention.ipynb`](03_neural_machine_translation_attention.ipynb) | Neural Machine Translation with LSTM Attention & MBR Decoding | `data/corpora/opus/`, `ende_32k.subword` |
| [`04_dot_product_and_causal_attention.ipynb`](04_dot_product_and_causal_attention.ipynb) | Scaled Dot-Product Affinity & Causal Lookahead Masks | Key-Query Attention Tensors |
| [`05_transformer_decoder_architecture.ipynb`](05_transformer_decoder_architecture.ipynb) | Transformer Decoder Sublayers & Multi-Head Projections | Trax Combinator Pipelines |
| [`06_text_summarization_transformer.ipynb`](06_text_summarization_transformer.ipynb) | Abstractive Text Summarization with Autoregressive Transformers | `data/corpora/cnn_dailymail/` |
| [`07_sentencepiece_and_bpe_tokenization.ipynb`](07_sentencepiece_and_bpe_tokenization.ipynb) | Subword Tokenization, Byte Pair Encoding & SentencePiece | `data/corpora/data.txt` (C4), `example.txt` |
| [`08_bert_masked_language_model_loss.ipynb`](08_bert_masked_language_model_loss.ipynb) | Self-Supervised Masked Language Modeling Loss in BERT | Masked Sentinel Tensors |
| [`09_t5_text_to_text_transformer.ipynb`](09_t5_text_to_text_transformer.ipynb) | Unified Text-to-Text Framework & Relative Position Biases | SQuAD Context Samples |
| [`10_question_answering_t5_transformer.ipynb`](10_question_answering_t5_transformer.ipynb) | Closed-Domain Question Answering with Transformer T5 | `data/corpora/squad/` |
| [`11_reversible_residual_networks.ipynb`](11_reversible_residual_networks.ipynb) | Reversible Residual Networks (RevNet) Forward & Inverse Step | Invertible Vector Streams |
| [`12_reformer_locality_sensitive_hashing.ipynb`](12_reformer_locality_sensitive_hashing.ipynb) | Locality Sensitive Hashing (LSH) & Chunked Attention | Angular Hash Projections |
| [`13_multi_domain_chatbot_reformer.ipynb`](13_multi_domain_chatbot_reformer.ipynb) | Task-Oriented Dialogue Chatbot with Reformer Architecture | `data/features/*_db.json`, `weights` |

<a id="pedagogical-progression--milestones"></a>
<a id="pedagogical-progression-milestones"></a>

#### Pedagogical Progression & Milestones

- **Part 1 â€” Neural Machine Translation & Attention Alignment**:
  - Overcome the Seq2Seq fixed-length representation bottleneck through dynamic, token-specific attention weighting.
  - Master Trax stack-oriented combinators (`Serial`, `Select`, `Residual`, `Parallel`) for encoder-decoder models.
  - Implement and evaluate Minimum Bayes Risk (MBR) decoding with Jaccard and ROUGE overlap utility.
  - Quantify translation quality using modified n-gram precision and brevity penalties in the BLEU metric.
- **Part 2 â€” Multi-Head Self-Attention & Transformer Decoders**:
  - Eliminate sequential recurrence bottlenecks via scaled dot-product attention parallelized across token positions.
  - Prevent future token lookahead using causal lower-triangular attention masks ($-\infty$ logit injection).
  - Construct multi-head projections allowing models to jointly attend to heterogeneous representation subspaces.
  - Build an end-to-end abstractive summarizer on CNN/DailyMail news corpora with position-wise feedforward networks and layer normalization.
- **Part 3 â€” Transfer Learning, BERT & T5 Architecture**:
  - Resolve out-of-vocabulary (OOV) tokens with byte-level SentencePiece subword tokenization and NFKC normalization.
  - Implement bidirectional masked language modeling (MLM) objectives with cross-entropy loss over masked sentinel positions.
  - Unify disparate NLP tasks (summarization, QA, translation) into a standardized string-to-string text transfer framework.
  - Build a closed-domain question answering pipeline on the SQuAD benchmark using relative position embeddings.
- **Part 4 â€” Reformers, Reversible Networks & Locality Sensitive Hashing**:
  - Mitigate quadratic time $\mathcal{O}(L^2)$ and linear depth memory $\mathcal{O}(N \cdot L \cdot d)$ bottlenecks limiting context windows.
  - Implement Reversible Residual Networks (RevNet) reconstructing backward activations analytically with $\mathcal{O}(1)$ memory.
  - Accelerate nearest-neighbor attention using Locality Sensitive Hashing (LSH) random angular projections and chunked sorting to $\mathcal{O}(L \log L)$.
  - Train an end-to-end task-oriented conversational agent on the multi-domain Cambridge MultiWOZ benchmark.

---

<a id="formatted-mathematical-course-notes"></a>

## Formatted Mathematical Course Notes

<a id="part-1-neural-machine-translation--attention-alignment"></a>
<a id="part-1-neural-machine-translation-attention-alignment"></a>
<a id="week-1-neural-machine-translation-with-attention"></a>

### Part 1: Neural Machine Translation & Attention Alignment

<a id="11-the-information-bottleneck-in-sequence-to-sequence-models"></a>

#### 1.1 The Information Bottleneck in Sequence-to-Sequence Models

- **Fixed-Length Context Representation**: In standard recurrent Seq2Seq architectures, an input encoder compresses an arbitrary-length source sequence $(x_1, \dots, x_{T_x})$ into a single fixed-dimensional context vector $v$:
  $$h_t = \text{LSTM}_{\text{enc}}(x_t, h_{t-1})$$
  $$v = h_{T_x}$$
- **Information Bottleneck Phenomenon**: Forcing an entire sentence into a static vector $v \in \mathbb{R}^d$ creates a severe information bottleneck. As sentence length surpasses 20 words, earlier tokens suffer exponential gradient decay and their semantic contribution to $v$ diminishes significantly.
- **Degradation Curve**: Empirical translation quality (measured by BLEU) drops steeply on complex compound sentences, long clauses, and documents with inverted word orders.

<p align="center">
  <img src="assets/fig_02_seq2seq_information_bottleneck.png" alt="Seq2Seq Bottleneck" width="60%">
</p>

<a id="12-attention-alignment--dynamic-context-weighting"></a>

#### 1.2 Attention Alignment & Dynamic Context Weighting

- **Dynamic Token-Specific Context Vectors**: Rather than relying on a static summary vector $v$, the attention mechanism computes a customized context vector $c_i$ for each decoder step $i$ as a weighted linear combination of all encoder hidden states $\{h_j\}_{j=1}^{T_x}$:
  $$c_i = \sum_{j=1}^{T_x} \alpha_{ij} h_j$$
- **Softmax Alignment Probability Simplex**: The scalar alignment weight $\alpha_{ij}$ quantifies the semantic relevance between decoder hidden state $s_{i-1}$ and encoder annotation $h_j$:
  $$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{T_x} \exp(e_{ik})}, \quad \sum_{j=1}^{T_x} \alpha_{ij} = 1$$
- **Score Formulations Comparison**:
  - **Additive Attention (Bahdanau et al., 2014)**:
    $$e_{ij} = v_a^\top \tanh(W_a s_{i-1} + U_a h_j)$$
    - Uses a multi-layer perceptron with non-linear $\tanh$ activation to score state compatibility.
    - Highly expressive but computationally demanding due to intermediate projection matrices $W_a$ and $U_a$.
  - **Scaled Dot-Product / Multiplicative Attention (Luong et al., 2015)**:
    $$e_{ij} = \frac{s_{i-1}^\top W_a h_j}{\sqrt{d_k}}$$
    - Directly projects states into a shared space and computes bilinear dot products.
    - Optimized for matrix hardware accelerator operations (BLAS / GPU / TPU cores).

<p align="center">
  <img src="assets/fig_01_attention_mechanism_overview.png" alt="Attention Mechanism Overview" width="70%">
</p>

<a id="13-encoder-decoder-architecture-with-trax-combinators"></a>

#### 1.3 Encoder-Decoder Architecture with Trax Combinators

- **Input Encoder Pipeline**: 
  - Token indices pass through an embedding layer of vocabulary size $|V_{\text{src}}| = 33,300$ and embedding dimension $d_{\text{model}} = 1024$.
  - Stacked bidirectional LSTM layers process embeddings into rich sequence representations $\{h_1, \dots, h_{T_x}\}$, functioning simultaneously as Keys ($K$) and Values ($V$) for attention.
- **Pre-Attention Decoder Pipeline**:
  - Shift-Right Layer (`tl.ShiftRight(1)`) prepends the start-of-sequence delimiter (`<SOS>`) to target tokens for Teacher Forcing during training.
  - Target embeddings pass through a decoder LSTM layer to produce Query vectors ($Q = s_{i-1}$).
- **Attention Combiner & Selection**:
  - `tl.Select([0, 1, 0, 1])` duplicates input and decoder tensors across execution streams.
  - `tl.Parallel` executes encoder and pre-attention decoder streams simultaneously.
  - `tl.PrepareAttentionInput` constructs standardized query, key, value, and mask tensors.
  - `tl.PureAttention` performs attention routing and adds residual connections via `tl.Add`.
- **Output Projection & Loss**:
  - Context and decoder activations pass through final LSTM layers and a dense classification head projecting to $|V_{\text{tgt}}|$.
  - `tl.LogSoftmax` outputs log-probabilities evaluated by Cross-Entropy loss.

<p align="center">
  <img src="assets/fig_03_nmt_input_encoder.png" alt="NMT Input Encoder" width="45%">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/fig_04_nmt_pre_attention_decoder.png" alt="Pre-Attention Decoder" width="45%">
</p>

<p align="center">
  <img src="assets/fig_05_neural_machine_translation_model.png" alt="Full Neural Machine Translation Model" width="80%">
</p>

<a id="14-minimum-bayes-risk-mbr-decoding--translation-consensus"></a>

#### 1.4 Minimum Bayes Risk (MBR) Decoding & Translation Consensus

- **Failure Modes of Greedy & Beam Search**: Greedy argmax decoding ($\hat{y}_t = \arg\max P(y_t \mid y_{<t})$) frequently settles into generic local optima, repetitive phrases, and high-frequency clichÃ©s that lack natural linguistic nuance.
- **Minimum Bayes Risk Objective**: MBR decoding generates $N$ candidate translation hypotheses $\mathcal{H} = \{y^{(1)}, \dots, y^{(N)}\}$ via stochastic temperature sampling, then selects the hypothesis $y^*$ that maximizes expected utility (consensus similarity) over all alternative hypotheses:
  $$y^* = \arg\max_{y \in \mathcal{H}} \sum_{y' \in \mathcal{H}} P(y') \, \text{Utility}(y, y')$$
- **Utility Functions**:
  - **Jaccard Token Overlap**:
    $$\text{Jaccard}(A, B) = \frac{|A \cap B|}{|A \cup B|}$$
  - **ROUGE-1 Unigram Recall**:
    $$\text{ROUGE-1}(A, B) = \frac{\sum_{\text{tok} \in A} \min(\text{count}_A(\text{tok}), \text{count}_B(\text{tok}))}{|A|}$$
- **Empirical Consensus Selection**: The candidate exhibiting the highest weighted average overlap represents the centroid translation, maximizing semantic reliability and minimizing translation risk.

<a id="15-machine-translation-evaluation-with-the-bleu-metric"></a>

#### 1.5 Machine Translation Evaluation with the BLEU Metric

- **Modified N-Gram Precision ($p_n$)**: Rather than counting raw candidate n-gram matches, BLEU clips matching counts by the maximum occurrences found in any reference translation, preventing repetitive spam generation (e.g., `"the the the the"`):
  $$p_n = \frac{\sum_{C \in \{\text{cand}\}} \sum_{n\text{-gram} \in C} \text{Count}_{\text{clip}}(n\text{-gram})}{\sum_{C \in \{\text{cand}\}} \sum_{n\text{-gram} \in C} \text{Count}(n\text{-gram})}$$
- **Brevity Penalty (BP)**: Punishes candidates whose length $c$ is shorter than reference length $r$:
  $$\text{BP} = \begin{cases} 1 & \text{if } c > r \\ \exp\left(1 - \frac{r}{c}\right) & \text{if } c \le r \end{cases}$$
- **Geometric Mean Aggregation**:
  $$\text{BLEU} = \text{BP} \cdot \exp\left( \sum_{n=1}^N w_n \log p_n \right)$$
  - Typically evaluated with uniform weights $w_n = 1/4$ for unigrams, bigrams, trigrams, and 4-grams ($N=4$).

---

<a id="part-2-multi-head-self-attention--transformer-decoders"></a>
<a id="part-2-multi-head-self-attention-transformer-decoders"></a>
<a id="week-2-transformers--multi-head-attention"></a>

### Part 2: Multi-Head Self-Attention & Transformer Decoders

<a id="21-sequential-recurrence-vs-parallel-self-attention"></a>

#### 2.1 Sequential Recurrence vs. Parallel Self-Attention

- **Recurrence Time-Step Dependency**: Recurrent architectures compute hidden states sequentially ($h_t = f(h_{t-1}, x_t)$). Computing step $t$ strictly requires step $t-1$, which enforces an unavoidable $\mathcal{O}(L)$ sequential computation path across sequence length $L$.
- **The Self-Attention Revolution (Vaswani et al., 2017)**: The Transformer completely eliminates recurrence in favor of self-attention. Every token directly attends to every other token in $\mathcal{O}(1)$ sequential operations, unlocking massively parallel distributed matrix operations across GPU/TPU clusters.
- **Maximum Path Length**: Shortens the maximum gradient propagation distance between any two input positions to $\mathcal{O}(1)$, eliminating temporal vanishing gradients entirely.

<p align="center">
  <img src="assets/fig_13_transformer_encoder_decoder_architecture.png" alt="Transformer Architecture" width="55%">
</p>

<a id="22-scaled-dot-product-attention-mechanics--variance-scaling"></a>

#### 2.2 Scaled Dot-Product Attention Mechanics & Variance Scaling

- **Attention Matrix Formulation**: Given packed query matrix $Q \in \mathbb{R}^{L_Q \times d_k}$, key matrix $K \in \mathbb{R}^{L_K \times d_k}$, and value matrix $V \in \mathbb{R}^{L_V \times d_v}$:
  $$\text{Attention}(Q, K, V) = \text{Softmax}\left( \frac{Q K^\top}{\sqrt{d_k}} + M \right) V$$
- **Geometric Semantics of Q, K, and V**:
  - **Query ($Q$)**: What the current token position is looking for.
  - **Key ($K$)**: What kind of information each token contains.
  - **Value ($V$)**: The actual content payload delivered when a match occurs.
- **Mathematical Derivation of $\frac{1}{\sqrt{d_k}}$ Scaling Factor**:
  - Assume vector components $q_i, k_i$ are independent random variables with zero mean and unit variance: $\mathbb{E}[q_i] = 0$, $\text{Var}(q_i) = 1$.
  - The scalar dot product is $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$.
  - Expected value: $\mathbb{E}[q \cdot k] = \sum_{i=1}^{d_k} \mathbb{E}[q_i]\mathbb{E}[k_i] = 0$.
  - Variance:
    $$\text{Var}(q \cdot k) = \sum_{i=1}^{d_k} \text{Var}(q_i k_i) = \sum_{i=1}^{d_k} \left( \mathbb{E}[q_i^2]\mathbb{E}[k_i^2] - (\mathbb{E}[q_i]\mathbb{E}[k_i])^2 \right) = \sum_{i=1}^{d_k} (1 \cdot 1 - 0) = d_k$$
  - For large $d_k$ (e.g., $d_k = 64$ or $128$), dot products grow to magnitudes proportional to $\sqrt{d_k} \approx 8 - 11$.
  - Pushing large values into $\text{Softmax}$ concentrates all probability mass onto a single token, resulting in near-zero gradients $\frac{\partial \text{Softmax}_i}{\partial z_j} \approx 0$ that stall gradient descent.
  - Dividing by $\sqrt{d_k}$ normalizes variance strictly back to $1.0$, preserving healthy gradient flow.

<p align="center">
  <img src="assets/fig_06_scaled_dot_product_attention.png" alt="Scaled Dot-Product Attention" width="40%">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/fig_07_causal_attention_mask.png" alt="Causal Mask" width="45%">
</p>

<a id="23-causal-autoregressive-lookahead-masking"></a>

#### 2.3 Causal Autoregressive Lookahead Masking

- **Autoregressive Factorization**: Generative decoders model joint probability autoregressively: $P(y_1, \dots, y_T) = \prod_{t=1}^T P(y_t \mid y_{<t})$.
- **Information Leakage Prevention**: When training in parallel across all time-steps simultaneously, token $i$ must be strictly prevented from attending to future tokens $j > i$.
- **Negative Infinity Mask Addition**: A lower-triangular mask matrix $M$ is injected into the pre-softmax affinity matrix:
  $$M_{ij} = \begin{cases} 0 & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases}$$
- **Zero Probability Invariant**: Because $\exp(-\infty) = 0$, attention weights for future token coordinates evaluate to exact mathematical zeros:
  $$\alpha_{ij} = \frac{\exp(e_{ij} + M_{ij})}{\sum_{k=1}^L \exp(e_{ik} + M_{ik})} = 0 \quad (\forall j > i)$$

<a id="24-multi-head-attention-subspaces--linear-projections"></a>

#### 2.4 Multi-Head Attention Subspaces & Linear Projections

- **Single Head Expressivity Bottleneck**: A single attention head averages all semantic relationships into a single distribution, preventing the model from simultaneously tracking syntactic agreement, antecedent coreference, and lexical semantic affinity.
- **Subspace Decomposition**: Multi-Head Attention linearly projects Queries, Keys, and Values $H$ times into lower-dimensional subspaces of dimension $d_k = d_v = d_{\text{model}} / H$:
  $$\text{head}_h = \text{Attention}(Q W_h^Q, K W_h^K, V W_h^V)$$
- **Concatenation & Output Mixing**:
  $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_H) W^O$$
  - $W_h^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_h^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_h^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$
  - $W^O \in \mathbb{R}^{H d_v \times d_{\text{model}}}$
- **Computational Parity**: By choosing $d_k = d_{\text{model}} / H$, total computational complexity and parameter count match single-head attention with full dimensionality.

<p align="center">
  <img src="assets/fig_08_masked_multihead_attention.png" alt="Masked Multi-Head Attention" width="48%">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/fig_09_transformer_decoder_detail.png" alt="Transformer Decoder Detail" width="45%">
</p>

<a id="25-position-wise-feedforward-networks--layer-normalization"></a>

#### 2.5 Position-Wise Feedforward Networks & Layer Normalization

- **Position-Wise Feedforward Network (FFN)**: Each position is transformed identically and independently through a two-layer feedforward network with non-linear activation:
  $$\text{FFN}(x) = \max(0, x W_1 + b_1) W_2 + b_2$$
  - Inner projection expands dimensionality: $d_{\text{ff}} = 4 \times d_{\text{model}}$ (e.g., $1024 \rightarrow 4096 \rightarrow 1024$).
  - FastGelu or ReLU activation introduces non-linear feature combinations.
- **Residual Connections & Deep Gradient Highways**:
  $$x_{\text{sub}} = x + \text{Sublayer}(x)$$
  - Directly propagates gradients back through deep stacks without attenuation.
- **Layer Normalization (LayerNorm)**:
  $$\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta$$
  - Computes mean $\mu$ and variance $\sigma^2$ across the hidden dimension $d_{\text{model}}$ for each token independently, eliminating batch-size dependencies.

<p align="center">
  <img src="assets/fig_10_transformer_decoder_feedforward.png" alt="Decoder Feedforward Network" width="42%">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/fig_11_transformer_decoder_block.png" alt="Transformer Decoder Block" width="42%">
</p>

<a id="26-abstractive-news-summarization-on-cnndailymail"></a>

#### 2.6 Abstractive News Summarization on CNN/DailyMail

- **Unified Sequence Concatenation**: Articles and summary highlights are formatted into a unified single autoregressive sequence:
  $$\text{Input Stream} = [\text{Article Tokens}] \oplus [\text{Separator Token}] \oplus [\text{Summary Tokens}] \oplus [\text{EOS Token}]$$
- **Causal Language Model (LM) Loss Masking**: Loss computation is masked over article tokens and evaluated exclusively over generated summary positions.
- **Bucketing & Batch Padding Optimization**: Sequences of similar lengths are grouped into discrete length buckets, reducing padded token overhead by up to 75%.
- **Greedy & Temperature-Controlled Inference**: Autoregressively generates abstractive summaries token-by-token until the `<EOS>` token is emitted.

<p align="center">
  <img src="assets/fig_14_transformer_news_summarization.png" alt="Transformer News Summarization" width="65%">
</p>

---

<a id="part-3-transfer-learning-bert--t5-architecture"></a>
<a id="part-3-transfer-learning-bert-t5-architecture"></a>
<a id="week-3-transfer-learning-bert--t5"></a>

### Part 3: Transfer Learning, BERT & T5 Architecture

<a id="31-open-vocabulary-subword-tokenization-bpe--sentencepiece"></a>

#### 3.1 Open-Vocabulary Subword Tokenization (BPE & SentencePiece)

- **The Out-of-Vocabulary (OOV) Dilemma**: Traditional word-level vocabularies replace unseen words with `<UNK>`, losing vital named entities and technical terms. Character-level tokenization eliminates `<UNK>` but results in 5â€“10Ã— longer sequences and loses semantic word-boundary priors.
- **Byte Pair Encoding (BPE)**:
  - Initializes vocabulary with all unique base characters.
  - Iteratively counts all adjacent token pairs and merges the pair $(c_i, c_{i+1})$ with the highest empirical frequency:
    $$P(\text{pair}) = \frac{\text{count}(c_i, c_{i+1})}{\sum_{j} \text{count}(c_j, c_{j+1})}$$
  - Decomposes rare words into interpretable subword stems (e.g., `"tokenization"` $\rightarrow$ `["token", "ization"]`).
- **SentencePiece & Lossless Reversibility**:
  - Treats input strings as raw byte streams where whitespace is explicitly preserved as a special subword piece character `_` (U+2581).
  - Guarantees lossless reconstruction without language-specific pre-tokenization rules:
    $$\text{Detokenize}(\text{Tokenize}(S)) \equiv S$$
  - **NFKC Unicode Normalization**: Normalizes typographic variations, full-width characters, and ligatures into canonical Unicode representations.

<a id="32-bidirectional-masked-language-modeling-bert"></a>

#### 3.2 Bidirectional Masked Language Modeling (BERT)

- **Bidirectional vs. Unidirectional Context**: Unlike left-to-right autoregressive models (GPT) or right-to-left models, BERT (Devlin et al., 2018) conditions self-attention bidirectionally across both past and future contexts simultaneously in every layer.
- **The 80/10/10 Token Corruption Strategy**: Corrupts 15% of all input tokens uniformly at random:
  - **80%** replaced with the special sentinel token `[MASK]`.
  - **10%** replaced with an arbitrary random vocabulary token (preventing representation skew).
  - **10%** kept unchanged (biasing representations toward true token contexts).
- **Masked Cross-Entropy Loss**:
  $$\mathcal{L}_{\text{MLM}}(\theta) = - \sum_{i \in \mathcal{M}} \log P(x_i \mid \tilde{X}; \theta)$$
  - $\mathcal{M}$: Set of corrupted token positions.
  - $\tilde{X}$: Corrupted input token sequence.
  - Exclusively penalizes predictions over masked tokens, preserving computation budget.

<p align="center">
  <img src="assets/fig_16_bert_masked_lm_loss_computation.png" alt="BERT Masked LM Loss Computation" width="60%">
</p>

<a id="33-unified-text-to-text-transfer-transformer-t5"></a>

#### 3.3 Unified Text-to-Text Transfer Transformer (T5)

- **The Text-to-Text Unification Paradigm (Raffel et al., 2020)**: Formulates every NLP problemâ€”whether classification, regression, translation, or extractive QAâ€”as an identical text-in, text-out sequence generation task.
  - **Machine Translation**: `"translate English to German: The weather is sunny."` $\rightarrow$ `"Das Wetter ist sonnig."`
  - **Document Classification**: `"sst2 sentence: An extraordinary achievement in cinema."` $\rightarrow$ `"positive"`
  - **Question Answering**: `"question: Where is the Louvre? context: The Louvre is a museum in Paris."` $\rightarrow$ `"Paris"`
- **Span-Corruption Objective on C4**: Replaces contiguous spans of tokens with unique sentinel tokens (`<extra_id_0>`, `<extra_id_1>`, ...). The decoder target contains only the missing spans:
  $$\text{Input: } \text{"The } \langle\text{extra\_id\_0}\rangle \text{ sat on the } \langle\text{extra\_id\_1}\rangle \text{."}$$
  $$\text{Target: } \langle\text{extra\_id\_0}\rangle \text{ cute kitten } \langle\text{extra\_id\_1}\rangle \text{ cozy mat }\langle\text{extra\_id\_2}\rangle$$
- **Relative Position Embeddings**:
  - Replaces static absolute sinusoidal positions with learnable scalar bias offsets $b_{i-j}$ added directly to attention logits:
    $$\text{Attention}(Q, K, V) = \text{Softmax}\left( \frac{QK^\top}{\sqrt{d_k}} + R \right) V, \quad R_{ij} = b_{i-j}$$
  - Logarithmically buckets distances beyond 8 tokens up to a maximum distance of 128, allowing the model to extrapolate across long passages effortlessly.

<p align="center">
  <img src="assets/fig_15_t5_question_answering_overview.png" alt="T5 Question Answering Overview" width="60%">
</p>

<p align="center">
  <img src="assets/fig_17_full_transformer_text_to_text.png" alt="Full Text-to-Text Transformer" width="55%">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/fig_18_t5_encoder_block.png" alt="T5 Encoder Block" width="35%">
</p>

<a id="34-closed-domain-question-answering-with-squad"></a>

#### 3.4 Closed-Domain Question Answering with SQuAD

- **Task Formulation**: Evaluates the model on Stanford Question Answering Dataset (SQuAD v1.1) containing Wikipedia context passages paired with crowd-sourced queries.
- **Autoregressive Extraction**: Rather than predicting start/end boundary classification pointer logits, T5 autoregressively generates the exact text string of the correct answer directly.
- **Evaluation Metrics**:
  - **Exact Match (EM)**: Binary 1/0 score requiring exact character-level string identity after punctuation and article stripping.
  - **F1 Score**: Harmonic mean of token-level precision and recall between the predicted answer string and human reference answers.

---

<a id="part-4-reformers-reversible-networks--locality-sensitive-hashing"></a>
<a id="part-4-reformers-reversible-networks-locality-sensitive-hashing"></a>
<a id="week-4-chatbots-with-reformer--efficient-attention"></a>

### Part 4: Reformers, Reversible Networks & Locality Sensitive Hashing

<a id="41-computational--memory-bottlenecks-in-standard-transformers"></a>

#### 4.1 Computational & Memory Bottlenecks in Standard Transformers

- **Quadratic Time & Memory Bottleneck**: Calculating full attention requires evaluating the full $L \times L$ matrix $QK^\top$, requiring $\mathcal{O}(L^2)$ computation and $\mathcal{O}(L^2)$ memory storage. For sequences of length $L = 64,000$, a single attention matrix demands $64,000^2 \times 4 \text{ bytes} \approx 16.4 \text{ GB}$ of RAM per attention head!
- **Layer Activation Stacking**: Backpropagation through an $N$-layer network requires caching intermediate activations for every layer, consuming $\mathcal{O}(N \cdot L \cdot d_{\text{model}})$ memory. For deep 24-layer models, activation storage rapidly exceeds GPU VRAM limits.
- **Reformer Breakthrough (Kitaev, Kaiser, & Levskaya, 2020)**: Introduces Reversible Layers ($\mathcal{O}(1)$ memory depth scaling) and Locality Sensitive Hashing attention ($\mathcal{O}(L \log L)$ time complexity), processing sequences exceeding 64K tokens on single accelerators.

<p align="center">
  <img src="assets/fig_23_reformer_efficient_architecture.jpg" alt="Reformer Efficient Architecture" width="60%">
</p>

<a id="42-reversible-residual-networks-revnet"></a>

#### 4.2 Reversible Residual Networks (RevNet)

- **Two-Stream Activation Partitioning**: Partitions incoming activations into two symmetric streams $(x_1, x_2) \in \mathbb{R}^{L \times d/2}$.
- **Alternating Forward Transformations**:
  $$y_1 = x_1 + F(x_2)$$
  $$y_2 = x_2 + G(y_1)$$
  - $F$: Attention sublayer.
  - $G$: Position-wise feedforward network.
- **Analytical Backward Reconstruction (Zero Activation Caching)**:
  During backpropagation, previous layer inputs are mathematically recovered from outputs in reverse order:
  $$x_2 = y_2 - G(y_1)$$
  $$x_1 = y_1 - F(x_2)$$
- **Memory Invariance**: Reconstructing activations on the fly eliminates caching all intermediate layer activations, reducing memory consumption from $\mathcal{O}(N)$ to $\mathcal{O}(1)$ regardless of depth $N$.

<p align="center">
  <img src="assets/fig_21_reversible_residual_layers.png" alt="Reversible Residual Layers" width="65%">
</p>

<a id="43-locality-sensitive-hashing-lsh-attention"></a>

#### 4.3 Locality Sensitive Hashing (LSH) Attention

- **Shared Query-Key Formulation ($Q = K$)**: In self-attention, queries and keys come from identical sentence representations. Enforcing $Q = K$ and unit-normalizing $\|q_i\|_2 = 1$ ensures that vector similarity is governed strictly by cosine distance.
- **Random Angular Hyperplane Projections**:
  - Draws a random projection matrix $R \in \mathbb{R}^{d_k \times b/2}$.
  - Concatenates random projections and computes the argmax hash bucket index:
    $$h(x) = \arg\max \left( [x R; -x R] \right)$$
  - Vectors separated by small angular distances $\theta$ land in identical hash buckets with high probability:
    $$P(h(x) = h(y)) = 1 - \frac{\theta(x, y)}{\pi}$$
- **Sorting & Chunked Attention Execution**:
  1. **Hash Assignment**: Compute hash bucket IDs for all $L$ tokens.
  2. **Sequence Sorting**: Permute sequence tokens according to hash bucket indices.
  3. **Local Chunking**: Group sorted tokens into fixed-size chunks of size $m = 2 \cdot (L / n_{\text{buckets}})$.
  4. **Intra-Chunk Attention**: Compute dot-product attention exclusively within each local chunk and its immediate predecessor.
- **Multi-Round Hashing**: Running $n_{\text{rounds}}$ independent hashing rounds with different random projection matrices $R$ reduces the probability of missing nearest neighbors to near zero.
- **Complexity Reduction**: Compute scales at $\mathcal{O}(L \log L)$, enabling extreme sequence lengths.

<a id="44-task-oriented-dialogue-chatbot-with-reformer-architecture"></a>

#### 4.4 Task-Oriented Dialogue Chatbot with Reformer Architecture

- **MultiWOZ 2.0 Benchmark**: A large-scale multi-domain conversational dataset spanning 7 distinct domains (attraction, hospital, hotel, police, restaurant, taxi, train).
- **Relational Domain Databases**: Centralized JSON and tabular databases containing Cambridge infrastructure, schedules, rates, and contact information.
- **End-to-End Dialogue State Representation**: Combines user utterances, system responses, domain ontologies, and slot values into continuous conversational streams.
- **Dialogue Agent Generation**: The Reformer language model acts as an intelligent goal-oriented assistant, resolving customer constraints, querying databases, and generating multi-turn dialogue with high fluency.

<p align="center">
  <img src="assets/fig_24_multiwoz_dialogue_chatbot.jpg" alt="MultiWOZ Chatbot" width="60%">
</p>

---

<a id="core-utility-package-utils"></a>
<a id="core-utility-package--utils"></a>

## Core Utility Package (`utils/`)

All shared helper functions, offline dataset loaders, metric calculators, and assignment verification test suites are consolidated in the modular `utils/` package:

```
utils/
â”œâ”€â”€ __init__.py        # Public API exports & package initialization
â”œâ”€â”€ utils.py           # Core implementation engine, path resolver & NLP helpers
â”œâ”€â”€ utils_nb.py        # Backward-compatibility alias forwarding utils.py
â”œâ”€â”€ w1_unittest.py     # Week 1 NMT with Attention assignment unit tests
â”œâ”€â”€ w4_unittest.py     # Week 4 Reformer Chatbot assignment unit tests
â””â”€â”€ README.md          # Package architecture & API reference
```

### Key Capabilities
- **`resolve_path(filepath)`**: Dynamically maps relative file paths to canonical `data/features`, `data/embeddings`, `data/dictionaries`, or `data/corpora` locations.
- **Offline NLTK Registration**: Automatically adds `data/corpora/nltk_data` to `nltk.data.path` at index 0.
- **NLP Metrics**: Built-in implementations for `bleu_score`, `jaccard_similarity`, and `weighted_avg_overlap`.
- **Assignment Test Suites**: Verified unit tests for Assignments 1 and 4 (`utils.w1_unittest` and `utils.w4_unittest`).

---

<a id="setup--installation"></a>
<a id="setup-installation"></a>

## Setup & Installation

<a id="1-clone-the-repository"></a>

### 1. Clone the Repository
```bash
git clone https://github.com/mohd-faizy/nlp-attention-model.git
cd nlp-attention-model
```

<a id="2-configure-virtual-environment"></a>

### 2. Configure Virtual Environment
```bash
# Create virtual environment
python -m venv .venv

# Activate environment (Windows)
.venv\Scripts\activate

# Activate environment (Linux / macOS)
source .venv/bin/activate
```

<a id="3-install-package-dependencies"></a>

### 3. Install Package Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

<a id="4-offline-nltk-execution"></a>

### 4. Offline NLTK Execution
All required NLTK tokenizers, punkt models, stopwords, and WordNet assets are pre-bundled in `data/corpora/nltk_data/`. The `utils` package automatically registers this local directory:
```python
from utils import nltk

# NLTK data is registered at index 0 of nltk.data.path automatically
tokens = nltk.word_tokenize("Hello world!")
```

<a id="5-launch-jupyter-environment"></a>

### 5. Launch Jupyter Environment
```bash
jupyter lab
# or
jupyter notebook
```

---

<a id="certificate--specialization-credential"></a>
<a id="certificate-specialization-credential"></a>

## Certificate & Specialization Credential

<p align="center">
  <a href="https://www.coursera.org/account/accomplishments/specialization/VY569JPZ3TZE">
    <img src="https://img.shields.io/badge/Coursera-Verified%20Specialization%20(VY569JPZ3TZE)-0056D2?style=for-the-badge&logo=coursera&logoColor=white" alt="Coursera Verified Specialization">
  </a>
</p>

- **Specialization**: Natural Language Processing Specialization
- **Issuing Organization**: [DeepLearning.AI](https://www.deeplearning.ai/) & [Coursera](https://www.coursera.org/)
- **Credential Identifier**: `VY569JPZ3TZE`
- **Official Verification Link**: [Coursera | Online Courses & Credentials From Top Educators. Join for Free | Coursera](https://www.coursera.org/account/accomplishments/specialization/VY569JPZ3TZE)

---

<a id="license"></a>

## License

This project is licensed under the [MIT License](LICENSE) - see the LICENSE file for details. Course educational materials, datasets, and lecture slides are copyrighted by [DeepLearning.AI](https://www.deeplearning.ai/).

---

<a id="connect-with-me"></a>

## Connect with Me

<div align="center">
  <a href="https://linkedin.com/in/mohd-faizy">
    <img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn">
  </a>
  <a href="https://github.com/mohd-faizy">
    <img src="https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white" alt="GitHub">
  </a>
  <a href="mailto:ifaizymohd@gmail.com">
    <img src="https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white" alt="Email">
  </a>
</div>

