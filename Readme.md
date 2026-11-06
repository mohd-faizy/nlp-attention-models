<div align="center">
  <img src="./assets/banner.png" width="750" alt="Natural Language Processing with Attention Models Banner">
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

- [Overview](#overview)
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
- [License](#license)
- [Connect with Me](#connect-with-me)

---

<a id="overview"></a>

## Overview

This repository includes:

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
├── 01_trax_stack_semantics.ipynb                       # [Part 1] Trax stack-oriented combinators (Serial, Select, Residual)
├── 02_bleu_score_machine_translation_evaluation.ipynb  # [Part 1] BLEU score evaluation metric & brevity penalty
├── 03_neural_machine_translation_attention.ipynb       # [Part 1] Assignment 1: English-to-German NMT with Attention & MBR
├── 04_dot_product_and_causal_attention.ipynb           # [Part 2] Scaled dot-product affinity & causal mask mechanics
├── 05_transformer_decoder_architecture.ipynb           # [Part 2] Multi-head attention concatenation & decoder sublayers
├── 06_text_summarization_transformer.ipynb             # [Part 2] Assignment 2: CNN/DailyMail text summarization
├── 07_sentencepiece_and_bpe_tokenization.ipynb         # [Part 3] Byte Pair Encoding (BPE) & SentencePiece tokenizers
├── 08_bert_masked_language_model_loss.ipynb            # [Part 3] Self-supervised BERT Masked Language Model loss
├── 09_t5_text_to_text_transformer.ipynb                # [Part 3] Unified text-to-text transfer transformer primer
├── 10_question_answering_t5_transformer.ipynb          # [Part 3] Assignment 3: SQuAD Question Answering with T5
├── 11_reversible_residual_networks.ipynb               # [Part 4] Reversible Residual Networks (RevNet) without activation caching
├── 12_reformer_locality_sensitive_hashing.ipynb        # [Part 4] Locality Sensitive Hashing (LSH) random angular projection
├── 13_multi_domain_chatbot_reformer.ipynb              # [Part 4] Assignment 4: MultiWOZ task-oriented dialogue agent
│
├── assets/                                             # Architectural schematics & plots
│
├── data/                                               # Centralized datasets, checkpoints, and corpora
│   ├── README.md                                       # Comprehensive schema & dimension catalog
│   ├── features/                                       # Tabular databases & dialog slot metadata
│   │   ├── attraction_db.json / .csv                   # Cambridge attractions database (79 records)
│   │   ├── hospital_db.json / .csv                     # Hospital departments database (66 records)
│   │   ├── hotel_db.json / .csv                        # Hotel accommodations database (33 records)
│   │   ├── police_db.json / .csv                       # Police station directory (1 record)
│   │   ├── restaurant_db.json / .csv                   # Restaurant database (110 records)
│   │   ├── taxi_db.json                                # Taxi vehicle attributes and phone specs
│   │   ├── train_db.json / .csv                        # Train connection timetables (2,828 records)
│   │   ├── ontology.json                               # MultiWOZ dialog domain ontology
│   │   ├── slot_descriptions.json                      # Dialog state slot semantic descriptions
│   │   ├── system_acts.json                            # System dialogue acts and allowed slot mappings
│   │   ├── test_dialogues.txt                          # MultiWOZ test split dialogue IDs
│   │   ├── val_dialogues.txt                           # MultiWOZ validation split dialogue IDs
│   │   └── dialogue_tokenization.md                    # DSTC8 slot index tokenization specification
│   ├── embeddings/                                     # Serialized weights & model checkpoints
│   │   ├── reformer_chatbot_weights.pkl                # Pre-trained MultiWOZ Reformer weights (16.8 MB)
│   │   ├── reformer_chatbot_weights.pkl.gz             # Compressed Reformer weights (15.2 MB)
│   │   ├── chatbot_model1.pkl.gz                       # Checkpoint alias for Trax init_from_file
│   │   ├── model.pkl.gz                                # Fallback Transformer checkpoint archive
│   │   ├── model_squad.pkl.gz                          # Fallback T5 SQuAD checkpoint archive
│   │   ├── nmt_config.gin                              # NMT LSTM model Trax Gin-configuration
│   │   └── reformer_config.gin                         # Reformer LSH attention Gin-configuration
│   ├── dictionaries/                                   # Subword vocabularies & SentencePiece models
│   │   ├── ende_32k.subword                            # German-English 32K subwords for NMT (33.3K tokens)
│   │   ├── summarize32k.subword.subwords               # CNN/DailyMail 32K subwords for summarization
│   │   ├── sentencepiece.model                         # Pre-trained SentencePiece BPE tokenizer model
│   │   ├── en_32k.sentencepiece                        # 32K English SentencePiece model for Reformer
│   │   ├── en_32k.sentencepiece.vocab                  # SentencePiece token log-probabilities
│   │   ├── en_32k.subword                              # 32K English subword vocabulary
│   │   └── en_8k.subword                               # 8K compact subword vocabulary
│   └── corpora/                                        # Raw text corpora & offline NLTK bundles
│       ├── wmt19_src.txt                               # WMT19 English evaluation source text
│       ├── wmt19_ref.txt                               # WMT19 German human reference translation
│       ├── wmt19_can.txt                               # WMT19 German machine translation candidate
│       ├── data.txt / t5_corpus.txt                    # C4 web text sample JSON corpus
│       ├── inputs_targets_pairs_file.txt               # Unsupervised T5 span corruption pairs
│       ├── test.out                                    # SentencePiece validation stream
│       ├── cnn_dailymail/                              # CNN/DailyMail TFRecord shards
│       ├── squad/                                      # SQuAD v1.1 question answering TFRecords
│       ├── opus/                                       # OPUS Medical translation TFRecords
│       └── nltk_data/                                  # Offline NLTK resources (stopwords, punkt, wordnet)
│
├── utils/                                              # Consolidated Python utilities & test package
│   ├── __init__.py                                     # Public API exports & package initialization
│   ├── utils.py                                        # Core preprocessing, metrics & path resolution
│   ├── utils_nb.py                                     # Backward-compatible wrapper module
│   ├── w1_unittest.py                                  # Week 1 NMT with Attention assignment unit tests
│   ├── w4_unittest.py                                  # Week 4 Reformer Chatbot assignment unit tests
│   └── README.md                                       # Package architecture & API reference
│
├── example.txt                                         # Normalized text for BPE tokenizer training
├── requirements.txt                                    # Production dependencies specification
├── .gitignore                                          # Git ignore specifications
└── LICENSE                                             # MIT License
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

- **Part 1 — Neural Machine Translation & Attention Alignment**:
  - Overcome the Seq2Seq fixed-length representation bottleneck through dynamic, token-specific attention weighting.
  - Master Trax stack-oriented combinators (`Serial`, `Select`, `Residual`, `Parallel`) for encoder-decoder models.
  - Implement and evaluate Minimum Bayes Risk (MBR) decoding with Jaccard and ROUGE overlap utility.
  - Quantify translation quality using modified n-gram precision and brevity penalties in the BLEU metric.
- **Part 2 — Multi-Head Self-Attention & Transformer Decoders**:
  - Eliminate sequential recurrence bottlenecks via scaled dot-product attention parallelized across token positions.
  - Prevent future token lookahead using causal lower-triangular attention masks ($-\infty$ logit injection).
  - Construct multi-head projections allowing models to jointly attend to heterogeneous representation subspaces.
  - Build an end-to-end abstractive summarizer on CNN/DailyMail news corpora with position-wise feedforward networks and layer normalization.
- **Part 3 — Transfer Learning, BERT & T5 Architecture**:
  - Resolve out-of-vocabulary (OOV) tokens with byte-level SentencePiece subword tokenization and NFKC normalization.
  - Implement bidirectional masked language modeling (MLM) objectives with cross-entropy loss over masked sentinel positions.
  - Unify disparate NLP tasks (summarization, QA, translation) into a standardized string-to-string text transfer framework.
  - Build a closed-domain question answering pipeline on the SQuAD benchmark using relative position embeddings.
- **Part 4 — Reformers, Reversible Networks & Locality Sensitive Hashing**:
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

- **Fixed-Length Context Representation**:
  - In standard recurrent sequence-to-sequence (Seq2Seq) architectures (Sutskever et al., Cho et al.), an input recurrent encoder compresses an arbitrary-length source sequence $(x_1, \dots, x_{T_x})$ into a single fixed-dimensional context vector $v$:

$$
\begin{aligned}
h_t &= \operatorname{LSTM}_{\text{enc}}(x_t, h_{t-1}) \\
v &= h_{T_x}
\end{aligned}
$$

  - The entire target translation sequence $(y_1, \dots, y_{T_y})$ is generated conditioned solely on this static summary state $v$:

$$
s_t = \operatorname{LSTM}_{\text{dec}}(y_{t-1}, s_{t-1}, v)
$$
- **The Information Bottleneck Phenomenon**:
  - Compressing a complex sentence with intricate clauses, multiple entities, and nuanced qualifiers into a fixed vector $v \in \mathbb{R}^d$ forces an extreme compression ratio.
  - While information density increases linearly with sentence length $T_x$, the informational capacity of $v$ remains strictly constant ($d$).
- **Recurrent Gradient Decay & Vanishing Signals**:
  - During Backpropagation Through Time (BPTT), gradients must propagate backward across all time steps via repeated Jacobian matrix multiplications:

$$
\frac{\partial h_{T_x}}{\partial h_1} = \prod_{t=2}^{T_x} \frac{\partial h_t}{\partial h_{t-1}} = \prod_{t=2}^{T_x} W_{hh}^\top \operatorname{diag}\left(1 - \tanh^2(\dots)\right)
$$

  - Even with gating mechanisms in LSTMs or GRUs, the gradient signal decays over long sequences ($T_x \gt 20$), causing early source tokens to exert negligible influence on target generation.
- **Asymmetric Representation & Recency Bias**:
  - In unidirectional recurrent encoders, the terminal hidden state $h_{T_x}$ disproportionately reflects the most recently observed tokens at the end of the sentence.
  - Salient introductory subjects, main verbs, and framing clauses located early in the sentence are attenuated.
- **Lack of Explicit Word Alignment & Relational Memory**:
  - Standard Seq2Seq models lack an internal addressing mechanism to cross-reference specific source tokens during decoding.
  - The decoder must guess alignments implicitly, which fails when languages exhibit structural inversions (such as English Subject-Verb-Object vs. German Subject-Object-Verb or subordinate clause verb-final placement).
- **Empirical Degradation Curve**:
  - Empirical translation quality (measured by BLEU score) exhibits a steep downward trajectory as sentence length surpasses 20–30 words, characterized by hallucinations, omitted modifiers, and premature termination.

<p align="center">
  <img src="./assets/fig_02_seq2seq_information_bottleneck.png" alt="Seq2Seq Bottleneck" width="60%">
</p>

<a id="12-attention-alignment--dynamic-context-weighting"></a>

#### 1.2 Attention Alignment & Dynamic Context Weighting

- **Dynamic Token-Specific Context Vectors**:
  - Rather than compressing the entire input into a single static vector $v$, attention computes a customized, time-varying context vector $c_i$ for each decoder step $i$ as a weighted linear combination of all encoder annotations $\{h_j\}_{j=1}^{T_x}$:

$$
c_i = \sum_{j=1}^{T_x} \alpha_{ij} h_j
$$

  - Every target token dynamically "attends" to the source tokens most relevant to its emission.
- **Softmax Alignment Probability Simplex**:
  - The scalar alignment weight $\alpha_{ij}$ quantifies the semantic affinity between the preceding decoder hidden state $s_{i-1}$ and encoder hidden state $h_j$:

$$
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{T_x} \exp(e_{ik})}, \quad \sum_{j=1}^{T_x} \alpha_{ij} = 1, \quad \alpha_{ij} \in [0, 1]
$$

  - The alignment vector $\boldsymbol{\alpha}_i = [\alpha_{i1}, \dots, \alpha_{i T_x}]$ resides on a probability simplex, providing a normalized distribution over source tokens.
- **Alignment Score Formulations**:
  - **Additive / Concat Attention (Bahdanau et al., 2014)**:

$$
e_{ij} = v_a^\top \tanh(W_a s_{i-1} + U_a h_j)
$$

    - Employs a single-hidden-layer feedforward network with learnable parameters $v_a \in \mathbb{R}^d$, $W_a \in \mathbb{R}^{d \times d_{\text{dec}}}$, and $U_a \in \mathbb{R}^{d \times d_{\text{enc}}}$.
    - Non-linear $\tanh$ activation models complex non-linear interactions, but requires computing separate matrix projections for each step.
  - **Multiplicative / Scaled Dot-Product Attention (Luong et al., 2015)**:

$$
e_{ij} = \frac{s_{i-1}^\top W_a h_j}{\sqrt{d_k}} \quad \text{or} \quad e_{ij} = \frac{s_{i-1}^\top h_j}{\sqrt{d_k}} \quad (\text{when } d_{\text{dec}} = d_{\text{enc}})
$$

    - Evaluates bilinear state compatibility via fast dot-product operations optimized for modern GPU/TPU BLAS engines.
- **Attentional Hidden State & Token Emission**:
  - The context vector $c_i$ is concatenated with the current decoder state $s_i$ and projected through a non-linear layer to produce the attentional hidden state $\tilde{s}_i$:

$$
\tilde{s}_i = \tanh\left(W_c [c_i; s_i] + b_c\right)
$$

  - Target word probabilities are computed via a vocabulary classification projection:

$$
P(y_i \mid y_{\lt i}, x) = \operatorname{softmax}\left(W_s \tilde{s}_i + b_s\right)
$$

- **Soft Attention vs. Hard Attention**:
  - **Soft Attention (Differentiable)**: Computes an expectation over all hidden states via softmax. The entire model remains smooth, continuous, and trainable with standard backpropagation.
  - **Hard Attention (Stochastic)**: Treats attention as a discrete decision variable $j \sim \operatorname{Multinomial}(\boldsymbol{\alpha}_i)$, selecting a single source token. Non-differentiable; requires reinforcement learning (REINFORCE) or variational sampling to train.
- **Interpretability & Attention Heatmaps**:
  - Alignment weights form a $T_y \times T_x$ matrix whose visualization exposes the model's internal cross-lingual reasoning.
  - Off-diagonal clusters highlight grammatical transpositions, verb-object reordering, and multi-word idiomatic alignments.

<p align="center">
  <img src="./assets/fig_01_attention_mechanism_overview.png" alt="Attention Mechanism Overview" width="70%">
</p>

<a id="13-encoder-decoder-architecture-with-trax-combinators"></a>

#### 1.3 Encoder-Decoder Architecture with Trax Combinators

- **Pure Function Stack Semantics**:
  - Trax models neural architectures as pure mathematical functions operating on a stack of immutable tensors: `(tensor_1, tensor_2, ...) -> (result_1, result_2, ...)`.
  - Layers declare exact input counts (`n_in`) and output counts (`n_out`), eliminating hidden side-effects and ensuring deterministic computational execution.
- **Core Trax Combinators**:
  - `tl.Serial(...)`: Sequentially composes layers, feeding the output stack of each stage as inputs to the subsequent stage.
  - `tl.Select(indices)`: Reorganizes, copies, or prunes elements on the execution stack without memory reallocations (e.g., `tl.Select([0, 1, 0, 1])` clones both inputs).
  - `tl.Residual(...)`: Pushes the current tensor to stack memory, computes a sublayer transformation, and sums input with output ($y = x + F(x)$).
  - `tl.Parallel(...)`: Executes distinct layer branches concurrently over separate partitions of the stack.
  - `tl.Branch(...)`: Replicates the incoming stack tensor and feeds copies into separate concurrent pipelines.
- **Input Encoder Pipeline**:
  - Source tokens are embedded via `tl.Embedding(vocab_size=33300, d_feature=1024)`.
  - Stacked Bidirectional LSTM layers (`tl.Bidirectional(tl.LSTM(n_units=512))`) process tokens forward and backward, producing rich annotations $\{h_1, \dots, h_{T_x}\}$ that serve simultaneously as Keys ($K$) and Values ($V$) for the attention layer.
- **Pre-Attention Decoder & Teacher Forcing**:
  - Target tokens are right-shifted by one position using `tl.ShiftRight(mode='train')`, prepending the start-of-sequence delimiter (`<SOS>`) and masking the final token.
  - This guarantees causal conditioning during training (Teacher Forcing), enabling full-batch parallel evaluation without sequential autoregressive step loops.
  - Embedded target tokens pass through unidirectional LSTM layers to produce Query vectors ($Q = s_{i-1}$).
- **Attention Fusion & Combiner Operations**:
  - `tl.Select([0, 1, 0, 1])` routes encoder keys/values and decoder queries into `tl.PrepareAttentionInput`.
  - `tl.PureAttention()` calculates scaled dot-product attention routing between queries and keys, weighting value vectors.
  - Residual connections are established via `tl.Add()`.
- **Output Projection & Cross-Entropy Loss**:
  - Concatenated context and decoder representations pass through a dense linear head projecting to the German target vocabulary dimension $|V_{\text{tgt}}| = 33,300$.
  - `tl.LogSoftmax()` outputs normalized log-probabilities evaluated by Cross-Entropy loss with target padding masks.

<p align="center">
  <img src="./assets/fig_03_nmt_input_encoder.png" alt="NMT Input Encoder" width="45%">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="./assets/fig_04_nmt_pre_attention_decoder.png" alt="Pre-Attention Decoder" width="45%">
</p>

<p align="center">
  <img src="./assets/fig_05_neural_machine_translation_model.png" alt="Full Neural Machine Translation Model" width="80%">
</p>

<a id="14-minimum-bayes-risk-mbr-decoding--translation-consensus"></a>

#### 1.4 Minimum Bayes Risk (MBR) Decoding & Translation Consensus

- **Pathologies of Greedy & Beam Search Decoding**:
  - **Greedy Decoding ($\hat{y}_t = \operatorname{argmax} P(y_t \mid y_{\lt t})$)**: Locally optimal token selection frequently leads to irreversible generic pathways, repetitive loops, and brittle completions.
  - **Beam Search**: Maximizes joint sequence probability $\operatorname{argmax} \prod_{t=1}^T P(y_t \mid y_{\lt t})$, but suffers from length bias and a strong preference for generic, high-frequency clichés that lack natural linguistic specificity.
- **The Decision-Theoretic Minimum Bayes Risk Objective**:
  - In statistical decision theory, MBR selects the hypothesis $y^*$ that minimizes expected loss (or maximizes expected utility $\mathcal{U}$) under the model's true posterior distribution:

$$
y^* = \operatorname{argmax}_{y \in \mathcal{H}} \mathbb{E}_{y' \sim P(y' \mid x)} \left[ \mathcal{U}(y, y') \right]
$$

  - Given an empirically sampled hypothesis set $\mathcal{H} = \{y^{(1)}, y^{(2)}, \dots, y^{(N)}\}$:

$$
y^* = \operatorname{argmax}_{y \in \mathcal{H}} \sum_{y' \in \mathcal{H}} P(y' \mid x) \, \mathcal{U}(y, y')
$$

- **Stochastic Candidate Generation via Temperature Sampling**:
  - Generate $N$ diverse candidate translations ($N \in [10, 64]$) using stochastic temperature-scaled decoding:

$$
P_\tau(y_t = w \mid y_{\lt t}) = \frac{\exp(z_w / \tau)}{\sum_{v \in V} \exp(z_v / \tau)}
$$

  - Temperature $\tau \in [0.5, 0.8]$ balances exploration and lexical correctness, generating rich variations while avoiding degenerate tails.
- **Nucleus (Top-$p$) and Top-$k$ Truncation**:
  - Restricts candidate sampling to the smallest set of tokens whose cumulative probability exceeds $p$ ($\sum_{w \in V^{(p)}} P(w) \ge p$) or top $k$ items, eliminating low-probability hallucinations before evaluating consensus.
- **Mathematical Utility Functions**:
  - **Jaccard Token Overlap Utility**:

$$
\operatorname{Jaccard}(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

    Measures set-theoretic lexical intersection over union, penalizing candidates containing aberrant non-shared tokens.
  - **ROUGE-1 Unigram Recall Utility**:

$$
\text{ROUGE-1}(A, B) = \frac{\sum_{\text{tok} \in A} \min(\operatorname{count}_A(\text{tok}), \operatorname{count}_B(\text{tok}))}{|A|}
$$

    Evaluates multiset n-gram precision and recall, rewarding candidates that retain core content words.
- **Pairwise Consensus Matrix & Medoid Selection**:
  - Computes the symmetric $N \times N$ similarity matrix $S_{ab} = \mathcal{U}(y^{(a)}, y^{(b)})$.
  - The aggregate score for hypothesis $a$ is its average utility with all peers:

$$
\operatorname{Score}(y^{(a)}) = \frac{1}{N} \sum_{b=1}^N S_{ab}
$$

  - The candidate with the highest average similarity represents the semantic medoid (centroid) of the distribution, filtering out idiosyncratic hallucinations and minimizing translation risk.

<a id="15-machine-translation-evaluation-with-the-bleu-metric"></a>

#### 1.5 Machine Translation Evaluation with the BLEU Metric

- **Modified N-Gram Precision ($p_n$)**:
  - Standard precision rewards repetitive hallucinated words (e.g., candidate `"the the the the the"` scoring 100% precision against a reference containing `"the"`).
  - Modified n-gram precision clips the count of each candidate n-gram to the maximum count observed in any reference translation:

$$
\begin{aligned}
\operatorname{Count}_{\text{clip}}(n\text{-gram}) &= \min\left( \operatorname{Count}_{\text{cand}}(n\text{-gram}), \max_{\text{ref} \in \mathcal{R}} \operatorname{Count}_{\text{ref}}(n\text{-gram}) \right) \\
p_n &= \frac{\sum_{C \in \{\text{cand}\}} \sum_{w \in C} \operatorname{Count}_{\text{clip}}(w)}{\sum_{C \in \{\text{cand}\}} \sum_{w \in C} \operatorname{Count}(w)}
\end{aligned}
$$

- **Brevity Penalty (BP)**:
  - Without length penalization, very short candidate outputs (e.g., a single matched word `"the"`) could achieve $p_1 = 1.0$.
  - The Brevity Penalty explicitly penalizes candidate translations whose word length $c$ is strictly shorter than the effective reference length $r$:

$$
\text{BP} = \begin{cases} 1 & \text{if } c \gt r \\ \exp\left(1 - \frac{r}{c}\right) & \text{if } c \le r \end{cases}
$$

- **Geometric Mean Formulation**:
  - Aggregates modified n-gram precisions using a weighted geometric mean (typically $N=4$ with uniform weights $w_n = 1/4$):

$$
\text{BLEU} = \text{BP} \cdot \exp\left( \sum_{n=1}^N w_n \log p_n \right)
$$

  - The geometric mean enforces strict balance across all orders: if any single $p_n = 0$, the aggregate BLEU score drops to 0.
- **Smoothing Techniques for Short Sentences**:
  - In sentence-level evaluation, higher-order n-grams ($p_3, p_4$) frequently evaluate to 0 due to short sentence lengths.
  - Additive smoothing (Chen & Cherry, 2014) replaces zero counts with small fractional values (e.g., $\epsilon = 0.1$) or floor functions to prevent metric collapse.
- **Corpus-Level vs. Sentence-Level Evaluation**:
  - **Sentence BLEU**: Averages individual BLEU scores across sentences; sensitive to sparse matches and zero counts.
  - **Corpus BLEU (Standard Benchmark Metric)**: Sums clipped n-gram counts and candidate/reference lengths across the entire test set before computing precision and BP, producing stable, robust evaluations.
- **Inherent Limitations of BLEU**:
  - Purely lexical: Penalizes legitimate synonyms, paraphrases, and morphological derivations that convey identical semantics.
  - Insensitive to grammatical role reversals if lexical n-grams match (e.g., swapping subject and object).
  - Motivates neural and embedding-based evaluation metrics (e.g., METEOR, BERTScore, COMET).

---

<a id="part-2-multi-head-self-attention--transformer-decoders"></a>
<a id="part-2-multi-head-self-attention-transformer-decoders"></a>
<a id="week-2-transformers--multi-head-attention"></a>

### Part 2: Multi-Head Self-Attention & Transformer Decoders

<a id="21-sequential-recurrence-vs-parallel-self-attention"></a>

#### 2.1 Sequential Recurrence vs. Parallel Self-Attention

- **The Recurrence Serialization Bottleneck**:
  - Recurrent neural networks (RNNs, LSTMs, GRUs) compute representations sequentially along the time dimension: $h_t = f(h_{t-1}, x_t)$.
  - Generating $h_t$ strictly requires completion of $h_{t-1}$, creating an unavoidable $\mathcal{O}(L)$ sequential dependency that prevents intra-sequence parallelization on modern GPU/TPU hardware.
- **Self-Attention Mechanism (Vaswani et al., 2017)**:
  - Completely replaces recurrent steps with direct, pairwise dot-product comparisons across all token positions simultaneously.
  - Entire sequences of length $L$ are ingested and processed in parallel in $\mathcal{O}(1)$ sequential execution steps.
- **Computational Complexity & Path Length Comparison**:
  | Layer Type | Computational Complexity per Layer | Sequential Operations | Maximum Path Length |
  | :--- | :--- | :--- | :--- |
  | **Recurrent (LSTM)** | $\mathcal{O}(L \cdot d^2)$ | $\mathcal{O}(L)$ | $\mathcal{O}(L)$ |
  | **Convolutional** | $\mathcal{O}(k \cdot L \cdot d^2)$ | $\mathcal{O}(1)$ | $\mathcal{O}(\log_k L)$ |
  | **Self-Attention** | $\mathcal{O}(L^2 \cdot d)$ | $\mathcal{O}(1)$ | $\mathcal{O}(1)$ |
- **Direct Gradient Propagation Highways**:
  - In self-attention, the maximum path length between any two arbitrary token positions $(i, j)$ is exactly $\mathcal{O}(1)$.
  - Eliminates exponential gradient attenuation across time, enabling effective modeling of ultra-long-range dependencies.
- **Permutation Equivariance & The Necessity of Positional Encodings**:
  - Dot-product self-attention is permutation-equivariant: shuffling the input token positions simply shuffles output representations with zero structural penalty.
  - To inject sequential word order, explicit positional encodings $PE \in \mathbb{R}^{L \times d_{\text{model}}}$ must be added to input embeddings:

$$
X_{\text{input}} = \operatorname{Embedding}(X) + PE
$$

- **Sinusoidal Positional Encoding Mechanics**:
  - Continuous sinusoidal functions across geometrical frequencies:

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
$$

  - Leverages trigonometric angle-addition theorems: for any fixed offset $k$, $PE_{pos+k}$ is a linear projection of $PE_{pos}$, allowing the model to readily attend to relative positional offsets.

<p align="center">
  <img src="./assets/fig_13_transformer_encoder_decoder_architecture.png" alt="Transformer Architecture" width="55%">
</p>

<a id="22-scaled-dot-product-attention-mechanics--variance-scaling"></a>

#### 2.2 Scaled Dot-Product Attention Mechanics & Variance Scaling

- **Matrix Formulation of Attention**:
  - Given packed query matrix $Q \in \mathbb{R}^{L_Q \times d_k}$, key matrix $K \in \mathbb{R}^{L_K \times d_k}$, and value matrix $V \in \mathbb{R}^{L_V \times d_v}$:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\left( \frac{Q K^\top}{\sqrt{d_k}} + M \right) V
$$

- **Information Retrieval Semantics ($Q, K, V$)**:
  - **Query ($Q$)**: The target probe vector representing the current token's search intent.
  - **Key ($K$)**: The indexing descriptor vector exposed by every candidate token in the sequence.
  - **Value ($V$)**: The substantive contextual representation retrieved and aggregated when queries match keys.
- **Rigorous Mathematical Derivation of the $\frac{1}{\sqrt{d_k}}$ Scale Factor**:
  - Assume query and key components $q_i, k_i$ are independent, identically distributed (i.i.d.) random variables with zero mean and unit variance: $\mathbb{E}[q_i] = \mathbb{E}[k_i] = 0$, $\operatorname{Var}(q_i) = \operatorname{Var}(k_i) = 1$.
  - The scalar dot product of two vectors is:

$$
z = q \cdot k = \sum_{i=1}^{d_k} q_i k_i
$$

  - The expectation of the product is:

$$
\mathbb{E}[z] = \sum_{i=1}^{d_k} \mathbb{E}[q_i]\mathbb{E}[k_i] = 0
$$

  - The variance of each term $q_i k_i$ is:

$$
\operatorname{Var}(q_i k_i) = \mathbb{E}[q_i^2 k_i^2] - (\mathbb{E}[q_i k_i])^2 = \mathbb{E}[q_i^2]\mathbb{E}[k_i^2] - 0 = 1 \cdot 1 = 1
$$

  - Since components are independent, variance sums linearly:

$$
\operatorname{Var}(z) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = \sum_{i=1}^{d_k} 1 = d_k, \quad \sigma_z = \sqrt{d_k}
$$

- **Softmax Saturation & Vanishing Gradients**:
  - For standard projection dimensions (e.g., $d_k = 64 \implies \sqrt{d_k} = 8$, $d_k = 128 \implies \sqrt{d_k} \approx 11.3$), unscaled dot products grow large in magnitude.
  - In regions where $|z| \gg 1$, the softmax function saturates with extreme logits: $\operatorname{softmax}(z) \approx [0, \dots, 1, \dots, 0]$.
  - The derivative of softmax with respect to logits is:

$$
\frac{\partial \operatorname{softmax}_i}{\partial z_j} = \operatorname{softmax}_i (\delta_{ij} - \operatorname{softmax}_j)
$$

  - When probabilities approach $0$ or $1$, the derivative evaluates to near zero ($\approx 0$), halting gradient flow and causing vanishing gradient failure during backpropagation.
  - Dividing logits by $\sqrt{d_k}$ rescales variance back to $\operatorname{Var}\left(\frac{z}{\sqrt{d_k}}\right) = \frac{d_k}{(\sqrt{d_k})^2} = 1.0$, preserving sensitive gradient dynamics.

<p align="center">
  <img src="./assets/fig_06_scaled_dot_product_attention.png" alt="Scaled Dot-Product Attention" width="40%">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="./assets/fig_07_causal_attention_mask.png" alt="Causal Mask" width="45%">
</p>

<a id="23-causal-autoregressive-lookahead-masking"></a>

#### 2.3 Causal Autoregressive Lookahead Masking

- **Autoregressive Factorization of Language**:
  - Natural language generation models factor joint sequence distributions into conditional probabilities from left to right:

$$
P(y_1, y_2, \dots, y_T) = \prod_{t=1}^T P(y_t \mid y_1, \dots, y_{t-1})
$$

- **Information Leakage in Parallel Training**:
  - Standard self-attention evaluates all sequence positions simultaneously in parallel.
  - Without masking, token position $i$ would compute attention scores against future tokens $j \gt i$, allowing the model to cheat during training by copying answers from the future rather than learning predictive semantics.
- **Negative Infinity Mask Addition ($M$)**:
  - An upper-triangular masking matrix $M \in \mathbb{R}^{L \times L}$ is added to the pre-softmax scaled dot-product affinity matrix:

$$
M_{ij} = \begin{cases} 0 & \text{if } j \le i \quad (\text{allowed: past and present}) \\ -\infty & \text{if } j \gt i \quad (\text{prohibited: future}) \end{cases}
$$

- **Exact Mathematical Invariant via Exponential Zeroing**:
  - Applying softmax over masked logits guarantees that attention weights for all future positions $j \gt i$ evaluate to exact zero:

$$
\alpha_{ij} = \frac{\exp\left(\frac{q_i k_j^\top}{\sqrt{d_k}} + M_{ij}\right)}{\sum_{m=1}^L \exp\left(\frac{q_i k_m^\top}{\sqrt{d_k}} + M_{im}\right)} = \frac{0}{\sum_{m \le i} \exp\left(\frac{q_i k_m^\top}{\sqrt{d_k}}\right)} = 0 \quad (\forall j \gt i)
$$
- **Padding Masks vs. Causal Masks**:
  - **Padding Mask ($M_{\text{pad}}$)**: Dynamic boolean mask identifying zero-padded tokens (`<pad>`), preventing non-informative padding tokens from diluting attention weights.
  - **Causal Mask ($M_{\text{causal}}$)**: Static lower-triangular mask enforcing autoregressive temporal directionality.
  - **Composite Attention Mask**: Combined via element-wise addition: $M_{\text{total}} = M_{\text{causal}} + M_{\text{pad}}$.
- **Key-Value (KV) Caching in Autoregressive Inference**:
  - During step-by-step generative inference at step $t$, keys and values for tokens $1 \dots t-1$ remain static.
  - Caching past key and value vectors ($K_{\text{cache}}, V_{\text{cache}}$) reduces single-step decoding complexity from $\mathcal{O}(t^2)$ to $\mathcal{O}(t)$, eliminating redundant recomputation.

<a id="24-multi-head-attention-subspaces--linear-projections"></a>

#### 2.4 Multi-Head Attention Subspaces & Linear Projections

- **Single-Head Representation Bottleneck**:
  - A single attention head produces a single convex combination of value vectors.
  - Averaging over distinct linguistic phenomena forces the model to compromise between tracking syntactic agreement, antecedent coreference, and semantic associations simultaneously.
- **Subspace Decomposition via Linear Projections**:
  - Linearly projects input queries, keys, and values $H$ times using learned projection matrices:

$$
\operatorname{head}_h = \operatorname{Attention}\left(Q W_h^Q, K W_h^K, V W_h^V\right), \quad h \in \{1, \dots, H\}
$$

  - Projections map inputs into distinct subspaces of reduced dimensionality:

$$
d_k = d_v = \frac{d_{\text{model}}}{H}
$$

- **Subspace Specialization**:
  - Independent heads learn specialized linguistic roles:
    - **Syntactic Heads**: Track verb-noun arguments, prepositional phrases, and grammatical agreement.
    - **Positional Heads**: Attend consistently to immediately adjacent tokens ($i-1$ or $i+1$).
    - **Coreference Heads**: Link pronouns to their original nominal antecedents across distant clauses.
- **Concatenation & Output Projection**:
  - All $H$ head outputs are concatenated along the feature dimension and blended via a final dense linear projection $W^O$:

$$
\begin{aligned}
\operatorname{MultiHead}(Q, K, V) &= \operatorname{Concat}\left(\operatorname{head}_1, \dots, \operatorname{head}_H\right) W^O \\
W_h^Q, W_h^K \in \mathbb{R}^{d_{\text{model}} \times d_k}, &\quad W_h^V \in \mathbb{R}^{d_{\text{model}} \times d_v}, \quad W^O \in \mathbb{R}^{H d_v \times d_{\text{model}}}
\end{aligned}
$$
- **Computational Invariance & Hardware Optimization**:
  - Because $d_k = d_{\text{model}} / H$, total computational cost and parameter count for multi-head attention are identical to single-head attention with full dimensionality $d_{\text{model}}$.
  - In tensor accelerators, multi-head projections are executed via a single large batched matrix multiplication by reshaping tensors from $[B, L, d_{\text{model}}]$ to $[B, H, L, d_k]$.

<p align="center">
  <img src="./assets/fig_08_masked_multihead_attention.png" alt="Masked Multi-Head Attention" width="48%">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="./assets/fig_09_transformer_decoder_detail.png" alt="Transformer Decoder Detail" width="45%">
</p>

<a id="25-position-wise-feedforward-networks--layer-normalization"></a>

#### 2.5 Position-Wise Feedforward Networks & Layer Normalization

- **Position-Wise Feedforward Networks (FFN)**:
  - While attention mixes information across token positions, the FFN applies non-linear transformations independently and identically to each individual position:

$$
\operatorname{FFN}(x) = \max\left(0, x W_1 + b_1\right) W_2 + b_2
$$

  - Inner dimension expansion: $d_{\text{ff}} = 4 \times d_{\text{model}}$ (e.g., projecting from 1024 up to 4096, then back down to 1024).
  - Modern variants replace ReLU with smooth non-linearities such as GELU, FastGELU, or SwiGLU:

$$
\operatorname{GELU}(x) = x \cdot \Phi(x) = x \cdot P(X \le x), \quad X \sim \mathcal{N}(0, 1)
$$

- **FFN as Key-Value Memory Store**:
  - Recent mechanistic interpretability research demonstrates that the first FFN layer ($W_1$) acts as pattern detectors (keys) for factual and linguistic concepts, while the second layer ($W_2$) acts as memory retrievers (values) that write corresponding concepts into the residual stream.
- **Residual Highway Connections**:
  - Every sublayer (Multi-Head Attention and FFN) is wrapped in an explicit residual skip connection:

$$
x_{\text{out}} = x_{\text{in}} + \operatorname{Sublayer}(x_{\text{in}})
$$

  - Residual connections provide an unobstructed gradient highway, allowing gradients $\frac{\partial \mathcal{L}}{\partial x}$ to propagate directly to early layers without passing through non-linear saturating operations.
- **Layer Normalization (LayerNorm)**:
  - Standardizes activations across the feature channel dimension $d_{\text{model}}$ for each token independently:

$$
\begin{aligned}
\mu = \frac{1}{d} \sum_{i=1}^d x_i, &\quad \sigma^2 = \frac{1}{d} \sum_{i=1}^d (x_i - \mu)^2 \\
\operatorname{LayerNorm}(x) &= \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta
\end{aligned}
$$

    where $\gamma, \beta \in \mathbb{R}^d$ are learnable affine gain and bias parameters, and $\epsilon \approx 10^{-6}$ ensures numerical stability.
- **Pre-LN vs. Post-LN Architectural Paradigms**:
  - **Post-LN (Original Transformer)**: $x_{l+1} = \text{LayerNorm}(x_l + \text{Sublayer}(x_l))$. Requires strict learning rate warmup schedules; gradients in earlier layers diminish rapidly without warmup.
  - **Pre-LN (Modern Transformer Standard)**: $x_{l+1} = x_l + \text{Sublayer}(\text{LayerNorm}(x_l))$. Unobstructed identity gradient path allows stable training of ultra-deep networks without brittle warmup tuning.

<p align="center">
  <img src="./assets/fig_10_transformer_decoder_feedforward.png" alt="Decoder Feedforward Network" width="42%">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="./assets/fig_11_transformer_decoder_block.png" alt="Transformer Decoder Block" width="42%">
</p>

<a id="26-abstractive-news-summarization-on-cnndailymail"></a>

#### 2.6 Abstractive News Summarization on CNN/DailyMail

- **Abstractive vs. Extractive Summarization**:
  - **Extractive**: Scans source text and selects key sentences verbatim; fails to condense, synthesize, or resolve cross-sentence coreferences.
  - **Abstractive**: Ingests source articles, models semantic intent, and generates concise novel sentences, paraphrases, and headline summaries.
- **Unified Causal Sequence Formatting**:
  - In a decoder-only Transformer summarizer, article inputs and target highlights are concatenated into a single continuous token stream:

$$
\text{Sequence} = [\text{Article Tokens}] \oplus [\langle\text{SEP}\rangle] \oplus [\text{Summary Tokens}] \oplus [\langle\text{EOS}\rangle]
$$

- **Selective Loss Masking**:
  - The model computes causal language modeling cross-entropy loss exclusively over the summary token coordinates, masking out article loss:

$$
\mathcal{L} = -\frac{1}{\sum_{t} w_t} \sum_{t=1}^T w_t \log P(y_t \mid y_{\lt t})
$$

    where $w_t = 0$ for article and padding positions, and $w_t = 1$ for generated summary positions.
- **Length-Bucket Batching Optimization**:
  - In variable-length news corpora, pairing short articles with long articles in the same batch introduces excessive zero-padding.
  - Dynamic length-bucketing groups sequences of comparable lengths into discrete bins (e.g., 256, 512, 1024), reducing padding token overhead by up to 75% and accelerating training throughput.
- **ROUGE Evaluation Benchmark**:
  - **ROUGE-1**: Overlap of unigrams between predicted summary and reference highlights.
  - **ROUGE-2**: Overlap of bigrams, measuring fluency and phrase-level preservation.
  - **ROUGE-L**: Measures Longest Common Subsequence (LCS), scoring structural sentence order and flow without requiring consecutive matches.

<p align="center">
  <img src="./assets/fig_14_transformer_news_summarization.png" alt="Transformer News Summarization" width="65%">
</p>

---

<a id="part-3-transfer-learning-bert--t5-architecture"></a>
<a id="part-3-transfer-learning-bert-t5-architecture"></a>
<a id="week-3-transfer-learning-bert--t5"></a>

### Part 3: Transfer Learning, BERT & T5 Architecture

<a id="31-open-vocabulary-subword-tokenization-bpe--sentencepiece"></a>

#### 3.1 Open-Vocabulary Subword Tokenization (BPE & SentencePiece)

- **The Out-of-Vocabulary (OOV) Dilemma**:
  - Word-level tokenization requires huge vocabularies ($|V| \gt 100\text{K}$) and replaces unseen words with `<UNK>`, obliterating names, technical jargon, and inflected forms.
  - Character-level tokenization eliminates `<UNK>` but expands sequence lengths by 5–10×, escalating the quadratic $\mathcal{O}(L^2)$ attention compute cost and diluting token-level semantic features.
- **Byte Pair Encoding (BPE) Compression**:
  - Starts with a vocabulary initialized to all unique characters in the training corpus plus an end-of-word delimiter.
  - Iteratively scans the corpus, tallies the most frequent adjacent symbol pair $(c_1, c_2)$, and replaces occurrences with a newly merged token $c_{12}$:

$$
P(\text{pair}) = \frac{\operatorname{count}(c_1, c_2)}{\sum_{(u, v)} \operatorname{count}(u, v)}
$$

  - Iteration terminates when the vocabulary reaches a predetermined budget (e.g., 32,000 tokens), naturally segmenting frequent words as single tokens and rare words into meaningful subword roots (e.g., `"un" + "condition" + "ally"`).
- **SentencePiece Tokenizer (Kudo & Richardson, 2018)**:
  - Treats the input text as a raw stream of characters/bytes, treating whitespace as an ordinary token character (`_`, U+2581).
  - Eliminates the need for language-specific heuristic pre-tokenizers (crucial for languages without explicit whitespace like Chinese, Japanese, and Thai).
  - **Lossless Reversibility**: Reversible string reconstruction without ambiguity:

$$
\operatorname{Detokenize}(\operatorname{Tokenize}(S)) \equiv S
$$

- **Unigram Language Model Tokenization**:
  - An alternative subword algorithm in SentencePiece that initializes an overcomplete vocabulary and iteratively prunes candidates based on unigram log-likelihood loss:

$$
\mathcal{L} = \sum_{s \in \mathcal{D}} \log \sum_{x \in \mathcal{S}(s)} P(x)
$$

  - Enables **Subword Regularization**: probabilistically sampling multiple valid subword segmentations during training, boosting downstream model robustness against noise and spelling errors.
- **NFKC Unicode Normalization**:
  - Pre-normalizes text using Unicode Normalization Form KC (Compatibility Decomposition, followed by Canonical Composition), collapsing stylistic font variants, full-width characters, and ligatures into canonical equivalents.

<a id="32-bidirectional-masked-language-modeling-bert"></a>

#### 3.2 Bidirectional Masked Language Modeling (BERT)

- **Bidirectional vs. Unidirectional Pre-Training**:
  - Autoregressive models (GPT) condition on preceding context only ($P(w_t \mid w_{\lt t})$), limiting token representations to left-to-right information flow.
  - BERT (Devlin et al., 2018) utilizes unconstrained bidirectional self-attention across every layer, allowing each token to simultaneously condition on both preceding and succeeding context tokens.
- **The Masked Language Model (MLM) Objective**:
  - To prevent tokens from trivially "seeing themselves" across bidirectional layers, 15% of all input token positions are randomly selected for corruption.
  - **The 80/10/10 Corruption Distribution**:
    - **80%** replaced with the special sentinel token `[MASK]`.
    - **10%** replaced with a completely random vocabulary token (preventing the model from simply memorizing that `[MASK]` is the only token requiring semantic prediction).
    - **10%** kept completely unchanged (biasing representations toward genuine real-world lexical contexts).
- **MLM Loss Computation**:
  - Softmax cross-entropy loss is evaluated exclusively over the 15% corrupted token subset $\mathcal{M}$:

$$
\mathcal{L}_{\text{MLM}}(\theta) = -\sum_{i \in \mathcal{M}} \log P\left(x_i \mid \tilde{X}; \theta\right)
$$

  - Maximizes the efficiency of gradient updates by focusing loss computation on the masked targets without wasting compute on unmasked positions.
- **BERT Structural Embedding Composition**:
  - Token representations represent the element-wise sum of three distinct embeddings:

$$
E(x) = E_{\text{token}} + E_{\text{position}} + E_{\text{segment}}
$$

    - $E_{\text{token}}$: Subword identity vector from WordPiece vocabulary.
    - $E_{\text{position}}$: Learned absolute position embedding ($pos \in [0, 512]$).
    - $E_{\text{segment}}$: Binary segment indicator differentiating sentence $A$ from sentence $B$ in paired tasks.
- **Special Sentinel Tokens**:
  - `[CLS]`: Placed at sequence index 0; its final layer representation $h_{\text{[CLS]}}$ serves as the aggregate sequence pooling representation for downstream classification.
  - `[SEP]`: Delimiter separating sentence pairs $(A, B)$ or marking the end of an input sequence.

<p align="center">
  <img src="./assets/fig_16_bert_masked_lm_loss_computation.png" alt="BERT Masked LM Loss Computation" width="60%">
</p>

<a id="33-unified-text-to-text-transfer-transformer-t5"></a>

#### 3.3 Unified Text-to-Text Transfer Transformer (T5)

- **The Text-to-Text Unification Framework (Raffel et al., 2020)**:
  - Formulates every NLP task—classification, regression, translation, summarization, and question answering—under an identical string-in, string-out autoregressive sequence generation paradigm.
  - Eliminates task-specific architectural heads (e.g., classification linear layers or span extractors); a single set of encoder-decoder weights solves all tasks.
  - Conditioned via natural language task prefixes:
    - `"cola sentence: The course is jumping well."` $\rightarrow$ `"unacceptable"`
    - `"stsb sentence1: ... sentence2: ..."` $\rightarrow$ `"3.8"`
    - `"summarize: ..."` $\rightarrow$ `"[summary string]"`
- **Self-Supervised Span-Corruption on C4**:
  - Trained on the Colossal Clean Crawled Corpus (C4)—750 GB of heuristically cleaned web text.
  - Replaces consecutive spans of tokens (average span length 3 tokens, covering 15% of the text) with individual unique sentinel tokens (`<extra_id_0>`, `<extra_id_1>`, ...):

$$
\begin{aligned}
\text{Input: } &\text{"Thank you } \langle\text{extra\_id\_0}\rangle \text{ inviting me to your } \langle\text{extra\_id\_1}\rangle \text{ party."} \\
\text{Target: } &\langle\text{extra\_id\_0}\rangle \text{ for } \langle\text{extra\_id\_1}\rangle \text{ birthday } \langle\text{extra\_id\_2}\rangle
\end{aligned}
$$

  - Substantially shortens decoder target sequence length compared to predicting the full sentence, boosting training efficiency by 2–3×.
- **Relative Position Bias Embeddings**:
  - Replaces fixed sinusoidal or learned absolute position vectors with learnable scalar bias offsets $b_{i-j}$ added directly to attention logits:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\left( \frac{QK^\top}{\sqrt{d_k}} + R \right) V, \quad R_{ij} = b_{i-j}
$$

  - **Logarithmic Distance Bucketing**:

$$
\operatorname{bucket}(d) = \begin{cases} d & \text{if } d \lt 8 \\ 8 + \lfloor 8 \cdot \frac{\log(d/8)}{\log(128/8)} \rfloor & \text{if } 8 \le d \lt 128 \\ 31 & \text{if } d \ge 128 \end{cases}
$$

    Assigns precise individual buckets to nearby tokens and exponentially wider bins to distant tokens, allowing seamless sequence generalization across varying passage lengths.

<p align="center">
  <img src="./assets/fig_15_t5_question_answering_overview.png" alt="T5 Question Answering Overview" width="60%">
</p>

<p align="center">
  <img src="./assets/fig_17_full_transformer_text_to_text.png" alt="Full Text-to-Text Transformer" width="55%">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="./assets/fig_18_t5_encoder_block.png" alt="T5 Encoder Block" width="35%">
</p>

<a id="34-closed-domain-question-answering-with-squad"></a>

#### 3.4 Closed-Domain Question Answering with SQuAD

- **SQuAD Benchmark Task Formulation**:
  - Evaluated on the Stanford Question Answering Dataset (SQuAD v1.1), consisting of reading comprehension context paragraphs paired with crowd-sourced queries.
  - Formatted into the unified T5 prompt syntax:

$$
\text{Input} = \text{"question: } \{Q\} \text{ context: } \{C\}\text{"}
$$

- **Autoregressive Generation vs. Extractive Span Classification**:
  - **Span Extraction (BERT)**: Predicts boundary classification start and end logits: $P_{\text{start}}(i)$ and $P_{\text{end}}(j)$, restricting answers strictly to contiguous subsegments of the context.
  - **Generative T5**: Autoregressively generates the exact character tokens of the answer string; inherently capable of handling unanswerable questions, synthesis, and free-form generation.
- **Evaluation Metrics & Text Normalization**:
  - Before scoring, all predicted and ground truth answer strings undergo strict canonical normalization (lowercasing, article stripping `["a", "an", "the"]`, and punctuation removal).
  - **Exact Match (EM)**: Binary metric scoring 1 if the predicted answer string matches any reference string exactly, 0 otherwise:

$$
\text{EM} = \mathbb{I}(\operatorname{normalize}(\hat{y}) == \operatorname{normalize}(y_{\text{ref}}))
$$

  - **Token-Level F1 Score**: Measures harmonic mean of precision and recall between prediction and reference token sets:

$$
\begin{aligned}
\text{Precision} = \frac{|\hat{Y} \cap Y_{\text{ref}}|}{|\hat{Y}|}, &\quad \text{Recall} = \frac{|\hat{Y} \cap Y_{\text{ref}}|}{|Y_{\text{ref}}|} \\
F_1 &= \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
\end{aligned}
$$

  - **Multi-Reference Max Scoring**: Evaluated against multiple human ground-truth answers by taking the maximum score: $F_1^* = \max_{r \in \mathcal{R}} F_1(\hat{y}, r)$.

---

<a id="part-4-reformers-reversible-networks--locality-sensitive-hashing"></a>
<a id="part-4-reformers-reversible-networks-locality-sensitive-hashing"></a>
<a id="week-4-chatbots-with-reformer--efficient-attention"></a>

### Part 4: Reformers, Reversible Networks & Locality Sensitive Hashing

<a id="41-computational--memory-bottlenecks-in-standard-transformers"></a>

#### 4.1 Computational & Memory Bottlenecks in Standard Transformers

- **The Quadratic Compute and Memory Ceiling**:
  - Full self-attention evaluates the pairwise dot-product matrix $QK^\top \in \mathbb{R}^{L \times L}$, incurring $\mathcal{O}(L^2)$ time operations and $\mathcal{O}(L^2)$ memory storage.
  - For long sequences ($L = 64{,}000$ tokens), a single attention matrix requires:

$$
64{,}000^2 \times 4 \text{ bytes (float32)} \approx 16.38 \text{ GB of VRAM per attention head}
$$

    Multiplying by 16 heads and 24 layers yields over 6 TB of memory—far exceeding hardware capacity.
- **Layer Activation Memory Scaling**:
  - In standard backpropagation, intermediate activations across all $N$ layers must be stored during the forward pass to compute gradients during the backward pass:

$$
\text{Memory}_{\text{activations}} = \mathcal{O}(N \cdot L \cdot d_{\text{model}})
$$

  - For deep networks, activation caching rapidly dominates over model parameter storage, restricting maximum batch size and sequence context window.
- **Feedforward Layer Memory Expansion**:
  - In each transformer block, the intermediate FFN projection expands the feature dimension to $d_{\text{ff}} = 4 \times d_{\text{model}}$ (e.g., $1024 \rightarrow 4096$).
  - Storing activations across wide FFN layers for thousands of tokens causes severe transient memory spikes.
- **The Reformer Triad of Architectural Innovations (Kitaev et al., 2020)**:
  - **1. Reversible Residual Networks (RevNet)**: Recomputes activations on the fly during backward passes, reducing activation depth scaling from $\mathcal{O}(N)$ to $\mathcal{O}(1)$.
  - **2. Locality Sensitive Hashing (LSH) Attention**: Replaces exhaustive $L \times L$ attention with hash-bucketed neighbor attention, reducing complexity from $\mathcal{O}(L^2)$ to $\mathcal{O}(L \log L)$.
  - **3. Activation Chunking**: Splits large feedforward operations into independent temporal chunks, suppressing peak intermediate memory footprints.

<p align="center">
  <img src="./assets/fig_23_reformer_efficient_architecture.jpg" alt="Reformer Efficient Architecture" width="60%">
</p>

<a id="42-reversible-residual-networks-revnet"></a>

#### 4.2 Reversible Residual Networks (RevNet)

- **Two-Stream Activation Partitioning**:
  - Incoming feature activations are split along the channel dimension into two identical half-dimension streams:

$$
(x_1, x_2) \in \mathbb{R}^{L \times d/2} \times \mathbb{R}^{L \times d/2}
$$

- **Alternating Forward Transformations**:
  - RevNet layers couple the two streams in an alternating residual structure:

$$
\begin{aligned}
y_1 &= x_1 + F(x_2) \\
y_2 &= x_2 + G(y_1)
\end{aligned}
$$

    where $F$ represents the attention sublayer and $G$ represents the feedforward network sublayer.
- **Exact Analytical Backward Reconstruction (Zero-Activation Caching)**:
  - During backpropagation, inputs $(x_1, x_2)$ are mathematically reconstructed in exact reverse order directly from layer outputs $(y_1, y_2)$ without loading cached activations from memory:

$$
\begin{aligned}
x_2 &= y_2 - G(y_1) \\
x_1 &= y_1 - F(x_2)
\end{aligned}
$$

- **Gradient Computation on Reconstructed Tensors**:
  - As soon as $(x_1, x_2)$ are reconstructed, gradients with respect to sublayer parameters are computed and accumulated immediately:

$$
\nabla_{\theta_F} \mathcal{L} = \left(\frac{\partial F(x_2)}{\partial \theta_F}\right)^\top \frac{\partial \mathcal{L}}{\partial y_1}, \quad \nabla_{\theta_G} \mathcal{L} = \left(\frac{\partial G(y_1)}{\partial \theta_G}\right)^\top \frac{\partial \mathcal{L}}{\partial y_2}
$$

  - The activations are discarded immediately after gradient evaluation, freeing accelerator memory.
- **Memory Depth Invariance**:
  - Because only the final layer activations need to be held in memory to start the backward chain, activation memory scaling becomes strictly $\mathcal{O}(1)$ independent of layer depth $N$.
- **Feedforward Activation Chunking**:
  - Because FFN operates across positions independently, the execution can be chunked into $C$ contiguous positional slices:

$$
\operatorname{FFN}(x) = \left[\operatorname{FFN}(x_{[1:c]}); \, \operatorname{FFN}(x_{[c+1:2c]}); \, \dots\right]
$$

    drastically reducing peak transient memory without modifying mathematical outputs.

<p align="center">
  <img src="./assets/fig_21_reversible_residual_layers.png" alt="Reversible Residual Layers" width="65%">
</p>

<a id="43-locality-sensitive-hashing-lsh-attention"></a>

#### 4.3 Locality Sensitive Hashing (LSH) Attention

- **Shared Query-Key Formulation ($Q = K$)**:
  - In self-attention, queries and keys represent projections of the same token sequence.
  - Enforcing $Q = K$ and unit-normalizing $\|q_i\|_2 = 1$ ensures that dot-product similarity is strictly monotonic with cosine angle:

$$
q_i \cdot k_j = \cos(\theta_{ij})
$$

- **Locality Sensitive Hashing via Random Hyperplanes**:
  - Draws a fixed random projection matrix $R \in \mathbb{R}^{d_k \times b/2}$.
  - Computes random projection coordinates $[x R; -x R]$ and assigns each vector to the index of its maximal projection:

$$
h(x) = \operatorname{argmax}\left( [x R; -x R] \right)
$$

  - For any two unit vectors $x, y$ separated by angle $\theta$:

$$
P(h(x) = h(y)) = 1 - \frac{\theta(x, y)}{\pi}
$$

    Vectors pointing in nearly identical directions fall into the same hash bucket with high probability.
- **The 4-Step LSH Attention Execution Pipeline**:
  - **1. Hash Bucket Assignment**: Map each of the $L$ tokens to a bucket ID using $h(q_i)$.
  - **2. Sequence Sorting by Hash**: Sort tokens by bucket indices ($\pi = \operatorname{argsort}(h(q_i))$), clustering semantically similar tokens into contiguous blocks.
  - **3. Chunked Partitioning**: Divide the sorted sequence into fixed-size chunks of length $m = 2L / n_{\text{buckets}}$.
  - **4. Local Windowed Attention**: Each token computes dot-product attention exclusively against tokens within its own chunk and the immediately preceding chunk.
- **Causal and Self-Attention Masking in LSH**:
  - **Self-Masking**: In shared $QK$ attention, $q_i \cdot q_i = 1$ is always the maximum possible score. Tokens are explicitly masked from attending to themselves to prevent trivial self-reinforcing loops.
  - **Cross-Bucket Masking**: If a chunk contains tokens from multiple hash buckets, attention across differing bucket boundaries is masked with $-\infty$.
- **Multi-Round Hashing for High Recall**:
  - A single random hash might split near neighbors near a hyperplane boundary.
  - Running $n_{\text{rounds}}$ independent hashing rounds with distinct random projection matrices $R_1, \dots, R_{n_{\text{rounds}}}$ reduces the probability of missing true nearest neighbors exponentially:

$$
P(\text{miss}) = \left( 1 - P(h(x) = h(y)) \right)^{n_{\text{rounds}}}
$$

  - Taking the union of candidate neighbor sets across rounds achieves near-identical accuracy to full attention while scaling at $\mathcal{O}(L \log L)$.

<a id="44-task-oriented-dialogue-chatbot-with-reformer-architecture"></a>

#### 4.4 Task-Oriented Dialogue Chatbot with Reformer Architecture

- **Multi-Domain MultiWOZ 2.0 Benchmark**:
  - The Cambridge Multi-Domain Wizard-of-Oz benchmark consists of 10,000+ complex multi-turn dialogues spanning 7 distinct public service domains: `attraction`, `hospital`, `hotel`, `police`, `restaurant`, `taxi`, and `train`.
- **Relational Domain Knowledge Bases**:
  - Pre-compiled JSON and tabular databases containing real Cambridge timetables, telephone directories, address registries, price tiers, and star ratings.
- **Dialogue State Tracking (DST) & Slot Filling**:
  - Tracks user constraints dynamically across conversational turns (e.g., `restaurant-food = "italian"`, `restaurant-pricerange = "moderate"`, `hotel-area = "centre"`).
  - Handles cross-domain slot transfers (e.g., booking a taxi whose departure matches the train arrival time from a previous turn).
- **Entity Delexicalization Strategy**:
  - Replaces specific database values in utterances with generic semantic placeholders (e.g., `"The Golden Curry"` $\rightarrow$ `"[restaurant_name]"`, `"01223 358700"` $\rightarrow$ `"[restaurant_phone]"`).
  - Prevents the language model from memorizing exact dataset phone numbers or addresses, forcing it to learn transferable communicative intent.
- **End-to-End Generative Dialogue Pipeline**:
  - Formats conversational history into an autoregressive prompt:

$$
\text{Prompt} = \text{"user: } \{U_t\} \text{ system: } \{S_t\} \dots \text{"}
$$

  - The pre-trained Reformer generates system dialogue responses conditionally guided by ontology constraints and database availability matches.
- **Interactive Multi-Turn Inference**:
  - Ingestion of live user queries $\rightarrow$ subword tokenization with SentencePiece $\rightarrow$ state tracking & database query filtering $\rightarrow$ autoregressive generation via Reformer $\rightarrow$ lexicalization of placeholder slots into formatted final responses.

<p align="center">
  <img src="./assets/fig_24_multiwoz_dialogue_chatbot.jpg" alt="MultiWOZ Chatbot" width="60%">
</p>

---

<a id="core-utility-package-utils"></a>
<a id="core-utility-package--utils"></a>


## Core Utility Package (`utils/`)

All shared helper functions, offline dataset loaders, metric calculators, and assignment verification test suites are consolidated in the modular `utils/` package:

```
utils/
├── __init__.py        # Public API exports & package initialization
├── utils.py           # Core implementation engine, path resolver & NLP helpers
├── utils_nb.py        # Backward-compatibility alias forwarding utils.py
├── w1_unittest.py     # Week 1 NMT with Attention assignment unit tests
├── w4_unittest.py     # Week 4 Reformer Chatbot assignment unit tests
└── README.md          # Package architecture & API reference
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

Start JupyterLab or classic Jupyter Notebook to interactively explore, execute, and verify all 13 curriculum notebooks:

```bash
# Launch JupyterLab (Recommended)
jupyter lab

# Or launch classic Jupyter Notebook
jupyter notebook
```

---

<a id="license"></a>

## 📄 License

This repository is licensed under the **MIT License**. See the [`LICENSE`](LICENSE) file for complete details.

---

<a id="connect-with-me"></a>

## 🔗 Connect with Me

<div align="center">

[![Portfolio](https://img.shields.io/badge/Portfolio-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://mohdfaizy.vercel.app)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/mohd-faizy/)
[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/mohd-faizy)
[![Credly](https://img.shields.io/badge/Credly-FF6B00?style=for-the-badge&logo=credly&logoColor=white)](https://www.credly.com/users/mohd-faizy)
[![Twitter](https://img.shields.io/badge/Twitter-1DA1F2?style=for-the-badge&logo=twitter&logoColor=white)](https://twitter.com/F4izy)
[![Stack Exchange](https://img.shields.io/badge/Stack_Exchange-1E5397?style=for-the-badge&logo=stack-exchange&logoColor=white)](https://ai.stackexchange.com/users/36737/faizy)

</div>
