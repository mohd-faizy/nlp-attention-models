"""
Unified utilities module for NLP with Attention Models.
Consolidates preprocessing, dataset loaders, linear algebra, custom neural network layers,
automated offline NLTK corpora registration, intelligent path resolution, and assignment unit test suites.
"""

import os
import re
import string
import json
import gzip
import pickle
import numpy as np

# ---------------------------------------------------------------------------
# Offline NLTK Corpora Auto-Registration
# ---------------------------------------------------------------------------
UTILS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(UTILS_DIR)
NLTK_LOCAL_PATH = os.path.join(ROOT_DIR, "data", "corpora", "nltk_data")

try:
    import nltk
    if os.path.isdir(NLTK_LOCAL_PATH) and NLTK_LOCAL_PATH not in nltk.data.path:
        nltk.data.path.insert(0, NLTK_LOCAL_PATH)
except ImportError:
    nltk = None

tweet_tokenizer = None
stopwords_english = None
stemmer = None

if nltk is not None:
    try:
        from nltk.tokenize import TweetTokenizer, word_tokenize
        from nltk.corpus import stopwords, twitter_samples
        from nltk.stem import PorterStemmer

        tweet_tokenizer = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)
        stemmer = PorterStemmer()
        try:
            stopwords_english = set(stopwords.words("english"))
        except Exception:
            stopwords_english = set()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Intelligent Path Resolution
# ---------------------------------------------------------------------------
PATH_CATALOG = {
    # Tabular features & databases
    "attraction_db.json": os.path.join(ROOT_DIR, "data", "features", "attraction_db.json"),
    "data/attraction_db.json": os.path.join(ROOT_DIR, "data", "features", "attraction_db.json"),
    "hospital_db.json": os.path.join(ROOT_DIR, "data", "features", "hospital_db.json"),
    "data/hospital_db.json": os.path.join(ROOT_DIR, "data", "features", "hospital_db.json"),
    "hotel_db.json": os.path.join(ROOT_DIR, "data", "features", "hotel_db.json"),
    "data/hotel_db.json": os.path.join(ROOT_DIR, "data", "features", "hotel_db.json"),
    "police_db.json": os.path.join(ROOT_DIR, "data", "features", "police_db.json"),
    "data/police_db.json": os.path.join(ROOT_DIR, "data", "features", "police_db.json"),
    "restaurant_db.json": os.path.join(ROOT_DIR, "data", "features", "restaurant_db.json"),
    "data/restaurant_db.json": os.path.join(ROOT_DIR, "data", "features", "restaurant_db.json"),
    "taxi_db.json": os.path.join(ROOT_DIR, "data", "features", "taxi_db.json"),
    "data/taxi_db.json": os.path.join(ROOT_DIR, "data", "features", "taxi_db.json"),
    "train_db.json": os.path.join(ROOT_DIR, "data", "features", "train_db.json"),
    "data/train_db.json": os.path.join(ROOT_DIR, "data", "features", "train_db.json"),
    "ontology.json": os.path.join(ROOT_DIR, "data", "features", "ontology.json"),
    "data/ontology.json": os.path.join(ROOT_DIR, "data", "features", "ontology.json"),
    "slot_descriptions.json": os.path.join(ROOT_DIR, "data", "features", "slot_descriptions.json"),
    "data/slot_descriptions.json": os.path.join(ROOT_DIR, "data", "features", "slot_descriptions.json"),
    "system_acts.json": os.path.join(ROOT_DIR, "data", "features", "system_acts.json"),
    "data/system_acts.json": os.path.join(ROOT_DIR, "data", "features", "system_acts.json"),
    "testListFile.txt": os.path.join(ROOT_DIR, "data", "features", "testListFile.txt"),
    "data/testListFile.txt": os.path.join(ROOT_DIR, "data", "features", "testListFile.txt"),
    "valListFile.txt": os.path.join(ROOT_DIR, "data", "features", "valListFile.txt"),
    "data/valListFile.txt": os.path.join(ROOT_DIR, "data", "features", "valListFile.txt"),
    "README": os.path.join(ROOT_DIR, "data", "features", "README"),
    "data/README": os.path.join(ROOT_DIR, "data", "features", "README"),
    "tokenization.md": os.path.join(ROOT_DIR, "data", "features", "dialogue_tokenization.md"),
    "data/tokenization.md": os.path.join(ROOT_DIR, "data", "features", "dialogue_tokenization.md"),

    # Embeddings & Pre-trained weights
    "weights": os.path.join(ROOT_DIR, "data", "embeddings", "reformer_chatbot_weights.pkl"),
    "chatbot_model1.pkl.gz": os.path.join(ROOT_DIR, "data", "embeddings", "chatbot_model1.pkl.gz"),
    "model.pkl.gz": os.path.join(ROOT_DIR, "data", "embeddings", "model.pkl.gz"),
    "model_squad.pkl.gz": os.path.join(ROOT_DIR, "data", "embeddings", "model_squad.pkl.gz"),
    "reformer_chatbot_weights.pkl": os.path.join(ROOT_DIR, "data", "embeddings", "reformer_chatbot_weights.pkl"),
    "reformer_chatbot_weights.pkl.gz": os.path.join(ROOT_DIR, "data", "embeddings", "reformer_chatbot_weights.pkl.gz"),
    "nmt_config.gin": os.path.join(ROOT_DIR, "data", "embeddings", "nmt_config.gin"),
    "reformer_config.gin": os.path.join(ROOT_DIR, "data", "embeddings", "reformer_config.gin"),

    # Dictionaries & Vocabularies
    "ende_32k.subword": os.path.join(ROOT_DIR, "data", "dictionaries", "ende_32k.subword"),
    "data/ende_32k.subword": os.path.join(ROOT_DIR, "data", "dictionaries", "ende_32k.subword"),
    "summarize32k.subword.subwords": os.path.join(ROOT_DIR, "data", "dictionaries", "summarize32k.subword.subwords"),
    "vocab_dir/summarize32k.subword.subwords": os.path.join(ROOT_DIR, "data", "dictionaries", "summarize32k.subword.subwords"),
    "sentencepiece.model": os.path.join(ROOT_DIR, "data", "dictionaries", "sentencepiece.model"),
    "en_32k.sentencepiece": os.path.join(ROOT_DIR, "data", "dictionaries", "en_32k.sentencepiece"),
    "en_32k.sentencepiece.vocab": os.path.join(ROOT_DIR, "data", "dictionaries", "en_32k.sentencepiece.vocab"),
    "en_32k.subword": os.path.join(ROOT_DIR, "data", "dictionaries", "en_32k.subword"),
    "en_8k.subword": os.path.join(ROOT_DIR, "data", "dictionaries", "en_8k.subword"),
    "data/vocab/en_32k.subword": os.path.join(ROOT_DIR, "data", "dictionaries", "en_32k.subword"),
    "data/vocab/en_8k.subword": os.path.join(ROOT_DIR, "data", "dictionaries", "en_8k.subword"),

    # Corpora & text data
    "data.txt": os.path.join(ROOT_DIR, "data", "corpora", "data.txt"),
    "inputs_targets_pairs_file.txt": os.path.join(ROOT_DIR, "data", "corpora", "inputs_targets_pairs_file.txt"),
    "test.out": os.path.join(ROOT_DIR, "data", "corpora", "test.out"),
    "wmt19_src.txt": os.path.join(ROOT_DIR, "data", "corpora", "wmt19_src.txt"),
    "wmt19_ref.txt": os.path.join(ROOT_DIR, "data", "corpora", "wmt19_ref.txt"),
    "wmt19_can.txt": os.path.join(ROOT_DIR, "data", "corpora", "wmt19_can.txt"),
    "data/": os.path.join(ROOT_DIR, "data", "corpora"),
    "vocab_dir/": os.path.join(ROOT_DIR, "data", "dictionaries"),
}

VOCAB_FILE = 'ende_32k.subword'
VOCAB_DIR = os.path.join(ROOT_DIR, 'data', 'dictionaries')


def resolve_path(filepath, category=None):
    """
    Intelligently resolves a file or folder path into the reorganized repository structure.
    Checks exact matches, known catalog mappings, and subdirectories under data/ and assets/.
    """
    if not filepath:
        return filepath

    if os.path.exists(filepath):
        return filepath

    rel_candidate = os.path.join(ROOT_DIR, filepath)
    if os.path.exists(rel_candidate):
        return rel_candidate

    norm_key = filepath.replace("\\", "/")
    if norm_key in PATH_CATALOG and os.path.exists(PATH_CATALOG[norm_key]):
        return PATH_CATALOG[norm_key]

    base_name = os.path.basename(filepath)
    if base_name in PATH_CATALOG and os.path.exists(PATH_CATALOG[base_name]):
        return PATH_CATALOG[base_name]

    search_dirs = [
        os.path.join(ROOT_DIR, "data", "features"),
        os.path.join(ROOT_DIR, "data", "embeddings"),
        os.path.join(ROOT_DIR, "data", "dictionaries"),
        os.path.join(ROOT_DIR, "data", "corpora"),
        os.path.join(ROOT_DIR, "assets"),
    ]

    for s_dir in search_dirs:
        candidate = os.path.join(s_dir, base_name)
        if os.path.exists(candidate):
            return candidate

    return filepath


def get_dict(file_name):
    """
    Loads a translation dictionary or lookup file with automatic path resolution.
    """
    resolved = resolve_path(file_name)
    d = {}
    if os.path.exists(resolved):
        with open(resolved, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    d[parts[0]] = parts[1]
    return d


def load_json(directory, file):
    """
    Helper function to load a JSON database with intelligent path resolution.
    """
    target = os.path.join(directory, file) if directory else file
    resolved = resolve_path(target)
    with open(resolved, "r", encoding="utf-8", errors="ignore") as fp:
        return json.load(fp)


def get_conversation(file, data):
    """
    Extracts text utterances from a MultiWOZ dialogue log.
    """
    conv = ""
    if file in data and "log" in data[file]:
        for i, turn in enumerate(data[file]["log"]):
            speaker = f" Person {1 if i % 2 == 0 else 2}: "
            conv += speaker + turn.get("text", "")
    return conv


# ---------------------------------------------------------------------------
# NLP & Metric Helpers
# ---------------------------------------------------------------------------
def jaccard_similarity(candidate, reference):
    """Returns the Jaccard similarity between two token lists."""
    can_unigram_set, ref_unigram_set = set(candidate), set(reference)
    joint_elems = can_unigram_set.intersection(ref_unigram_set)
    all_elems = can_unigram_set.union(ref_unigram_set)
    if not all_elems:
        return 0.0
    return len(joint_elems) / len(all_elems)


def weighted_avg_overlap(similarity_fn, samples, log_probs):
    """Returns the weighted mean of each candidate sentence in the samples."""
    scores = {}
    for index_candidate, candidate in enumerate(samples):
        overlap, weight_sum = 0.0, 0.0
        for index_sample, (sample, logp) in enumerate(zip(samples, log_probs)):
            if index_candidate == index_sample:
                continue
            sample_p = float(np.exp(logp))
            weight_sum += sample_p
            sample_overlap = similarity_fn(candidate, sample)
            overlap += sample_p * sample_overlap
        scores[index_candidate] = overlap / weight_sum if weight_sum > 0 else 0.0
    return scores


def bleu_score(reference, candidate):
    """Calculates unigram BLEU score between reference and candidate token lists."""
    ref_counts = {}
    for tok in reference:
        ref_counts[tok] = ref_counts.get(tok, 0) + 1
    cand_counts = {}
    for tok in candidate:
        cand_counts[tok] = cand_counts.get(tok, 0) + 1
    clipped_matches = 0
    for tok, c in cand_counts.items():
        clipped_matches += min(c, ref_counts.get(tok, 0))
    precision = clipped_matches / max(len(candidate), 1)
    bp = 1.0 if len(candidate) > len(reference) else np.exp(1.0 - len(reference) / max(len(candidate), 1))
    return bp * precision


# ---------------------------------------------------------------------------
# Unit Test Suites for Assignments (Week 1 & Week 4)
# ---------------------------------------------------------------------------

# --- Week 1 Unit Tests ---
def test_input_encoder_fn(input_encoder_fn):
    target = input_encoder_fn
    success, fails = 0, 0
    input_vocab_size = 10
    d_model = 2
    n_encoder_layers = 6
    encoder = target(input_vocab_size, d_model, n_encoder_layers)
    lstms = "\n".join([f'  LSTM_{d_model}'] * n_encoder_layers)
    expected = f"Serial[\n  Embedding_{input_vocab_size}_{d_model}\n{lstms}\n]"
    proposed = str(encoder)
    try:
        assert proposed.replace(" ", "") == expected.replace(" ", "")
        success += 1
    except Exception:
        fails += 1
        print("Wrong model. \nProposed:\n%s" % proposed, "\nExpected:\n%s" % expected)

    import trax
    try:
        assert isinstance(encoder, trax.layers.combinators.Serial)
        success += 1
        try:
            assert len(encoder.sublayers) == (n_encoder_layers + 1)
            success += 1
        except Exception:
            fails += 1
            print('The number of sublayers does not match %s <> %s' % (len(encoder.sublayers), n_encoder_layers + 1))
    except Exception:
        fails += 1
        print("The encoder is not an object of ", trax.layers.combinators.Serial)

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")


def test_pre_attention_decoder_fn(pre_attention_decoder_fn):
    target = pre_attention_decoder_fn
    success, fails = 0, 0
    mode = 'train'
    target_vocab_size = 10
    d_model = 2
    decoder = target(mode, target_vocab_size, d_model)
    expected = f"Serial[\n  ShiftRight(1)\n  Embedding_{target_vocab_size}_{d_model}\n  LSTM_{d_model}\n]"
    proposed = str(decoder)
    try:
        assert proposed.replace(" ", "") == expected.replace(" ", "")
        success += 1
    except Exception:
        fails += 1
        print("Wrong model. \nProposed:\n%s" % proposed, "\nExpected:\n%s" % expected)

    import trax
    try:
        assert isinstance(decoder, trax.layers.combinators.Serial)
        success += 1
        try:
            assert len(decoder.sublayers) == 3
            success += 1
        except Exception:
            fails += 1
            print('The number of sublayers does not match %s <> 3' % len(decoder.sublayers))
    except Exception:
        fails += 1
        print("The decoder is not an object of ", trax.layers.combinators.Serial)

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")


def test_prepare_attention_input(prepare_attention_input):
    from trax.fastmath import numpy as fastnp
    target = prepare_attention_input
    success, fails = 0, 0
    enc_act = fastnp.array([[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
                            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 0, 0]]])
    dec_act = fastnp.array([[[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0]],
                            [[2, 0, 2, 0], [0, 2, 0, 2], [0, 0, 0, 0]]])
    inputs = fastnp.array([[1, 2, 3], [1, 4, 0]])
    exp_mask = fastnp.array([[[[1., 1., 1.], [1., 1., 1.], [1., 1., 1.]]],
                             [[[1., 1., 0.], [1., 1., 0.], [1., 1., 0.]]]])
    queries, keys, values, mask = target(enc_act, dec_act, inputs)
    try:
        assert fastnp.allclose(queries, dec_act)
        success += 1
    except Exception:
        fails += 1
        print("Queries does not match decoder activations")
    try:
        assert fastnp.allclose(keys, enc_act)
        success += 1
    except Exception:
        fails += 1
        print("Keys does not match encoder activations")
    try:
        assert fastnp.allclose(values, enc_act)
        success += 1
    except Exception:
        fails += 1
        print("Values does not match encoder activations")
    try:
        assert fastnp.allclose(mask, exp_mask)
        success += 1
    except Exception:
        fails += 1
        print("Mask does not match expected tensor.")

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")


def test_NMTAttn(NMTAttn):
    test_cases = [
        {"name": "simple_test_check",
         "expected": "Serial_in2_out2[\n  Select[0,1,0,1]_in2_out4\n  Parallel_in2_out2[\n    Serial[\n      Embedding_33300_1024\n      LSTM_1024\n      LSTM_1024\n    ]\n    Serial[\n      ShiftRight(1)\n      Embedding_33300_1024\n      LSTM_1024\n    ]\n  ]\n  PrepareAttentionInput_in3_out4\n  Serial_in4_out2[\n    Branch_in4_out3[\n      None\n      Serial_in4_out2[\n        Parallel_in3_out3[\n          Dense_1024\n          Dense_1024\n          Dense_1024\n        ]\n        PureAttention_in4_out2\n        Dense_1024\n      ]\n    ]\n    Add_in2\n  ]\n  Select[0,2]_in3_out2\n  LSTM_1024\n  LSTM_1024\n  Dense_33300\n  LogSoftmax\n]",
         "error": "The NMTAttn is not defined properly."},
        {"name": "layer_len_check", "expected": 9,
         "error": "We found {} layers in your model. It should be 9."},
        {"name": "selection_layer_check",
         "expected": ["Select[0,1,0,1]_in2_out4", "Select[0,2]_in3_out2"],
         "error": "Look at your selection layers."}
    ]
    success, fails = 0, 0
    for test_case in test_cases:
        try:
            if test_case['name'] == "simple_test_check":
                assert test_case["expected"] == str(NMTAttn())
                success += 1
            if test_case['name'] == "layer_len_check":
                if test_case["expected"] == len(NMTAttn().sublayers):
                    success += 1
                else:
                    fails += 1
            if test_case['name'] == "selection_layer_check":
                model = NMTAttn()
                output = [str(model.sublayers[0]), str(model.sublayers[4])]
                if test_case["expected"] == output:
                    success += 1
                else:
                    fails += 1
        except Exception:
            fails += 1

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")


def test_train_task(train_task):
    import trax
    target = train_task
    success, fails = 0, 0
    try:
        strlabel = str(target._labeled_data)
        assert "generator" in strlabel and "add_loss_weights" in strlabel
        success += 1
    except Exception:
        fails += 1
    try:
        assert str(target._loss_layer) == "CrossEntropyLoss_in3"
        success += 1
    except Exception:
        fails += 1
    try:
        assert isinstance(target.optimizer, trax.optimizers.adam.Adam)
        success += 1
    except Exception:
        fails += 1
    try:
        assert target._n_steps_per_checkpoint == 10
        success += 1
    except Exception:
        fails += 1

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")


def test_next_symbol(next_symbol, model):
    target = next_symbol
    success, fails = 0, 0
    tokens_en = np.array([[17332, 140, 172, 207, 1]])
    try:
        next_de_tokens = target(model, tokens_en, [], 0.0)
        assert isinstance(next_de_tokens, tuple) and len(next_de_tokens) == 2
        assert isinstance(next_de_tokens[0], (int, np.integer))
        success += 1
    except Exception:
        fails += 1

    try:
        next_de_tokens = target(model, tokens_en, [18477], 0.0)
        assert np.allclose([next_de_tokens[0], next_de_tokens[1]], [140, -0.000217437744], atol=1e-3)
        success += 1
    except Exception:
        fails += 1

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")


def test_sampling_decode(sampling_decode, model):
    success, fails = 0, 0
    v_file = resolve_path("ende_32k.subword")
    v_dir = os.path.dirname(v_file)
    v_base = os.path.basename(v_file)
    try:
        out1 = sampling_decode("I eat soup.", model, temperature=0, vocab_file=v_base, vocab_dir=v_dir)
        assert out1[2] == 'Ich iss Suppe.'
        success += 1
    except Exception:
        fails += 1

    try:
        out2 = sampling_decode("I like your shoes.", model, temperature=0, vocab_file=v_base, vocab_dir=v_dir)
        assert out2[2] == 'Ich mag Ihre Schuhe.'
        success += 1
    except Exception:
        fails += 1

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")


def test_rouge1_similarity(rouge1_similarity):
    test_cases = [
        {"input": [[1, 2, 3], [1, 2, 3, 4]], "expected": 0.8571428571428571},
        {"input": [[2, 1], [3, 1]], "expected": 0.5},
        {"input": [[2], [3]], "expected": 0.0},
        {"input": [[0] * 100 + [2] * 100, [0] * 100 + [1] * 100], "expected": 0.5}
    ]
    success, fails = 0, 0
    for tc in test_cases:
        try:
            assert abs(tc["expected"] - rouge1_similarity(*tc['input'])) < 1e-6
            success += 1
        except Exception:
            fails += 1

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")


def test_average_overlap(average_overlap):
    target = average_overlap
    success, fails = 0, 0
    test_cases = [
        {"input": [jaccard_similarity, [[1, 2], [3, 4], [1, 2], [3, 5]]],
         "expected": {0: 0.3333333333333333, 1: 0.1111111111111111, 2: 0.3333333333333333, 3: 0.1111111111111111}},
        {"input": [jaccard_similarity, [[1, 2], [3, 4], [1, 2, 5], [3, 5], [3, 4, 1]]],
         "expected": {0: 0.22916666666666666, 1: 0.25, 2: 0.2791666666666667, 3: 0.20833333333333331, 4: 0.3416666666666667}}
    ]
    for tc in test_cases:
        try:
            output = target(*tc['input'])
            for x in output:
                assert abs(output[x] - tc['expected'][x]) < 1e-5
                success += 1
        except Exception:
            fails += 1

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")


def test_mbr_decode(mbr_decode, model):
    target = mbr_decode
    success, fails = 0, 0
    v_file = resolve_path("ende_32k.subword")
    v_dir = os.path.dirname(v_file)
    v_base = os.path.basename(v_file)
    test_cases = [
        {"input": "I am hungry", "expected": "Ich bin hungrig."},
        {"input": 'Congratulations!', "expected": 'Herzlichen Glückwunsch!'},
        {"input": 'You have completed the assignment!', "expected": 'Sie haben die Abtretung abgeschlossen!'}
    ]
    for tc in test_cases:
        try:
            result = target(tc['input'], 4, weighted_avg_overlap, jaccard_similarity,
                            model, 0.0, vocab_file=v_base, vocab_dir=v_dir)
            assert result[0] == tc['expected']
            success += 1
        except Exception:
            fails += 1

    try:
        result = target(test_cases[0]['input'], 4, weighted_avg_overlap, jaccard_similarity,
                        model, 0.5, vocab_file=v_base, vocab_dir=v_dir)
        assert max(result[2], key=result[2].get) == result[1]
        success += 1
    except Exception:
        fails += 1

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")


# --- Week 4 Unit Tests ---
def test_get_conversation(target):
    data = {'file1.json': {'log': [{'text': 'hi'}, {'text': 'hello'}, {'text': 'nice'}]},
            'file2.json': {'log': [{'text': 'a b'}, {'text': ''}, {'text': 'good '}, {'text': 'no?'}]}}
    res1 = target('file1.json', data)
    res2 = target('file2.json', data)
    expected1 = ' Person 1: hi Person 2: hello Person 1: nice'
    expected2 = ' Person 1: a b Person 2:  Person 1: good  Person 2: no?'
    success, fails = 0, 0
    if res1 == expected1:
        success += 1
    else:
        fails += 1
    if res2 == expected2:
        success += 1
    else:
        fails += 1

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")


def test_reversible_layer_forward(target):
    f1 = lambda x: x + 2
    g1 = lambda x: x * 3
    f2 = lambda x: x + 1
    g2 = lambda x: x * 2
    input_vector1 = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    expected1 = np.array([8, 10, 12, 14, 29, 36, 43, 50])
    input_vector2 = np.array([1] * 128)
    expected2 = np.array([3] * 64 + [7] * 64)
    success, fails = 0, 0
    try:
        res = target(input_vector1, f1, g1)
        assert isinstance(res, np.ndarray) and np.allclose(res, expected1)
        success += 1
    except Exception:
        fails += 1

    try:
        res = target(input_vector2, f2, g2)
        assert np.allclose(res, expected2)
        success += 1
    except Exception:
        fails += 1

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")


def test_reversible_layer_reverse(target):
    f1 = lambda x: x + 2
    g1 = lambda x: x * 3
    f2 = lambda x: x + 1
    g2 = lambda x: x * 2
    input_vector1 = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    expected1 = np.array([-3, 0, 3, 6, 2, 0, -2, -4])
    input_vector2 = np.array([1] * 128)
    expected2 = np.array([1] * 64 + [-1] * 64)
    success, fails = 0, 0
    try:
        res = target(input_vector1, f1, g1)
        assert isinstance(res, np.ndarray) and np.allclose(res, expected1)
        success += 1
    except Exception:
        fails += 1

    try:
        res = target(input_vector2, f2, g2)
        assert np.allclose(res, expected2)
        success += 1
    except Exception:
        fails += 1

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")


def test_ReformerLM(target):
    test_cases = [
        {"name": "layer_len_check", "expected": 11},
        {"name": "simple_test_check",
         "expected": "Serial[ShiftRight(1)Embedding_train_512DropoutPositionalEncodingDup_out2ReversibleSerial_in2_out2[ReversibleHalfResidualV2_in2_out2[Serial[LayerNorm]SelfAttention]ReversibleSwap_in2_out2ReversibleHalfResidualV2_in2_out2[Serial[LayerNormDense_2048DropoutFastGeluDense_512Dropout]]ReversibleSwap_in2_out2ReversibleHalfResidualV2_in2_out2[Serial[LayerNorm]SelfAttention]ReversibleSwap_in2_out2ReversibleHalfResidualV2_in2_out2[Serial[LayerNormDense_2048DropoutFastGeluDense_512Dropout]]ReversibleSwap_in2_out2]Concatenate_in2LayerNormDropoutDense_trainLogSoftmax]"}
    ]
    temp_model = target('train')
    success, fails = 0, 0
    for tc in test_cases:
        try:
            if tc['name'] == "simple_test_check":
                assert tc["expected"] == str(temp_model).replace(' ', '').replace('\n', '')
                success += 1
            if tc['name'] == "layer_len_check":
                assert tc["expected"] == len(temp_model.sublayers)
                success += 1
        except Exception:
            fails += 1

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")


def test_tasks(train_task, eval_task):
    import trax
    success, fails = 0, 0
    try:
        assert "generator" in str(train_task._labeled_data) and "add_loss_weights" in str(train_task._labeled_data)
        success += 1
    except Exception:
        fails += 1
    try:
        assert str(train_task._loss_layer) == "CrossEntropyLoss_in3"
        success += 1
    except Exception:
        fails += 1
    try:
        assert isinstance(train_task.optimizer, trax.optimizers.adam.Adam)
        success += 1
    except Exception:
        fails += 1
    try:
        assert train_task._n_steps_per_checkpoint == 10
        success += 1
    except Exception:
        fails += 1

    try:
        assert "generator" in str(eval_task._labeled_data) and "add_loss_weights" in str(eval_task._labeled_data)
        success += 1
    except Exception:
        fails += 1
    try:
        assert str(eval_task._metrics).replace(' ', '') == "[CrossEntropyLoss_in3,Accuracy_in3]"
        success += 1
    except Exception:
        fails += 1

    if fails == 0:
        print("\033[92m All tests passed")
    else:
        print('\033[92m', success, " Tests passed\n\033[91m", fails, " Tests failed")
