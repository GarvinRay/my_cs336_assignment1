import multiprocessing as mp

import regex as re
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from cs336_basics.pretokenization_example import find_chunk_boundaries

GPT2_PATTERN = r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"


# T(N * V) -> T(N + kV)
# TODO speed up by maintain the position.
def apply_merge(tokens: list[bytes], pair: tuple[bytes, bytes]) -> list[bytes]:
    """a helper function to merge token in f"""
    new_tokens = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
            new_tokens.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            new_tokens.append(tokens[i])
            i += 1
    return new_tokens


def get_pair_counts(corpus: list) -> dict[tuple[bytes, bytes], int]:
    """Get the counts of all token pairs in the corpus.

    This function takes a list of tokenized sentences and counts the occurrences
    of each adjacent token pair.

    Args:
        corpus (list): A list of tokenized sentences, where each sentence is a list of bytes.

    Returns:
        dict[tuple[bytes,bytes],int]: A dictionary mapping token pairs to their counts.
    """
    counts = {}
    for tokens in corpus:
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            counts[pair] = counts.get(pair, 0) + 1
    return counts


def bpe_tokenizer(
    input_path: str, vocab_size: int, special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """

    Args:
        input_path (str): Path to a text file with BPE tokenizer training data.
        vocab_size (int): A positive integer that defines the maximum final vocabulary size.
        special_tokens (list[str]): A list of strings to add to the vocabulary. These special tokens do not otherwise affect BPE training.

    Returns:
        dict[int, bytes]:The tokenizer vocabulary, a mapping from int (token ID in the vocabulary) to bytes (token bytes).
        list[tuple[bytes, bytes]]:A list of BPE merges produced from training. Each list item is a tuple of bytes (<token1>, <token2>), representing that <token1> was merged with <token2>. The merges should be ordered by order of creation.

    """
    vocab = {i: bytes([i]) for i in range(256)}
    merges = []
    pair_counts = {}  # a tuple(token1, token2)
    pair_position = {}  # key: tuple, value: list of (<token1_id>, <token2_id>) -> the id means the tokens idx in corpus and position in that tokens list.
    # add the special tokens
    for token in special_tokens:
        token_bytes = token.encode("utf-8")
        vocab[len(vocab)] = token_bytes

    # open the file as f, then chunk it. pay attention to the special_tokens
    with open(input_path, "rb") as f:
        split_token = special_tokens[0].encode("utf-8")
        boundaries = find_chunk_boundaries(f, 4, split_token)
        corpus = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            split_pattern = b"|".join(re.escape(t.encode("utf-8")) for t in special_tokens)
            chunk = f.read(end - start)
            parts = re.split(split_pattern, chunk)
            for part in parts:
                if not part:
                    continue
                text = part.decode("utf-8", errors="ignore")
                for m in re.finditer(GPT2_PATTERN, text):
                    piece = m.group(0)
                    piece_bytes = piece.encode("utf-8")
                    if not piece_bytes:
                        continue
                    tokens = [piece_bytes[i : i + 1] for i in range(len(piece_bytes))]
                    corpus.append(tokens)

        # try to merge? yes, and cnt the frequency

    while len(vocab) < vocab_size:
        # update and modify(merge)
        pair_counts = get_pair_counts(corpus)
        most_pair = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]  # max heap? or a for loop
        merges.append(most_pair)
        vocab[len(vocab)] = most_pair[0] + most_pair[1]
        corpus = [apply_merge(tokens, most_pair) for tokens in corpus]

    return (vocab, merges)
