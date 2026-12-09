#!/usr/bin/env python3
"""N-gram BLEU score."""
import numpy as np


def ngram_bleu(references, sentence, n):
    """
    Calculates the n-gram BLEU score for a sentence.

    Args:
        references: list of reference translations, each a list of
            the words in the translation.
        sentence: list containing the model proposed sentence.
        n: size of the n-gram to use for evaluation.

    Returns:
        The n-gram BLEU score.
    """
    # n-gram counts of the candidate sentence
    cand = {}
    for i in range(len(sentence) - n + 1):
        gram = tuple(sentence[i:i + n])
        cand[gram] = cand.get(gram, 0) + 1

    # clip each candidate count to the best count in any reference
    matches = 0
    for gram, count in cand.items():
        best = 0
        for ref in references:
            ref_count = 0
            for i in range(len(ref) - n + 1):
                if tuple(ref[i:i + n]) == gram:
                    ref_count += 1
            best = max(best, ref_count)
        matches += min(count, best)

    # modified n-gram precision
    total = sum(cand.values())
    if total == 0:
        return 0.0
    precision = matches / total

    # brevity penalty against the closest reference length
    ref_lens = [len(ref) for ref in references]
    closest = min(ref_lens, key=lambda ln: (abs(ln - len(sentence)), ln))
    if not sentence or closest == 0:
        return 0.0
    if len(sentence) < closest:
        bp = np.exp(1 - closest / len(sentence))
    else:
        bp = 1.0

    return float(precision * bp)
