#!/usr/bin/env python3
"""Unigram BLEU score."""
import numpy as np


def uni_bleu(references, sentence):
    """
    Calculates the unigram BLEU score for a sentence.

    Args:
        references: list of reference translations, each a list of
            the words in the translation.
        sentence: list containing the model proposed sentence.

    Returns:
        The unigram BLEU score.
    """
    # word counts of the candidate sentence
    cand = {}
    for word in sentence:
        cand[word] = cand.get(word, 0) + 1

    # clip each candidate count to the best count in any reference
    matches = 0
    for word, count in cand.items():
        best = 0
        for ref in references:
            best = max(best, ref.count(word))
        matches += min(count, best)

    # modified unigram precision
    precision = matches / len(sentence) if sentence else 0.0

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
