#!/usr/bin/env python3
"""Cumulative n-gram BLEU score."""
import numpy as np


def cumulative_bleu(references, sentence, n):
    """
    Calculates the cumulative n-gram BLEU score for a sentence.

    Args:
        references: list of reference translations, each a list of
            the words in the translation.
        sentence: list containing the model proposed sentence.
        n: size of the largest n-gram to use for evaluation. All
            n-gram scores are weighted evenly.

    Returns:
        The cumulative n-gram BLEU score.
    """
    precisions = []
    for size in range(1, n + 1):
        # n-gram counts of the candidate sentence
        cand = {}
        for i in range(len(sentence) - size + 1):
            gram = tuple(sentence[i:i + size])
            cand[gram] = cand.get(gram, 0) + 1

        # clip each candidate count to the best count in any reference
        matches = 0
        for gram, count in cand.items():
            best = 0
            for ref in references:
                ref_count = 0
                for i in range(len(ref) - size + 1):
                    if tuple(ref[i:i + size]) == gram:
                        ref_count += 1
                best = max(best, ref_count)
            matches += min(count, best)

        # modified n-gram precision
        total = sum(cand.values())
        if total == 0:
            return 0.0
        precisions.append(matches / total)

    # geometric mean of the precisions (even weights)
    if min(precisions) == 0.0:
        return 0.0
    geo_mean = float(np.exp(np.mean(np.log(precisions))))

    # brevity penalty against the closest reference length
    ref_lens = [len(ref) for ref in references]
    closest = min(ref_lens, key=lambda ln: (abs(ln - len(sentence)), ln))
    if not sentence or closest == 0:
        return 0.0
    if len(sentence) < closest:
        bp = np.exp(1 - closest / len(sentence))
    else:
        bp = 1.0

    return float(geo_mean * bp)
