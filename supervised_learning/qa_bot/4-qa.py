#!/usr/bin/env python3
"""Multi-reference question answering over a corpus with BERT."""
import os
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from transformers import BertTokenizer


def semantic_search(corpus_path, sentence):
    """
    Performs semantic search on a corpus of documents.

    Args:
        corpus_path: path to the corpus of reference documents on
            which to perform semantic search.
        sentence: the sentence from which to perform semantic search.

    Returns:
        The reference text of the document most similar to sentence.
    """
    # collect the sentence and every corpus document
    documents = [sentence]
    for filename in sorted(os.listdir(corpus_path)):
        if not filename.endswith('.md'):
            continue
        with open(os.path.join(corpus_path, filename),
                  encoding='utf-8') as f:
            documents.append(f.read())

    # embed all texts with the Universal Sentence Encoder
    model = hub.load(
        'https://tfhub.dev/google/universal-sentence-encoder-large/5')
    embeddings = model(documents)

    # pick the document with the highest cosine similarity
    correlation = np.inner(embeddings, embeddings)
    closest = np.argmax(correlation[0, 1:])
    return documents[closest + 1]


def specific_question_answer(question, reference, tokenizer, model):
    """
    Finds a snippet of text within a reference document to answer
    a question.

    Args:
        question: string containing the question to answer.
        reference: string containing the reference document from
            which to find the answer.
        tokenizer: the loaded BertTokenizer.
        model: the loaded bert-uncased-tf2-qa model.

    Returns:
        A string containing the answer, or None if no answer is found.
    """
    # tokenize question and reference into one input sequence
    question_tokens = tokenizer.tokenize(question)
    reference_tokens = tokenizer.tokenize(reference)
    tokens = ['[CLS]'] + question_tokens + ['[SEP]'] + \
        reference_tokens + ['[SEP]']
    input_word_ids = tokenizer.convert_tokens_to_ids(tokens)
    input_mask = [1] * len(input_word_ids)
    input_type_ids = [0] * (1 + len(question_tokens) + 1) + \
        [1] * (len(reference_tokens) + 1)
    input_word_ids, input_mask, input_type_ids = map(
        lambda t: tf.expand_dims(
            tf.convert_to_tensor(t, dtype=tf.int32), 0),
        (input_word_ids, input_mask, input_type_ids))

    # predict the start and end of the answer span
    outputs = model([input_word_ids, input_mask, input_type_ids])
    short_start = int(tf.argmax(outputs[0][0][1:])) + 1
    short_end = int(tf.argmax(outputs[1][0][1:])) + 1

    # convert the answer span back to text
    answer_tokens = tokens[short_start:short_end + 1]
    answer = tokenizer.convert_tokens_to_string(answer_tokens)

    # an empty span means the reference holds no answer
    if answer is None or answer == "":
        return None
    return answer


def question_answer(corpus_path):
    """
    Answers questions from multiple reference texts.

    Args:
        corpus_path: the path to the corpus of reference documents.

    Returns:
        None. Prints A: <answer> per question until an exit word
        is entered.
    """
    # load the tokenizer and the BERT question-answering model once
    tokenizer = BertTokenizer.from_pretrained(
        'bert-large-uncased-whole-word-masking-finetuned-squad')
    model = hub.load('https://tfhub.dev/see--/bert-uncased-tf2-qa/1')

    while True:
        # read one question from the user
        user_input = input('Q: ')

        # exit words are case insensitive
        if user_input.lower() in ['exit', 'quit', 'goodbye', 'bye']:
            print('A: Goodbye')
            break

        # find the closest document, then answer from it
        reference = semantic_search(corpus_path, user_input)
        answer = specific_question_answer(
            user_input, reference, tokenizer, model)
        if answer is None:
            print('A: Sorry, I do not understand your question.')
        else:
            print('A:', answer)
