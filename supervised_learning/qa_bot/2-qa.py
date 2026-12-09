#!/usr/bin/env python3
"""Answer questions from a reference text in a loop with BERT."""
import tensorflow as tf
import tensorflow_hub as hub
from transformers import BertTokenizer


def question_answer(question, reference):
    """
    Finds a snippet of text within a reference document to answer
    a question.

    Args:
        question: string containing the question to answer.
        reference: string containing the reference document from
            which to find the answer.

    Returns:
        A string containing the answer, or None if no answer is found.
    """
    # load the tokenizer and the BERT question-answering model
    tokenizer = BertTokenizer.from_pretrained(
        'bert-large-uncased-whole-word-masking-finetuned-squad')
    model = hub.load('https://tfhub.dev/see--/bert-uncased-tf2-qa/1')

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


def answer_loop(reference):
    """
    Answers questions from a reference text.

    Args:
        reference: the reference text.

    Returns:
        None. Prints A: <answer> per question until an exit word
        is entered.
    """
    while True:
        # read one question from the user
        user_input = input('Q: ')

        # exit words are case insensitive
        if user_input.lower() in ['exit', 'quit', 'goodbye', 'bye']:
            print('A: Goodbye')
            break

        # answer from the reference text when possible
        answer = question_answer(user_input, reference)
        if answer is None:
            print('A: Sorry, I do not understand your question.')
        else:
            print('A:', answer)
