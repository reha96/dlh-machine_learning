#!/usr/bin/env python3
"""Question and answer input loop."""
if __name__ == '__main__':
    while True:
        # read one question from the user
        user_input = input('Q: ')

        # exit words are case insensitive
        if user_input.lower() in ['exit', 'quit', 'goodbye', 'bye']:
            print('A: Goodbye')
            break

        # no answer is produced in this bare loop
        print('A:')
