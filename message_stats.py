"""Word counts and estimated reading time for chat messages."""

import math


def get_message_counts(text: str) -> tuple:
    """Return whitespace-delimited word count and estimated minutes at 200 wpm."""
    words = len(text.split())
    return words, math.ceil(words / 200)


def get_message_stats(text: str) -> str:
    words, minutes = get_message_counts(text)
    if not words:
        return "0 words"
    word_label = "word" if words == 1 else "words"
    return f"{words} {word_label} · {minutes} min read"
