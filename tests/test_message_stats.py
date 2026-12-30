from message_stats import get_message_counts, get_message_stats


def test_empty_and_whitespace():
    assert get_message_counts("  \n ") == (0, 0)
    assert get_message_stats("") == "0 words"


def test_single_word():
    assert get_message_stats("Hello") == "1 word · 1 min read"


def test_multiple_words():
    assert get_message_stats("Hello world") == "2 words · 1 min read"


def test_reading_time_boundary():
    assert get_message_counts("word " * 200) == (200, 1)
    assert get_message_counts("word " * 201) == (201, 2)
