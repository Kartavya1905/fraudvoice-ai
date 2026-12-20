from src.text_metrics import normalize_words, word_error_rate


def test_wer_basics():
    assert word_error_rate("Hang up, and call back.", "hang up and call back") == 0.0
    assert word_error_rate("call back now", "call now") == 1 / 3
    assert word_error_rate("", "") == 0.0 and word_error_rate("", "x") == 1.0
    assert normalize_words("It’s FINE!") == ["it's", "fine"]
