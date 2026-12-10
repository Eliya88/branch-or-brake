from bob.grading.extract import answer_char_span, last_boxed, rewrap_probe_answer


def test_last_boxed_takes_last_box():
    assert last_boxed(r"\boxed{1} then \boxed{2}") == "2"


def test_last_boxed_nested_braces():
    assert last_boxed(r"so \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"


def test_last_boxed_escaped_braces():
    assert last_boxed(r"\boxed{\{1,2\}}") == r"\{1,2\}"


def test_last_boxed_fbox_and_spaced_form():
    assert last_boxed(r"\fbox{7}") == "7"
    assert last_boxed(r"$\boxed 5$") == "5"


def test_last_boxed_missing_or_unclosed():
    assert last_boxed("no box here") is None
    assert last_boxed(r"\boxed{12") is None


def test_rewrap_probe_answer():
    assert rewrap_probe_answer("{42}\n</think>") == r"\boxed{42}"
    assert rewrap_probe_answer(r"{\frac{1}{2}} and more") == r"\boxed{\frac{1}{2}}"
    assert rewrap_probe_answer("42}") is None
    assert rewrap_probe_answer("{42") is None


def test_answer_char_span():
    text = "{x}\n"
    start, end = answer_char_span(text)
    assert text[start:end] == "x"
    text = r" {\frac{1}{2}}."
    start, end = answer_char_span(text)
    assert text[start:end] == r"\frac{1}{2}"
    assert answer_char_span("x}") is None
