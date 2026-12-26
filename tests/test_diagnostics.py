from speech_eval.diagnostics import detect_repetition_loop, trim_repetition_loops


def test_detect_repetition_loop():
    assert detect_repetition_loop("thank you thank you thank you thank you") is True
    assert detect_repetition_loop("we are going to we are going to we are going to we are going to") is True
    assert detect_repetition_loop("revenue grew 12 percent in the fourth quarter") is False
    assert detect_repetition_loop("yes yes") is False


def test_trim_repetition_loops_collapses_hallucinations():
    assert trim_repetition_loops("Thank you. Thank you. Thank you. Thank you. Thank you.") == "Thank you."
    assert (
        trim_repetition_loops(
            "Revenue grew and we expect and we expect and we expect and we expect growth."
        )
        == "Revenue grew and we expect growth."
    )


def test_trim_repetition_loops_preserves_normal_speech_and_empty():
    assert trim_repetition_loops("I think that that is right.") == "I think that that is right."
    assert trim_repetition_loops("   ") == ""
