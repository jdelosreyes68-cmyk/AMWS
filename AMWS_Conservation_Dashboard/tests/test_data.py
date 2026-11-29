def test_scoring_import():
    from utils.scoring import LIKERT
    assert LIKERT["Agree"] == 4
    assert LIKERT["Strongly Agree"] == 5
