import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import answer_hit_rate, clean_prediction, fixed_entity_recall, token_f1_score


def test_token_f1_normalizes_articles_and_punctuation():
    assert token_f1_score("The Gates v. Collier.", ["Gates v Collier"]) == 1.0


def test_answer_hit_rate_uses_normalized_substring():
    assert answer_hit_rate("Answer: the Mississippi State Penitentiary.", ["Mississippi State Penitentiary"]) == 1.0


def test_fixed_entity_recall_uses_normalized_substring():
    assert fixed_entity_recall("Gates v. Collier ended the case.", ["Gates v Collier", "Miller v California"]) == 0.5


def test_clean_prediction_keeps_non_repeated_segments():
    assert clean_prediction("Gates v. Collier. The case was brought in 1970.") == "Gates v. Collier. The case was brought in 1970."


def test_clean_prediction_stops_repeated_segments():
    assert clean_prediction("Charles L. Clifford. David Niven. Charles L. Clifford. David Niven.") == "Charles L. Clifford. David Niven."
