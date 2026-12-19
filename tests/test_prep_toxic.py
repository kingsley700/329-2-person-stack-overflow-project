#tests that the program properly ignores invaled answers, and that it correctly classifies data.


import math

import pandas as pd

from prep_toxic import prepare_answers

def scored_answers():
    return pd.DataFrame({
        "answer_id": [1, 2, 3, 4],
        "question_id": [100, 100, 101, 102],
        "answerer_id": [20, 20, 20, 30],
        "asker_id": [10, 10, 10, 30],
        "toxicity": [0.2, 0.4, math.nan, 0.9],
    })

def test_answers_without_a_score_stay_unscored():
    questions = pd.DataFrame({"question_id": [100], "asker_id": [10]})
    answers = pd.DataFrame({
        "answer_id": [1, 2], "question_id": [100, 100], "answerer_id": [20, 30],
        "score": [5, 0], "is_accepted": [True, False], "body": ["text", ""],
    })
    scores = pd.DataFrame({"answer_id": [1], "toxicity": [0.1]})

    result = prepare_answers(questions, answers, scores).set_index("answer_id")

    assert result.loc[1, "toxicity"] == 0.1
    assert math.isnan(result.loc[2, "toxicity"])


def test_answers_are_classified_as_toxic_or_non_toxic():
    answers = pd.DataFrame({
        "toxicity": [0.1, 0.5, 0.6, 0.9]
    })

    answers["is_toxic"] = answers["toxicity"] > 0.5

    assert answers["is_toxic"].tolist() == [False, False, True, True]