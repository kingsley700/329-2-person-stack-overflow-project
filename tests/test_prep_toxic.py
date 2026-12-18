import math

import pandas as pd

from prep_toxic import prepare_answers, prepare_edges, prepare_users


def scored_answers():
    return pd.DataFrame({
        "answer_id": [1, 2, 3, 4],
        "question_id": [100, 100, 101, 102],
        "answerer_id": [20, 20, 20, 30],
        "asker_id": [10, 10, 10, 30],
        "toxicity": [0.2, 0.4, math.nan, 0.9],
    })


def test_unscored_answers_count_but_do_not_lower_user_average():
    users = pd.DataFrame({"user_id": [20, 30], "display_name": ["a", "b"]})

    result = prepare_users(scored_answers(), users).set_index("user_id")

    assert result.loc[20, "answers"] == 3
    assert result.loc[20, "scored_answers"] == 2
    assert math.isclose(result.loc[20, "avg_toxicity"], 0.3)
    assert result.loc[20, "max_toxicity"] == 0.4


def test_edges_average_toxicity_and_skip_self_answers():
    edges = prepare_edges(scored_answers(), [])

    assert edges[["source", "target", "weight"]].values.tolist() == [[20, 10, 3]]
    assert math.isclose(edges["avg_toxicity"].iloc[0], 0.3)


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
