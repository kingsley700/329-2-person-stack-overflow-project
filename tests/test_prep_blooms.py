#test that corretly classify verbs, and the program correctly splits the levels


import pandas as pd

from prep_blooms import classify, prepare_edges

VERB_LEVELS = {"define": 1, "explain": 2, "implement": 3, "debug": 4, "choose": 5, "design": 6}


def test_question_without_mapped_verbs_is_unclassified():
    level, _, matched = classify("be;do", "have", VERB_LEVELS)
    assert level == 0
    assert matched == []


def test_edges_are_split_by_level_and_skip_self_answers():
    questions = pd.DataFrame({"question_id": [1, 2, 3], "asker_id": [10, 10, 20], "bloom_level": [3, 5, 3]})
    answers = pd.DataFrame({"question_id": [1, 1, 2, 3], "answerer_id": [20, 20, 20, 20]})

    edges = prepare_edges(questions, answers)

    assert edges.values.tolist() == [[20, 10, 3, "Apply", 2], [20, 10, 5, "Evaluate", 1]]
