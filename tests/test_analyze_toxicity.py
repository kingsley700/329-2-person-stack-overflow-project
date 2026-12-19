#this file tests that this correctley classifies data. 


import pandas as pd

from analyze_toxicity import association_tests, summarize_levels


def answers_by_level():
    rows = []
    for level in range(0, 7):
        for i in range(20):
            rows.append({"bloom_level": level, "bloom_name": f"level {level}", "toxicity": level * 0.01 + i * 0.0001})
    return pd.DataFrame(rows)


def test_summary_counts_toxic_answers_per_level():
    answers = pd.DataFrame({
        "bloom_level": [1, 1, 1, 2],
        "bloom_name": ["Remember", "Remember", "Remember", "Understand"],
        "toxicity": [0.1, 0.6, 0.9, 0.2],
    })

    summary = summarize_levels(answers).set_index("bloom_level")

    assert summary.loc[1, "answers"] == 3
    assert summary.loc[1, "toxic_answers"] == 2
    assert summary.loc[2, "toxic_share"] == 0


def test_tests_leave_out_unclassified_and_detect_a_trend():
    tests = association_tests(answers_by_level()).set_index("metric")["value"]

    assert tests["answers_tested"] == 120
    assert tests["spearman_rho"] > 0.9
    assert tests["kruskal_p"] < 0.001
