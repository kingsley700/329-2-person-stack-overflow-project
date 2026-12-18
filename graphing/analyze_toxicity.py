# Compare answer toxicity across the Bloom's level of the question being answered
# Run prep_blooms.py and prep_toxic.py first

import pandas as pd
from pathlib import Path
from scipy import stats

GRAPHING_DIR = Path(__file__).resolve().parent
BLOOMS_DIR = GRAPHING_DIR / "data" / "prepped_data_blooms"
TOXIC_DIR = GRAPHING_DIR / "data" / "prepped_data_toxic"
DATA_DIR = GRAPHING_DIR / "data" / "analysis"

TOXIC_THRESHOLD = 0.5


def read_data():
    answers = pd.read_csv(TOXIC_DIR / "answer_toxicity.csv").dropna(subset=["toxicity"])
    blooms = pd.read_csv(BLOOMS_DIR / "questions_blooms.csv")[["question_id", "bloom_level", "bloom_name"]]
    return answers.merge(blooms, on="question_id", how="inner")


def summarize_levels(answers):
    answers = answers.assign(toxic=answers["toxicity"] > TOXIC_THRESHOLD)
    summary = answers.groupby(["bloom_level", "bloom_name"]).agg(
        answers=("toxicity", "size"),
        mean_toxicity=("toxicity", "mean"),
        median_toxicity=("toxicity", "median"),
        max_toxicity=("toxicity", "max"),
        toxic_answers=("toxic", "sum"),
    ).reset_index()
    summary["toxic_share"] = summary["toxic_answers"] / summary["answers"]
    return summary


# Scores are heavily skewed toward 0, so both tests are rank-based.
# Unclassified questions have no cognitive level and are left out.
def test_association(answers):
    classified = answers[answers["bloom_level"] > 0]
    groups = [group["toxicity"] for _, group in classified.groupby("bloom_level")]

    h, h_p = stats.kruskal(*groups)
    rho, rho_p = stats.spearmanr(classified["bloom_level"], classified["toxicity"])

    results = {
        "answers_tested": len(classified),
        "kruskal_h": h,
        "kruskal_p": h_p,
        "kruskal_epsilon_squared": h / (len(classified) - 1),
        "spearman_rho": rho,
        "spearman_p": rho_p,
    }
    return pd.DataFrame(results.items(), columns=["metric", "value"])


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Reading data...")
    answers = read_data()

    print("Comparing levels...")
    summary = summarize_levels(answers)
    tests = test_association(answers)

    summary.to_csv(DATA_DIR / "toxicity_by_bloom_level.csv", index=False)
    tests.to_csv(DATA_DIR / "toxicity_bloom_tests.csv", index=False)

    print("\nToxicity per Bloom's level:")
    print(summary.to_string(index=False))
    print("\nAssociation tests:")
    print(tests.to_string(index=False))
    print("\nSaved toxicity_by_bloom_level.csv, toxicity_bloom_tests.csv")


if __name__ == "__main__":
    main()
