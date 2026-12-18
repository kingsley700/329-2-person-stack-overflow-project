# Classify each question at a Bloom's taxonomy level and prepare per-level edges
# Run setup/preproc.py first

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SOURCE_DIR = BASE_DIR / "setup" / "data files"
DATA_DIR = Path(__file__).resolve().parent / "data" / "prepped_data_blooms"

LEVEL_NAMES = {0: "Unclassified", 1: "Remember", 2: "Understand", 3: "Apply", 4: "Analyze", 5: "Evaluate", 6: "Create"}

TITLE_WEIGHT = 2  # title is the actual question, body is mostly context


def read_data():
    questions = pd.read_csv(SOURCE_DIR / "questions.csv")
    answers = pd.read_csv(SOURCE_DIR / "answers.csv")
    question_verbs = pd.read_csv(SOURCE_DIR / "question_verbs.csv").fillna("")
    verb_map = pd.read_csv(SOURCE_DIR / "verb_map.csv")

    verb_levels = dict(zip(verb_map["verb"], verb_map["level"]))
    return questions, answers, question_verbs, verb_levels


def classify(title_verbs, body_verbs, verb_levels):
    scores = {level: 0 for level in range(1, 7)}
    matched = []

    for verbs, weight in [(title_verbs, TITLE_WEIGHT), (body_verbs, 1)]:
        for verb in verbs.split(";"):
            if verb in verb_levels:
                scores[verb_levels[verb]] += weight
                matched.append(verb)

    if not matched:
        return 0, scores, matched

    # most weighted hits, ties go to the higher level
    best = max(scores, key=lambda level: (scores[level], level))
    return best, scores, matched


def prepare_questions(questions, question_verbs, verb_levels):
    rows = []
    for _, q in question_verbs.iterrows():
        level, scores, matched = classify(q["title_verbs"], q["body_verbs"], verb_levels)
        row = {"question_id": q["question_id"], "bloom_level": level, "bloom_name": LEVEL_NAMES[level]}
        row.update({LEVEL_NAMES[lvl].lower(): score for lvl, score in scores.items()})
        row["matched_verbs"] = ";".join(sorted(set(matched)))
        rows.append(row)

    blooms = pd.DataFrame(rows)
    return questions[["question_id", "asker_id", "title"]].merge(blooms, on="question_id", how="left")


# Same as prep_data edges, split by the question's Bloom's level
def prepare_edges(questions, answers):
    interactions = answers.merge(questions[["question_id", "asker_id", "bloom_level"]], on="question_id", how="inner")
    interactions = interactions.dropna(subset=["answerer_id", "asker_id"])
    interactions = interactions[interactions["answerer_id"] != interactions["asker_id"]]

    edges = interactions.groupby(["answerer_id", "asker_id", "bloom_level"]).size().reset_index(name="weight")
    edges = edges.rename(columns={"answerer_id": "source", "asker_id": "target"})
    edges["bloom_name"] = edges["bloom_level"].map(LEVEL_NAMES)

    return edges[["source", "target", "bloom_level", "bloom_name", "weight"]]


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Reading data...")
    questions, answers, question_verbs, verb_levels = read_data()

    print("Classifying questions...")
    questions = prepare_questions(questions, question_verbs, verb_levels)

    print("Preparing edges...")
    edges = prepare_edges(questions, answers)

    questions.to_csv(DATA_DIR / "questions_blooms.csv", index=False)
    edges.to_csv(DATA_DIR / "bloom_edges.csv", index=False)

    print("\nQuestions per level:")
    print(questions["bloom_name"].value_counts().to_string())
    print("\nAnswers per level:")
    print(edges.groupby("bloom_name")["weight"].sum().sort_values(ascending=False).to_string())
    print("\nBloom edges:", len(edges))
    print("Saved questions_blooms.csv, bloom_edges.csv")


if __name__ == "__main__":
    main()
