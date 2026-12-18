# Score each answer's toxicity with Detoxify from 0 (neutral) to 1 (toxic), then average per user and per edge
# Run prep_blooms.py first to also get per-level edge toxicity

import pandas as pd
import torch
from detoxify import Detoxify
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SOURCE_DIR = BASE_DIR / "setup" / "data files"
BLOOMS_DIR = Path(__file__).resolve().parent / "data" / "prepped_data_blooms"
DATA_DIR = Path(__file__).resolve().parent / "data" / "prepped_data_toxic"
CACHE_FILE = DATA_DIR / "toxicity_cache.csv"

MODEL_TYPE = "original"
BATCH_SIZE = 32
SAVE_EVERY = 20  # batches between cache saves, so an interrupted run resumes where it stopped

MAX_ANSWERS = 0  # >0 to test on a sample

ANSWER_COLUMNS = ["answer_id", "question_id", "answerer_id", "asker_id", "score", "is_accepted"]


def read_data():
    questions = pd.read_csv(SOURCE_DIR / "questions.csv")
    answers = pd.read_csv(SOURCE_DIR / "answers.csv")
    users = pd.read_csv(SOURCE_DIR / "users.csv")

    if MAX_ANSWERS > 0:
        answers = answers.head(MAX_ANSWERS)
    answers["body"] = answers["body"].fillna("")

    return questions, answers, users


def score_answers(answers):
    done = pd.read_csv(CACHE_FILE) if CACHE_FILE.exists() else pd.DataFrame(columns=["answer_id"])
    todo = answers[~answers["answer_id"].isin(done["answer_id"])]
    # code-only answers have no text left, they stay unscored (NaN) so they don't pull averages down
    todo = todo[todo["body"].str.strip() != ""]
    # similar lengths per batch = less padding
    todo = todo.iloc[todo["body"].str.len().argsort()]
    print(f"Already scored: {len(done)}, to score: {len(todo)}")

    if len(todo) > 0:
        model = Detoxify(MODEL_TYPE)
        batches = [todo.iloc[start:start + BATCH_SIZE] for start in range(0, len(todo), BATCH_SIZE)]

        results = []
        for batch_num, batch in enumerate(batches, start=1):
            with torch.no_grad():
                scores = model.predict(list(batch["body"]))
            results.append(pd.DataFrame(scores, index=batch["answer_id"]))

            if batch_num % SAVE_EVERY == 0 or batch_num == len(batches):
                pd.concat(results).rename_axis("answer_id").reset_index().to_csv(
                    CACHE_FILE, mode="a", header=not CACHE_FILE.exists(), index=False
                )
                results = []
                print(f"  batch {batch_num}/{len(batches)}")

    return pd.read_csv(CACHE_FILE).drop_duplicates("answer_id")


def prepare_answers(questions, answers, scores):
    answers = answers.merge(questions[["question_id", "asker_id"]], on="question_id", how="inner")
    return answers[ANSWER_COLUMNS].merge(scores, on="answer_id", how="left")


def prepare_users(scored, users):
    user_toxicity = scored.groupby("answerer_id")["toxicity"].agg(
        answers="size", scored_answers="count", avg_toxicity="mean", max_toxicity="max"
    ).reset_index().rename(columns={"answerer_id": "user_id"})

    names = users[["user_id", "display_name"]].drop_duplicates("user_id")
    return names.merge(user_toxicity, on="user_id", how="inner")


# Same edges as prep_data, with average toxicity
def prepare_edges(scored, group_cols):
    interactions = scored[scored["answerer_id"] != scored["asker_id"]]

    edges = interactions.groupby(["answerer_id", "asker_id"] + group_cols)["toxicity"].agg(
        weight="size", avg_toxicity="mean"
    ).reset_index()

    return edges.rename(columns={"answerer_id": "source", "asker_id": "target"})


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Reading data...")
    questions, answers, users = read_data()

    print("Scoring answers...")
    scores = score_answers(answers)
    scored = prepare_answers(questions, answers, scores)

    print("Averaging per user and edge...")
    user_toxicity = prepare_users(scored, users)
    edges = prepare_edges(scored, [])

    scored.to_csv(DATA_DIR / "answer_toxicity.csv", index=False)
    user_toxicity.to_csv(DATA_DIR / "user_toxicity.csv", index=False)
    edges.to_csv(DATA_DIR / "edge_toxicity.csv", index=False)
    saved = ["answer_toxicity.csv", "user_toxicity.csv", "edge_toxicity.csv"]

    blooms_file = BLOOMS_DIR / "questions_blooms.csv"
    if blooms_file.exists():
        blooms = pd.read_csv(blooms_file)[["question_id", "bloom_level", "bloom_name"]]
        bloom_edges = prepare_edges(scored.merge(blooms, on="question_id", how="left"), ["bloom_level", "bloom_name"])
        bloom_edges.to_csv(DATA_DIR / "bloom_edge_toxicity.csv", index=False)
        saved.append("bloom_edge_toxicity.csv")
    else:
        print("No Bloom's data found, skipping per-level edges")

    print("\nAnswer toxicity:")
    print(scored["toxicity"].describe().to_string())
    print("Answers over 0.5:", int((scored["toxicity"] > 0.5).sum()))
    print("Unscored (code only):", int(scored["toxicity"].isna().sum()))
    print("\nSaved", ", ".join(saved))


if __name__ == "__main__":
    main()
