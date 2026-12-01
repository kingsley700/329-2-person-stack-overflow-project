
# Prepare the data for the user interaction graph

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SOURCE_DIR = BASE_DIR / "setup" / "data files"
DATA_DIR = Path(__file__).resolve().parent / "data" / "prepped_data_basic"

MAX_QUESTIONS = 0
MAX_ANSWERS = 0
MAX_USERS = 0
MIN_ANSWERS = 0
MIN_QUESTIONS = 0
MIN_INTERACTIONS = 1


# Read the original data
def read_data():
    questions = pd.read_csv(SOURCE_DIR / "questions.csv")
    answers = pd.read_csv(SOURCE_DIR / "answers.csv")
    users = pd.read_csv(SOURCE_DIR / "users.csv")

    if MAX_QUESTIONS > 0:
        questions = questions.head(MAX_QUESTIONS)

    if MAX_ANSWERS > 0:
        answers = answers.head(MAX_ANSWERS)

    if MAX_USERS > 0:
        users = users.head(MAX_USERS)

    answers = answers[
        answers["question_id"].isin(questions["question_id"])
    ]

    return questions, answers, users


# Calculate each user's activity
def prepare_users(questions, answers, users):
    question_counts = questions.groupby("asker_id").size()
    answer_counts = answers.groupby("answerer_id").size()

    users["question_count"] = (
        users["user_id"].map(question_counts).fillna(0)
    )

    users["answer_count"] = (
        users["user_id"].map(answer_counts).fillna(0)
    )

    users = users[
        (users["question_count"] >= MIN_QUESTIONS)
        & (users["answer_count"] >= MIN_ANSWERS)
    ]

    return users


# Create directed interactions between users
def prepare_edges(questions, answers, users):
    interactions = answers.merge(
        questions[["question_id", "asker_id"]],
        on="question_id",
        how="inner"
    )

    interactions = interactions.dropna(
        subset=["answerer_id", "asker_id"]
    )

    interactions = interactions[
        interactions["answerer_id"] != interactions["asker_id"]
    ]

    edges = interactions.groupby(
        ["answerer_id", "asker_id"]
    ).size().reset_index(name="weight")

    edges = edges.rename(columns={
        "answerer_id": "source",
        "asker_id": "target"
    })

    valid_users = set(users["user_id"])

    edges = edges[
        edges["source"].isin(valid_users)
        & edges["target"].isin(valid_users)
    ]

    edges = edges[edges["weight"] >= MIN_INTERACTIONS]

    return edges


# Save the prepared data
def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Reading data...")
    questions, answers, users = read_data()

    print("Preparing users...")
    users = prepare_users(questions, answers, users)

    print("Preparing interactions...")
    edges = prepare_edges(questions, answers, users)

    users.to_csv(DATA_DIR / "users.csv", index=False)
    edges.to_csv(DATA_DIR / "edges.csv", index=False)

    print("\nPreparation complete.")
    print("Users:", len(users))
    print("Interactions:", len(edges))


if __name__ == "__main__":
    main()
