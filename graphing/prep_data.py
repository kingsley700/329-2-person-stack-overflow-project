# Prepare the data for the user interaction graph



import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SOURCE_DIR = BASE_DIR / "setup" / "data files"
DATA_DIR = Path(__file__).resolve().parent / "data" / "prepped_data_basic"

#keep to zero, unless you want a limiter on what the graph inputs or are struggling with memory issues
#mainly for debugging, not results. 
MAX_QUESTIONS = 0
MAX_ANSWERS = 0
MAX_USERS = 0

#leave at zero most of the time. this is for making different versions with differnt activity 
#mostly a for fun feature
MIN_ANSWERS = 0 
MIN_QUESTIONS = 0

#depending on the data, we may want to filter the data to gaurentee more than one interation. 
MIN_INTERACTIONS = 1



def read_data():
    questions = pd.read_csv(SOURCE_DIR / "questions.csv")
    answers = pd.read_csv(SOURCE_DIR / "answers.csv")
    users = pd.read_csv(SOURCE_DIR / "users.csv")

    #limit data if limit is set.
    if MAX_QUESTIONS > 0:
        questions = questions.head(MAX_QUESTIONS)
    if MAX_ANSWERS > 0:
        answers = answers.head(MAX_ANSWERS)
    if MAX_USERS > 0:
        users = users.head(MAX_USERS)

    #remove answers that don't have a question, only needed if limiters are used.
    total_answers = len(answers)
    answers = answers[answers["question_id"].isin(questions["question_id"])]
    print("Total answers removed:", total_answers - len(answers))

    return questions, answers, users


# Calculate each user's activity
def prepare_users(questions, answers, users):
    question_counts = questions.groupby("asker_id").size()
    answer_counts = answers.groupby("answerer_id").size()

    # gets each users question and answer counts total
    users["question_count"] = (users["user_id"].map(question_counts).fillna(0))
    users["answer_count"] = (users["user_id"].map(answer_counts).fillna(0))

    #remove users that don't meet the activity threshold. 
    total_users = len(users)
    users = users[(users["question_count"] >= MIN_QUESTIONS) & (users["answer_count"] >= MIN_ANSWERS)]
    print("Total users removed:", total_users - len(users))

    return users


# Create directed interactions between users
def prepare_edges(questions, answers):
      

    #get interations within the threshold set
    interactions = answers.merge(questions[["question_id", "asker_id"]], on="question_id", how="inner")
    interactions = interactions.dropna(subset=["answerer_id", "asker_id"])
    interactions = interactions[interactions["answerer_id"] != interactions["asker_id"]]

    #pair users together. and rename cols. add a weight as well.
    edges = interactions.groupby(["answerer_id", "asker_id"]).size().reset_index(name="weight")
    edges = edges.rename(columns={"answerer_id": "source", "asker_id": "target"})

    #remove edges with weight below threshold
    total_edges = len(edges)
    edges = edges[edges["weight"] >= MIN_INTERACTIONS]
    print("Total edges removed:", total_edges - len(edges))

    return edges


# run
def main():
    #debug note, check back here if to better see issues with long runtimes
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Reading data...")
    questions, answers, users = read_data()

    print("Trimming users...")
    users = prepare_users(questions, answers, users)

    print("Preparing edges...")
    edges = prepare_edges(questions, answers)

    users.to_csv(DATA_DIR / "users.csv", index=False)
    edges.to_csv(DATA_DIR / "edges.csv", index=False)

    print("\nData successfully prepared")
    print("Users:", len(users))
    print("Interactions:", len(edges))


#make sure runs only when called directly
if __name__ == "__main__":
    main()
