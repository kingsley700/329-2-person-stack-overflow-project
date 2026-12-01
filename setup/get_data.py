# import and use stack exchange api
# import the '#java' tag data into a csv
# store all data in data files folder

import argparse
import html
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()  # Loads SE_API_KEY from the .env file in the repo root

# Settings
TAG = "java"
SORT = "votes"  # Claude overview recommended over activity due to denser network?
MAX_QUESTION_PAGES = 10  # 100 questions per page = 1,000 questions
FETCH_USER_DETAILS = True  # For /users call for location, badges whatever

API = "https://api.stackexchange.com/2.3"
KEY = os.environ.get(
    "SE_API_KEY"
)  #None if missing, works without key at 300 requests a day

DATA_DIR = Path(__file__).resolve().parent / "data files"
RAW_DIR = DATA_DIR / "raw"


#API helpers
def fetch_all(path, max_pages=None, **params):
    """GET every page of an endpoint."""
    params.update(site="stackoverflow", pagesize=100)
    if KEY:
        params["key"] = KEY

    items, page = [], 1
    while True:
        r = requests.get(f"{API}{path}", params={**params, "page": page}, timeout=30)
        data = r.json()
        if "error_id" in data:
            raise RuntimeError(
                f"API error {data['error_id']} ({data.get('error_name')}): "
                f"{data.get('error_message')}"
            )

        batch = data.get("items", [])
        items.extend(batch)
        print(
            f"  {path[:45]:45} page {page:>3}: {len(batch):>3} items "
            f"| quota left {data.get('quota_remaining')}"
        )

        if data.get("backoff"):  #API asks to wait
            print(f"  backing off {data['backoff']}s")
            time.sleep(data["backoff"])
        if not data.get("has_more") or (max_pages and page >= max_pages):
            break
        page += 1
        time.sleep(0.25)  #Makes sure to stay under 30 requests a second
    return items


def chunks(seq, n=100):
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def load_or_fetch(name, fetch_fn, refresh):
    """Cache raw API results so we don't burn quota re-running the cleaner."""
    path = RAW_DIR / f"{name}.json"
    if path.exists() and not refresh:
        print(f"Using cached {path.name}")
        return json.loads(path.read_text(encoding="utf-8"))
    print(f"Fetching {name}...")
    items = fetch_fn()
    path.write_text(json.dumps(items), encoding="utf-8")
    return items


def get_questions():
    return fetch_all(
        "/questions",
        max_pages=MAX_QUESTION_PAGES,
        tagged=TAG,
        sort=SORT,
        order="desc",
        filter="withbody",
    )


def get_answers(question_ids):
    out = []
    for c in chunks(question_ids):
        ids = ";".join(map(str, c))
        out += fetch_all(
            f"/questions/{ids}/answers", sort="votes", order="desc", filter="withbody"
        )
    return out


def get_users(user_ids):
    out = []
    for c in chunks(user_ids):
        out += fetch_all(f"/users/{';'.join(map(str, c))}")
    return out


#Cleaning helpers
def html_to_text(body):
    """Strip HTML; drop <pre> code blocks (noise for Bloom's/toxicity),
    keep inline <code> words since they're often part of the sentence."""
    if not body: #turns HTML body of question or answer into normal text
        return ""
    soup = BeautifulSoup(body, "html.parser")
    for block in soup.find_all("pre"):
        block.decompose()
    return " ".join(soup.get_text(" ").split()) #get_text also unescapes &amp; etc.


def owner_fields(owner):
    owner = owner or {}
    return (
        owner.get("user_id"),  #Missing for deleted users
        html.unescape(owner.get("display_name", "")),
        owner.get("reputation"),
    )


def finalize(df, id_col, user_col):
    before = len(df)
    df = df.drop_duplicates(id_col).dropna(subset=[user_col]).copy()
    df[user_col] = df[user_col].astype("int64")
    print(
        f"  {id_col}: kept {len(df)} of {before} "
        f"(removed duplicates / deleted or anonymous users)"
    )
    return df.reset_index(drop=True)


def clean_questions(raw):
    rows = []
    for q in raw:
        uid, name, rep = owner_fields(q.get("owner"))
        rows.append(
            {
                "question_id": q["question_id"],
                "asker_id": uid,
                "asker_name": name,
                "asker_reputation": rep,
                "title": html.unescape(q.get("title", "")),
                "body": html_to_text(q.get("body")),
                "tags": ";".join(q.get("tags", [])),
                "score": q.get("score"),
                "view_count": q.get("view_count"),
                "answer_count": q.get("answer_count"),
                "accepted_answer_id": q.get("accepted_answer_id"),
                "creation_date": pd.to_datetime(q.get("creation_date"), unit="s"),
                "link": q.get("link"),
            }
        )
    df = finalize(pd.DataFrame(rows), "question_id", "asker_id")
    df["accepted_answer_id"] = df["accepted_answer_id"].astype("Int64")
    return df


def clean_answers(raw):
    rows = []
    for a in raw:
        uid, name, rep = owner_fields(a.get("owner"))
        rows.append(
            {
                "answer_id": a["answer_id"],
                "question_id": a["question_id"],
                "answerer_id": uid,
                "answerer_name": name,
                "answerer_reputation": rep,
                "body": html_to_text(a.get("body")),
                "score": a.get("score"),
                "is_accepted": a.get("is_accepted"),
                "creation_date": pd.to_datetime(a.get("creation_date"), unit="s"),
            }
        )
    return finalize(pd.DataFrame(rows), "answer_id", "answerer_id")


def clean_users(raw):
    rows = []
    for u in raw:
        badges = u.get("badge_counts", {})
        rows.append(
            {
                "user_id": u["user_id"],
                "display_name": html.unescape(u.get("display_name", "")),
                "reputation": u.get("reputation"),
                "location": html.unescape(u.get("location") or ""),
                "account_created": pd.to_datetime(u.get("creation_date"), unit="s"),
                "gold": badges.get("gold"),
                "silver": badges.get("silver"),
                "bronze": badges.get("bronze"),
                "link": u.get("link"),
            }
        )
    return pd.DataFrame(rows).drop_duplicates("user_id")


def users_from_owners(questions, answers):
    """Fallback if FETCH_USER_DETAILS is False: use the owner info we already have."""
    cols = ["user_id", "display_name", "reputation"]
    q = questions.rename(
        columns={
            "asker_id": "user_id",
            "asker_name": "display_name",
            "asker_reputation": "reputation",
        }
    )[cols]
    a = answers.rename(
        columns={
            "answerer_id": "user_id",
            "answerer_name": "display_name",
            "answerer_reputation": "reputation",
        }
    )[cols]
    return pd.concat([q, a]).drop_duplicates("user_id")


# Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refresh", action="store_true", help="re-download from the API"
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    #1. Extract
    raw_q = load_or_fetch("questions", get_questions, args.refresh)
    answered_ids = [q["question_id"] for q in raw_q if q.get("answer_count", 0) > 0]
    raw_a = load_or_fetch("answers", lambda: get_answers(answered_ids), args.refresh)

    #2. Clean
    print("Cleaning...")
    questions = clean_questions(raw_q)
    answers = clean_answers(raw_a)
    answers = answers[
        answers.question_id.isin(questions.question_id)
    ]

    user_ids = pd.concat([questions.asker_id, answers.answerer_id]).unique().tolist()
    if FETCH_USER_DETAILS:
        raw_u = load_or_fetch("users", lambda: get_users(user_ids), args.refresh)
        users = clean_users(raw_u)
    else:
        users = users_from_owners(questions, answers)

    #3. Export
    questions.to_csv(DATA_DIR / "questions.csv", index=False, encoding="utf-8-sig")
    answers.to_csv(DATA_DIR / "answers.csv", index=False, encoding="utf-8-sig")
    users.to_csv(DATA_DIR / "users.csv", index=False, encoding="utf-8-sig")

    print(f"\nSaved to {DATA_DIR}")
    print(f"  questions.csv: {len(questions)} rows")
    print(f"  answers.csv:   {len(answers)} rows")
    print(f"  users.csv:     {len(users)} rows")


if __name__ == "__main__":
    main()
