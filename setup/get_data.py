# import and use stack exchange api
# import the '#java' tag data into a csv
# store all data in data files folder

import argparse
import html
import json
import os
import random
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()  # Loads SE_API_KEY from the .env file in the repo root

# Settings
TAG = "java"
SORT = "votes"  #Claude overview recommended over activity due to denser network?
MAX_QUESTION_PAGES = 10  #100 questions per page = 1,000 questions
FETCH_USER_DETAILS = True  #For /users call for location, badges whatever

#Snowball sampling (goes from user, checks questions, checks users who answered, checks THEIR questions, loops)
MAX_WAVES = 2  #How many times to expand after original seed askers
MAX_USERS_PER_WAVE = 500  #Random sample per wave to maintain quota check
MAX_PAGES_PER_USER_BATCH = 10  #Per 100 users, caps prolific askers
ONLY_TAGGED = True  #Keep only users' questions that carry (Java) TAG
RANDOM_SEED = 329  #Makes per wave sample reproducible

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


def get_user_questions(user_ids): #Downloads all, then throws non-java out later
    """Every question asked by these users (the API has no tag filter here,
    so we filter on our side)."""
    out = []
    for c in chunks(user_ids):
        out += fetch_all(
            f"/users/{';'.join(map(str, c))}/questions",
            max_pages=MAX_PAGES_PER_USER_BATCH,
            sort="creation",
            order="desc",
            filter="withbody",
        )
    if ONLY_TAGGED:
        out = [q for q in out if TAG in q.get("tags", [])]
    return out


def owner_id(post): #UID of QA poster
    return (post.get("owner") or {}).get("user_id")


def snowball(seed_q, seed_a, seed_answered_ids, refresh, max_waves, max_users):
    """Snowball sample outward from the askers of the seed questions.

    Wave 0 = askers of the seed questions. For each wave: fetch all of those
    users' questions, fetch the answers to them, and every answerer we haven't
    seen yet becomes the next wave. Returns (questions, answers, user -> wave).
    """
    rng = random.Random(RANDOM_SEED)
    all_q = {q["question_id"]: q for q in seed_q}
    all_a = {a["answer_id"]: a for a in seed_a}
    answers_fetched = set(seed_answered_ids)

    frontier = sorted({owner_id(q) for q in seed_q} - {None})
    user_wave = {uid: 0 for uid in frontier}

    for wave in range(max_waves):
        if not frontier:
            print(f"Wave {wave}: no new users, stopping early")
            break
        if max_users and len(frontier) > max_users:
            #Users left out stay in data, they just don't get expanded
            frontier = sorted(rng.sample(frontier, max_users))
        print(f"\nWave {wave}: expanding {len(frontier)} users")
        expanding = set(frontier)

        qs = load_or_fetch(
            f"snowball/wave{wave}_questions",
            lambda: get_user_questions(frontier),
            refresh,
        )
        for q in qs:
            all_q.setdefault(q["question_id"], q)

        todo = [
            qid
            for qid, q in all_q.items()
            if owner_id(q) in expanding
            and q.get("answer_count", 0) > 0
            and qid not in answers_fetched
        ]
        ans = load_or_fetch(
            f"snowball/wave{wave}_answers", lambda: get_answers(todo), refresh
        )
        answers_fetched.update(todo)
        for a in ans:
            all_a.setdefault(a["answer_id"], a)

        #Everyone who answered a question by this wave's users is "related"
        next_frontier = set()
        for a in all_a.values():
            q = all_q.get(a["question_id"])
            uid = owner_id(a)
            if q and owner_id(q) in expanding and uid and uid not in user_wave:
                user_wave[uid] = wave + 1
                next_frontier.add(uid)
        frontier = sorted(next_frontier)
        print(
            f"Wave {wave} done: {len(all_q)} questions, {len(all_a)} answers, "
            f"{len(user_wave)} users total, {len(frontier)} new for wave {wave + 1}"
        )

    #Label answerers on questions of users that weren't expanded (sampled out,
    #or last wave) as one wave past their asker
    for a in sorted(
        all_a.values(),
        key=lambda a: user_wave.get(owner_id(all_q.get(a["question_id"], {})), 1e9),
    ):
        asker = owner_id(all_q.get(a["question_id"], {}))
        uid = owner_id(a)
        if uid and uid not in user_wave and asker in user_wave:
            user_wave[uid] = user_wave[asker] + 1

    return list(all_q.values()), list(all_a.values()), user_wave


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
    parser.add_argument(
        "--waves", type=int, default=MAX_WAVES, help="snowball waves to expand"
    )
    parser.add_argument(
        "--max-users",
        type=int,
        default=MAX_USERS_PER_WAVE,
        help="max users expanded per wave (0 = no cap)",
    )
    args = parser.parse_args()

    (RAW_DIR / "snowball").mkdir(parents=True, exist_ok=True)

    #1. Extract: seed with the top TAG questions, then snowball out through users
    seed_q = load_or_fetch("questions", get_questions, args.refresh)
    answered_ids = [q["question_id"] for q in seed_q if q.get("answer_count", 0) > 0]
    seed_a = load_or_fetch("answers", lambda: get_answers(answered_ids), args.refresh)
    raw_q, raw_a, user_wave = snowball(
        seed_q, seed_a, answered_ids, args.refresh, args.waves, args.max_users or None
    )

    #2. Clean
    print("Cleaning...")
    questions = clean_questions(raw_q)
    answers = clean_answers(raw_a)
    answers = answers[
        answers.question_id.isin(questions.question_id)
    ]

    user_ids = pd.concat([questions.asker_id, answers.answerer_id]).unique().tolist()
    if FETCH_USER_DETAILS:
        raw_u = load_or_fetch(
            "snowball/users", lambda: get_users(user_ids), args.refresh
        )
        users = clean_users(raw_u)
    else:
        users = users_from_owners(questions, answers)
    users["wave"] = users["user_id"].map(user_wave).astype("Int64")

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
