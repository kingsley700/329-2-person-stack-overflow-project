
# Lemmatize question verbs and build the Bloom's verb map
# using the seed table, WordNet synonyms, and manual fallback

from pathlib import Path

from collections import Counter

import nltk
import pandas as pd
from nltk.corpus import wordnet


SETUP_DIR = Path(__file__).resolve().parent
DATA_DIR = SETUP_DIR / "data files"

SEED_FILE = SETUP_DIR / "bloom_verbs.csv"
FALLBACK_FILE = SETUP_DIR / "fallback_verbs.txt"

LEVEL_NAMES = {
    1: "Remember",
    2: "Understand",
    3: "Apply",
    4: "Analyze",
    5: "Evaluate",
    6: "Create"
}

SYNSETS_PER_VERB = 1

# Generic verbs should not inherit a Bloom's level from synonyms
GENERIC_VERBS = {
    "be", "have", "do", "get", "go", "make", "take", "give", "put", "set",
    "let", "come", "see", "try", "want", "need", "work", "seem", "keep",
    "say", "look", "help", "start", "begin", "return", "add", "hold", "turn",
    "bring", "move", "leave", "place", "lay", "pass", "lead", "stand",
    "feel", "think", "act", "call"
}

NLTK_DATA = {
    "corpora/wordnet": "wordnet",
    "tokenizers/punkt_tab": "punkt_tab",
    "taggers/averaged_perceptron_tagger_eng": "averaged_perceptron_tagger_eng"
}


def ensure_nltk_data():
    for path, name in NLTK_DATA.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def lemmatize_verbs(text):
    if not isinstance(text, str) or not text:
        return []

    verbs = []

    for word, tag in nltk.pos_tag(nltk.word_tokenize(text)):
        if tag.startswith("VB") and word.isalpha():
            verbs.append(lemmatize_verb(word.lower(), tag))

    return verbs


def lemmatize_verb(word, tag):
    candidates = wordnet._morphy(word, wordnet.VERB)

    if not candidates:
        return word

    # Handle irregular past-tense verbs
    if tag in ("VBD", "VBN"):
        changed = [c for c in candidates if c != word]

        if changed:
            return changed[0]

    return candidates[0]


def read_seed_verbs():
    seed = pd.read_csv(SEED_FILE)
    seed["verb"] = seed["verb"].str.strip().str.lower()

    return dict(zip(seed["verb"], seed["level"]))


def find_synonyms(seed):
    candidates = {}

    for verb, level in seed.items():
        for synset in wordnet.synsets(verb, pos=wordnet.VERB)[:SYNSETS_PER_VERB]:
            for lemma in synset.lemma_names():
                lemma = lemma.lower()

                if "_" in lemma or lemma in seed or lemma in GENERIC_VERBS:
                    continue

                # Only use synonyms whose main verb sense matches
                lemma_synsets = wordnet.synsets(lemma, pos=wordnet.VERB)

                if not lemma_synsets or lemma_synsets[0] != synset:
                    continue

                candidates.setdefault(lemma, set()).add(level)

    # Leave synonyms associated with multiple levels unmapped
    return {
        verb: list(levels)[0]
        for verb, levels in candidates.items()
        if len(levels) == 1
    }


def read_fallback_verbs():
    fallback = {}

    if not FALLBACK_FILE.exists():
        return fallback

    name_to_level = {
        name.lower(): level
        for level, name in LEVEL_NAMES.items()
    }

    for line in FALLBACK_FILE.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()

        if not line:
            continue

        verb, level = [part.strip().lower() for part in line.split(",")]

        fallback[verb] = (
            int(level) if level.isdigit() else name_to_level[level]
        )

    return fallback


def build_verb_map():
    seed = read_seed_verbs()
    synonyms = find_synonyms(seed)
    fallback = read_fallback_verbs()

    rows = []

    for source, verbs in [
        ("seed", seed),
        ("synonym", synonyms),
        ("manual", fallback)
    ]:
        for verb, level in verbs.items():
            rows.append({
                "verb": verb,
                "level": level,
                "level_name": LEVEL_NAMES[level],
                "source": source
            })

    # Manual mappings override synonyms, which override seed mappings
    verb_map = pd.DataFrame(rows).drop_duplicates(
        "verb",
        keep="last"
    )

    return verb_map.sort_values(
        ["level", "verb"]
    ).reset_index(drop=True)


def main():
    ensure_nltk_data()

    print("Building verb map...")

    verb_map = build_verb_map()

    print("\nLemmatizing question verbs...")

    questions = pd.read_csv(DATA_DIR / "questions.csv")

    title_verbs = questions["title"].map(lemmatize_verbs)
    body_verbs = questions["body"].map(lemmatize_verbs)

    question_verbs = pd.DataFrame({
        "question_id": questions["question_id"],
        "title_verbs": title_verbs.map(";".join),
        "body_verbs": body_verbs.map(";".join)
    })

    # Find verbs that remain unmapped after the table and WordNet
    mapped = set(verb_map["verb"])

    unmapped = sorted({
        verb
        for verbs in list(title_verbs) + list(body_verbs)
        for verb in verbs
        if verb not in mapped
    })

    # Save generated files
    verb_map.to_csv(DATA_DIR / "verb_map.csv", index=False)

    question_verbs.to_csv(
        DATA_DIR / "question_verbs.csv",
        index=False
    )

    pd.DataFrame({"verb": unmapped}).to_csv(
        DATA_DIR / "unmapped_verbs.csv",
        index=False
    )

    # Display only the remaining unmapped verbs
    print("\nUnmapped verbs:")

    for verb in unmapped:
        print(verb)

    all_verbs = (
        sum(len(v) for v in title_verbs)
        + sum(len(v) for v in body_verbs)
    )

    print(f"\nQuestions processed: {len(questions)}")
    print(f"Unique unmapped verbs: {len(unmapped)}")
    print("\nSaved verb_map.csv, question_verbs.csv, and unmapped_verbs.csv")


if __name__ == "__main__":
    main()
