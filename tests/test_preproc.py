import preproc


def test_lemmatize_verb_uses_base_form_for_past_tense():
    assert preproc.lemmatize_verb("found", "VBD") == "find"


def test_lemmatize_verb_keeps_present_tense():
    assert preproc.lemmatize_verb("found", "VB") == "found"


def test_lemmatize_verbs_returns_only_verbs():
    preproc.ensure_nltk_data()
    assert preproc.lemmatize_verbs("I compiled the code and it crashed.") == ["compile", "crash"]


def test_read_fallback_verbs_accepts_names_numbers_and_comments(tmp_path, monkeypatch):
    fallback = tmp_path / "fallback.txt"
    fallback.write_text("# comment\n\niterate,Apply\nParse, 4  # inline comment\n", encoding="utf-8")
    monkeypatch.setattr(preproc, "FALLBACK_FILE", fallback)

    assert preproc.read_fallback_verbs() == {"iterate": 3, "parse": 4}


def test_manual_mapping_overrides_seed_table(tmp_path, monkeypatch):
    fallback = tmp_path / "fallback.txt"
    fallback.write_text("define,Create\n", encoding="utf-8")
    monkeypatch.setattr(preproc, "FALLBACK_FILE", fallback)

    verb_map = preproc.build_verb_map().set_index("verb")

    assert verb_map.loc["define", "level"] == 6
    assert verb_map.loc["define", "source"] == "manual"


def test_project_fallback_file_is_valid():
    fallback = preproc.read_fallback_verbs()

    assert fallback
    assert set(fallback.values()) <= set(preproc.LEVEL_NAMES)
