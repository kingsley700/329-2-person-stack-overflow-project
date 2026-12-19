#tests that preproc does what it set out to do. 
#also checks the fallback file


import preproc


def test_lemmatize_verb_uses_base_form_for_past_tense():
    assert preproc.lemmatize_verb("found", "VBD") == "find"


def test_lemmatize_verb_keeps_present_tense():
    assert preproc.lemmatize_verb("found", "VB") == "found"


def test_lemmatize_verbs_returns_only_verbs():
    preproc.ensure_nltk_data()
    assert preproc.lemmatize_verbs("I compiled the code and it crashed.") == ["compile", "crash"]

def test_project_fallback_file_is_valid():
    fallback = preproc.read_fallback_verbs()

    assert fallback
    assert set(fallback.values()) <= set(preproc.LEVEL_NAMES)
