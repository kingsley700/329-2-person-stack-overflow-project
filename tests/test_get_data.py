import pandas as pd

from get_data import finalize, html_to_text


def test_html_to_text_drops_code_blocks_and_keeps_inline_code():
    body = "<p>Use <code>List</code> &amp; more</p><pre><code>int x = 1;</code></pre>"
    assert html_to_text(body) == "Use List & more"


def test_html_to_text_handles_missing_body():
    assert html_to_text(None) == ""


def test_finalize_removes_duplicates_and_deleted_users():
    posts = pd.DataFrame({"answer_id": [1, 1, 2, 3], "answerer_id": [10, 10, None, 30]})

    result = finalize(posts, "answer_id", "answerer_id")

    assert result["answer_id"].tolist() == [1, 3]
    assert result["answerer_id"].dtype == "int64"
