"""The spoken-output backstop: TTS must never read markdown symbols aloud."""
from backend.app.agent.spoken import to_spoken_text


def test_strips_headings_bullets_and_emphasis():
    raw = "## What I see\n\n* a cup\n* a book\n\n**Bold** text with `code`."
    assert to_spoken_text(raw) == "What I see a cup a book Bold text with code."


def test_strips_numbered_lists_and_joins_lines():
    assert to_spoken_text("1. First\n2. Second") == "First Second"


def test_strips_links_emoji_and_blockquotes():
    raw = "> [Luma](https://example.com) is here! 😊"
    assert to_spoken_text(raw) == "Luma is here!"


def test_keeps_underscores_inside_words():
    assert to_spoken_text("note_utterance is a tool") == "note_utterance is a tool"


def test_empty_reply_stays_empty():
    assert to_spoken_text("") == ""


def test_urls_are_not_read_aloud():
    assert "youtube.com" not in to_spoken_text(
        "Watch it at https://www.youtube.com/watch?v=abc.")
    out = to_spoken_text("Watch https://x.test/a and www.y.test/b.")
    assert "x.test" not in out and "y.test" not in out
    assert out == "Watch and"
