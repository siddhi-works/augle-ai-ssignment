"""The public demo: opens, checks a sample, says what to look at, and keeps working when the helper does not."""
import pytest

testing = pytest.importorskip("streamlit.testing.v1")


@pytest.fixture(scope="module")
def app():
    page = testing.AppTest.from_file("../app/streamlit_app.py", default_timeout=60).run()
    assert not page.exception
    return page


def rerun(page, sample="Break by the fence"):
    """The test tool wants the choice of a button group as a list."""
    for group in page.get("button_group"):
        group.set_value({"source": ["Sample"], "sample": [sample]}.get(group.key, []))
    return page.run()


def html(page):
    return " ".join(str(e.proto.body) for e in page.get("html"))


def test_first_sample_is_checked(app):
    text = html(app)
    assert "Hat and vest seen" in text and "1 worker checked" in text


def test_missing_vests_are_pointed_out(app):
    """On Normal, the red braces of one man count as a vest: a known mistake, told on the page."""
    app.select_slider[0].set_value("Only when sure")
    rerun(app, "At the dam")
    assert not app.exception
    assert "Please check 3 of 3 workers" in html(app) and "Vest not seen" in html(app)


def test_results_come_from_the_final_test(app):
    table = app.dataframe[0].value
    assert table["Score"].tolist() == [0.705, 0.853, 0.913]


def test_a_broken_helper_does_not_stop_the_page(app, monkeypatch):
    import demo

    def broken(*args, **kwargs):
        raise RuntimeError("secret detail")
    monkeypatch.setattr(demo, "Auditor", broken)
    app.chat_input[0].set_value("How many photos?")
    rerun(app)
    assert not app.exception
    shown = " ".join(m.value for m in app.markdown)
    assert "not available right now" in shown and "secret detail" not in shown
