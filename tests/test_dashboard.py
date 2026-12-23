from streamlit.testing.v1 import AppTest


def test_controls():
    a = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not a.error and not a.exception and len(a.metric) == 5
    assert a.metric[0].value == "10.06%"
    a.sidebar.selectbox[0].select("Neural").run()
    assert not a.exception and len(a.metric) == 5
    a.slider[0].set_value(1).run()
    assert not a.exception


def test_presentation():
    a = AppTest.from_file("../app.py", default_timeout=60).run()
    for view in ["Experiments", "Film", "Interactive globe", "Paper"]:
        a.sidebar.radio[0].set_value(view).run()
        assert not a.exception and a.title[0].value == view
