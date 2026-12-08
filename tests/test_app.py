"""Run app.py headlessly with a fake API (no server, no model needed)."""
from pathlib import Path

import requests
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")

INFO = {
    "model_version": "test-1",
    "metrics": {"test": {"gini": 0.34, "poisson_deviance": 0.58,
                         "pred_freq": 0.1, "actual_freq": 0.1}},
    "metadata": None,
}


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload, self.status_code = payload, status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code), response=self)


def test_app_shows_prediction_and_sends_only_raw_fields(monkeypatch):
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(json)
        return FakeResponse({"expected_claims_per_year": 0.25, "model_version": "test-1"})

    monkeypatch.setattr(requests, "get", lambda url, timeout: FakeResponse(INFO))
    monkeypatch.setattr(requests, "post", fake_post)

    at = AppTest.from_file(APP).run()
    assert not at.exception
    at.button[0].click().run()

    assert not at.exception
    assert set(sent) == {"DrivAge", "VehAge", "VehPower", "BonusMalus",
                         "Area", "VehGas", "Density"}
    shown = {m.label: m.value for m in at.metric}
    assert shown["Expected Claims / Year"] == "0.2500"
    assert shown["Risk Tier"] == "High Risk"  # 0.25 / 0.10 = 2.5x the average


def test_app_shows_api_validation_errors(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda url, timeout: FakeResponse(INFO))
    monkeypatch.setattr(
        requests, "post",
        lambda url, json, timeout: FakeResponse({"detail": [{"msg": "bad input"}]}, 422),
    )
    at = AppTest.from_file(APP).run()
    at.button[0].click().run()
    assert not at.exception
    assert any("rejected" in e.value for e in at.error)


def test_app_explains_when_api_is_down(monkeypatch):
    def down(url, timeout):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "get", down)
    at = AppTest.from_file(APP).run()
    assert not at.exception
    assert any("Cannot reach" in e.value for e in at.error)
    assert len(at.button) == 0  # app stops before drawing the form


def test_app_distinguishes_an_outdated_api_from_an_unreachable_one(monkeypatch):
    """API is up but has no /model-info route (old api.py): say so, not 'cannot reach'."""
    monkeypatch.setattr(requests, "get", lambda url, timeout: FakeResponse({}, 404))
    at = AppTest.from_file(APP).run()
    assert not at.exception
    messages = " ".join(e.value for e in at.error)
    assert "404" in messages and "latest version" in messages
    assert "Cannot reach" not in messages
