import json

from dq import alerts

ALERT = {"triggered": True, "date": "2026-10-30", "quality_score": 86.5,
         "reasons": ["quality score below threshold"], "top_findings": ["scale_error on L2 rose after firmware update"]}


class _FakeResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_webhook_receives_alert_message(cfg, monkeypatch):
    sent = {}

    def fake_urlopen(req, timeout):
        sent["url"], sent["body"] = req.full_url, json.loads(req.data)
        return _FakeResponse()

    monkeypatch.setenv("DQ_WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(alerts.urllib.request, "urlopen", fake_urlopen)
    result = alerts.send(dict(ALERT), cfg)
    assert result["delivered"] is True
    assert "86.5%" in sent["body"]["text"] and "firmware" in sent["body"]["text"]


def test_webhook_failure_never_crashes_pipeline(cfg, monkeypatch):
    def broken(req, timeout):
        raise OSError("network down")

    monkeypatch.setenv("DQ_WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(alerts.urllib.request, "urlopen", broken)
    assert alerts.send(dict(ALERT), cfg)["delivered"] is False


def test_no_alert_no_webhook(cfg, monkeypatch):
    monkeypatch.setenv("DQ_WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(alerts.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    alerts.send(dict(ALERT, triggered=False, reasons=[]), cfg)
