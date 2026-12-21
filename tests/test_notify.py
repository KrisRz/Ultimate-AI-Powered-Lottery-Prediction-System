"""The sender retries, and tells its caller whether the mail went out.

Two budget mails (Must-Be-Won draws of 2026-12-19 and 2026-12-23) were lost to
a single SMTPServerDisconnected each, in a step that stayed green.
"""

import smtplib

import pytest

from scripts.monitoring import ev_alert, notify, ticket_mail

SMTP_ENV = {"SMTP_SERVER": "smtp.example.test", "SMTP_USER": "sender@example.test",
            "SMTP_PASS": "x", "EMAIL_TO": "reader@example.test"}


@pytest.fixture
def smtp_env(monkeypatch):
    for key, value in SMTP_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("EMAIL_FROM", raising=False)


def _failing(times, exc):
    calls = []

    def send_once(server, user, password, msg):
        calls.append(msg["Subject"])
        if len(calls) <= times:
            raise exc

    return calls, send_once


def test_a_dropped_connection_is_retried_until_it_goes_through(smtp_env, monkeypatch, capsys):
    calls, send_once = _failing(2, smtplib.SMTPServerDisconnected("Connection unexpectedly closed"))
    monkeypatch.setattr(notify, "_send_once", send_once)
    waits = []
    assert notify.maybe_send_email("LOTTO budget", "body", sleep=waits.append) is True
    assert len(calls) == 3
    assert waits == list(notify.RETRY_DELAYS[:2])
    out = capsys.readouterr().out
    assert "attempt 1/4" in out and "[email] SENT" in out


def test_it_gives_up_after_the_last_attempt_and_says_so(smtp_env, monkeypatch):
    calls, send_once = _failing(99, smtplib.SMTPServerDisconnected("closed"))
    monkeypatch.setattr(notify, "_send_once", send_once)
    waits = []
    assert notify.maybe_send_email("s", "b", sleep=waits.append) is False
    assert len(calls) == len(notify.RETRY_DELAYS) + 1
    assert waits == list(notify.RETRY_DELAYS)


def test_a_rejected_password_is_not_retried(smtp_env, monkeypatch):
    calls, send_once = _failing(99, smtplib.SMTPAuthenticationError(535, b"bad credentials"))
    monkeypatch.setattr(notify, "_send_once", send_once)
    assert notify.maybe_send_email("s", "b", sleep=lambda _: pytest.fail("slept")) is False
    assert len(calls) == 1


def test_no_smtp_configuration_is_not_a_failure(monkeypatch):
    for key in SMTP_ENV:
        monkeypatch.delenv(key, raising=False)
    assert notify.maybe_send_email("s", "b") is None


def test_the_alert_step_fails_when_a_due_mail_was_not_delivered(monkeypatch):
    monkeypatch.setenv("EV_ALERT_TEST", "1")
    monkeypatch.setattr(ev_alert, "maybe_send_email", lambda *a: False)
    with pytest.raises(SystemExit) as exit_:
        ev_alert.main()
    assert exit_.value.code == 1


@pytest.mark.parametrize("outcome", [True, None])
def test_the_alert_step_passes_when_sent_or_not_configured(monkeypatch, outcome):
    monkeypatch.setenv("EV_ALERT_TEST", "1")
    monkeypatch.setattr(ev_alert, "maybe_send_email", lambda *a: outcome)
    ev_alert.main()


def test_the_ticket_workflow_fails_when_its_mail_was_not_delivered(monkeypatch):
    monkeypatch.setattr(ticket_mail, "build_ticket_mail", lambda *a, **k: ("s", "b", None))
    monkeypatch.setattr(ticket_mail.pre_ev_gate, "run", lambda: None)
    monkeypatch.setattr(ticket_mail, "_archive_span", lambda: None)
    monkeypatch.setattr(ticket_mail, "maybe_send_email", lambda *a: False)
    assert ticket_mail.main() == 1
    monkeypatch.setattr(ticket_mail, "maybe_send_email", lambda *a: True)
    assert ticket_mail.main() == 0


def test_missing_smtp_secrets_lose_the_mail_in_actions_but_not_on_a_laptop(monkeypatch):
    assert notify.undelivered(False) and not notify.undelivered(True)
    assert not notify.undelivered(None)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert notify.undelivered(None)
    assert notify.undelivered(False) and not notify.undelivered(True)


def test_the_alert_step_fails_in_actions_when_smtp_is_not_configured(monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("EV_ALERT_TEST", "1")
    monkeypatch.setattr(ev_alert, "maybe_send_email", lambda *a: None)
    with pytest.raises(SystemExit) as exit_:
        ev_alert.main()
    assert exit_.value.code == 1
