"""Email, and nothing else.

The PLAY alert is the one output of this project that has to survive
everything, and it used to borrow its sender from nightly_backtest.py - which
imports the backtest, which imports the legacy LSTM predictor, which imports
TensorFlow. Every PLAY email therefore loaded 1.2 s of a machine-learning
stack it never used, and any import failure anywhere in that legacy code
would have taken the alert down with it. Standard library only, on purpose.

A send is retried. The budget mails for the Must-Be-Won draws of 2026-12-19
and 2026-12-23 were both lost to one `SMTPServerDisconnected` each: a single
attempt, a printed line nobody reads, and a green step. The caller now gets
the outcome back and fails its step when a mail that was due did not go out.
"""

from __future__ import annotations

import os
import smtplib
import time
from email.message import EmailMessage


def undelivered(outcome: bool | None) -> bool:
    """Whether `maybe_send_email`'s outcome means a due mail was lost.

    False always does. None - SMTP not configured - is the normal state of a
    laptop and a fault in GitHub Actions: there a missing secret loses the mail
    exactly as a rejected password does, and must not pass as a green step.
    """
    if outcome is False:
        return True
    return outcome is None and os.environ.get("GITHUB_ACTIONS") == "true"


# Seconds to wait before the second, third and fourth attempt.
RETRY_DELAYS = (5, 20, 60)


def _send_once(server: str, user: str, password: str, msg: EmailMessage) -> None:
    with smtplib.SMTP_SSL(server, 465, timeout=30) as s:
        s.login(user, password)
        s.send_message(msg)


def maybe_send_email(subject: str, body: str, *, sleep=time.sleep) -> bool | None:
    """Send when SMTP_SERVER / SMTP_USER / SMTP_PASS / EMAIL_TO are set; say so
    when they are not; never raise.

    True: sent. False: configured, and every attempt failed. None: SMTP is not
    configured here, which is the normal state of a laptop and not a failure.
    """
    server = os.environ.get('SMTP_SERVER')
    user = os.environ.get('SMTP_USER')
    password = os.environ.get('SMTP_PASS')
    to_addr = os.environ.get('EMAIL_TO')
    from_addr = os.environ.get('EMAIL_FROM', user)
    if not (server and user and password and to_addr and from_addr):
        print("[email] SMTP env not configured (SMTP_SERVER/SMTP_USER/SMTP_PASS/EMAIL_TO) - not sending")
        return None
    msg = EmailMessage()
    msg['Subject'] = subject
    msg['From'] = from_addr
    msg['To'] = to_addr
    msg.set_content(body)
    attempts = len(RETRY_DELAYS) + 1
    for attempt in range(1, attempts + 1):
        try:
            _send_once(server, user, password, msg)
            print(f"[email] SENT to {to_addr}: {subject}")
            return True
        except smtplib.SMTPAuthenticationError as e:
            # A rejected password does not get better with waiting.
            print(f"[email] FAILED to send ({type(e).__name__}): {e}")
            return False
        except Exception as e:
            # Loud failure - an alert that silently fails is worse than none
            print(f"[email] FAILED to send, attempt {attempt}/{attempts} "
                  f"({type(e).__name__}): {e}")
            if attempt < attempts:
                sleep(RETRY_DELAYS[attempt - 1])
    # smtplib reports Gmail's "535 Username and Password not accepted" as
    # SMTPServerDisconnected: Gmail closes the connection after the first
    # rejected AUTH and login() then fails on the next mechanism. That is what
    # the December 2026 failures were - a revoked app password, not a network
    # blip.
    print("[email] giving up. If this is SMTPServerDisconnected on every run, "
          "the SMTP password was rejected: renew SMTP_PASS (repo secret and "
          "~/.lotto_env).")
    return False
