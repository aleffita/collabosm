"""Runs ON the Colab VM: did bootstrap finish, and did it fail?"""
import os
import re

log = "/content/bootstrap.log"
if not os.path.exists(log):
    print("bootstrap_not_started")
    raise SystemExit(0)
with open(log, errors="replace") as stream:
    # The log survives retries. A marker belongs only to the latest attempt.
    txt = re.split(r"^--- bootstrap attempt [0-9.]+ ---$", stream.read(), flags=re.M)[-1]
if re.search(r"^BOOTSTRAP_FAILED(?::|$)", txt, flags=re.M):
    print("bootstrap_failed")
    print(txt[-4000:])
elif re.search(r"^BOOTSTRAP_OK$", txt, flags=re.M):
    print("bootstrap_ok")
else:
    print("bootstrap_running")
    print(txt[-400:])