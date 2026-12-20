"""Keep the app running: start demo.py, and if it stops, write down why and
start it again.

Usage: python supervise.py [any demo.py arguments, e.g. --port 8770]
The log is logs/supervisor.log. Stop with Ctrl+C.
"""
import logging
import subprocess
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

log = logging.getLogger("supervisor")


def run(command, max_restarts=10, window=600, delay=3):
    """Run `command`; restart it after a failure, at most `max_restarts`
    times within `window` seconds. Returns the last exit code."""
    restarts = []
    while True:
        started = time.time()
        log.info("starting: %s", " ".join(command))
        child = subprocess.Popen(command)
        try:
            code = child.wait()
        except KeyboardInterrupt:
            stop(child)
            log.info("stopped by hand")
            return 0
        log.warning("the app stopped with exit code %s after %.0f s", code, time.time() - started)
        if code == 0:
            return 0
        now = time.time()
        restarts = [t for t in restarts if now - t < window] + [now]
        if len(restarts) > max_restarts:
            log.error("stopped %d times in %d s; not restarting again. See logs/app.log and logs/crash.log",
                      len(restarts), window)
            return code
        try:
            time.sleep(delay)
        except KeyboardInterrupt:
            log.info("stopped by hand")
            return 0


def stop(child):
    """Stop the app too, so it does not keep holding the port."""
    child.terminate()
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill()


def main():
    Path("logs").mkdir(exist_ok=True)
    log.setLevel(logging.INFO)
    form = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (RotatingFileHandler("logs/supervisor.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8"),
                    logging.StreamHandler()):
        handler.setFormatter(form)
        log.addHandler(handler)
    sys.exit(run([sys.executable, "demo.py", *sys.argv[1:]]))


if __name__ == "__main__":
    main()
