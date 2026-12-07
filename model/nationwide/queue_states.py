"""Work queue for the national run: one row per task (a state, or a part of a big state), with status todo /
running / done / failed, so runs can resume and several workers on one machine never take the same task. A file lock
guards every change.

Usage:
    python queue_states.py init QUEUE.csv [--only AL,AK,...]    create the queue (all 50 states + DC by default)
    python queue_states.py claim QUEUE.csv WORKER                print the next todo task and mark it running
    python queue_states.py mark QUEUE.csv TASK done|failed|todo [NOTE]
    python queue_states.py status QUEUE.csv
"""
import csv
import datetime
import fcntl
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["task", "status", "worker", "started", "finished", "note"]


def tasks(only=None):
    out = []
    with open(os.path.join(HERE, "states.csv")) as fh:
        for r in csv.DictReader(fh):
            if only and r["abbr"] not in only:
                continue
            n = int(r["parts"])
            out += [r["abbr"]] if n == 1 else [f"{r['abbr']}:{k}/{n}" for k in range(1, n + 1)]
    return out


class Locked:
    def __init__(self, path):
        self.path, self.lock = path, open(path + ".lock", "w")

    def __enter__(self):
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        rows = list(csv.DictReader(open(self.path))) if os.path.exists(self.path) else []
        return rows

    def write(self, rows):
        tmp = self.path + ".tmp"
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, self.path)

    def __exit__(self, *exc):
        fcntl.flock(self.lock, fcntl.LOCK_UN)
        self.lock.close()


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def main():
    cmd, path = sys.argv[1], sys.argv[2]
    q = Locked(path)
    with q as rows:
        if cmd == "init":
            only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[3] == "--only" else None
            have = {r["task"] for r in rows}
            rows += [dict(task=t, status="todo", worker="", started="", finished="", note="") for t in tasks(only)
                     if t not in have]
            q.write(rows)
            print(len(rows), "tasks")
        elif cmd == "claim":
            r = next((r for r in rows if r["status"] == "todo"), None)
            if r is None:
                sys.exit(1)
            r.update(status="running", worker=sys.argv[3], started=now(), finished="")
            q.write(rows)
            print(r["task"])
        elif cmd == "mark":
            task, status = sys.argv[3], sys.argv[4]
            r = next(r for r in rows if r["task"] == task)
            r.update(status=status, finished=now() if status in ("done", "failed") else "",
                     note=sys.argv[5] if len(sys.argv) > 5 else r["note"])
            q.write(rows)
        elif cmd == "status":
            from collections import Counter
            print(dict(Counter(r["status"] for r in rows)))
            for r in rows:
                if r["status"] in ("running", "failed"):
                    print(r["status"], r["task"], r["worker"], r["started"], r["note"])
        else:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
