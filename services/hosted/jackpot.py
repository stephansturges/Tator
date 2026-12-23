"""Jackpot game: every so many handed-in boxes earn a spin, and a winning spin
makes the boxes handed in during the next minutes count more.

An administrator sets it for each annotator. The server counts the boxes, draws
the result and records both, so the page only shows what was decided here.
"""
from __future__ import annotations

import json
import math
import secrets

from .errors import DomainError

SYMBOLS = ("seven", "coin", "cherry", "bell", "diamond", "clover")
DEFAULTS = {"enabled": False, "spin_boxes": 100, "win_chance": 50.0, "boost_minutes": 10.0, "multiplier": 2.0}
LIMITS = {"spin_boxes": (1, 100000), "win_chance": (0, 100), "boost_minutes": (1, 1440), "multiplier": (1, 10)}
# A boost lasts this much longer, so that the reels do not use up its first seconds.
REELS_SECONDS = 5.0


def install(con) -> None:
    con.execute("CREATE TABLE IF NOT EXISTS hosted_jackpot_settings (user_id TEXT PRIMARY KEY REFERENCES hosted_users(id),"
                "enabled INTEGER NOT NULL,spin_boxes INTEGER NOT NULL,win_chance REAL NOT NULL,boost_minutes REAL NOT NULL,"
                "multiplier REAL NOT NULL,actor_id TEXT NOT NULL,updated_at REAL NOT NULL)")
    # progress: boxes counted towards the next spin; spins: earned, not played yet.
    con.execute("CREATE TABLE IF NOT EXISTS hosted_jackpot_state (user_id TEXT PRIMARY KEY REFERENCES hosted_users(id),"
                "progress INTEGER NOT NULL DEFAULT 0,spins INTEGER NOT NULL DEFAULT 0,"
                "boost_until REAL NOT NULL DEFAULT 0,boost_multiplier REAL NOT NULL DEFAULT 1)")
    con.execute("CREATE TABLE IF NOT EXISTS hosted_jackpot_spins (user_id TEXT NOT NULL REFERENCES hosted_users(id),operation_id TEXT NOT NULL,"
                "created_at REAL NOT NULL,won INTEGER NOT NULL,win_chance REAL NOT NULL,symbols_json TEXT NOT NULL,"
                "extended INTEGER NOT NULL,boost_minutes REAL NOT NULL,boost_multiplier REAL NOT NULL,PRIMARY KEY(user_id,operation_id))")
    # What one hand-in raised the image's box count from and to, and what each of
    # those new boxes counted for at that moment.
    con.execute("CREATE TABLE IF NOT EXISTS hosted_jackpot_credits (submission_id TEXT PRIMARY KEY REFERENCES hosted_submissions(id),"
                "user_id TEXT NOT NULL,image_id TEXT NOT NULL,boxes_before INTEGER NOT NULL,boxes_now INTEGER NOT NULL,multiplier REAL NOT NULL,created_at REAL NOT NULL)")
    con.execute("CREATE INDEX IF NOT EXISTS hosted_jackpot_credits_user ON hosted_jackpot_credits(user_id,image_id)")


def _settings(con, user_id: str) -> dict:
    row = con.execute("SELECT enabled,spin_boxes,win_chance,boost_minutes,multiplier FROM hosted_jackpot_settings WHERE user_id=?", (user_id,)).fetchone()
    return {**dict(row), "enabled": bool(row["enabled"])} if row else dict(DEFAULTS)


def _state(con, user_id: str) -> dict:
    row = con.execute("SELECT progress,spins,boost_until,boost_multiplier FROM hosted_jackpot_state WHERE user_id=?", (user_id,)).fetchone()
    return dict(row) if row else {"progress": 0, "spins": 0, "boost_until": 0.0, "boost_multiplier": 1.0}


def _store(con, user_id: str, state: dict) -> None:
    con.execute("INSERT INTO hosted_jackpot_state(user_id,progress,spins,boost_until,boost_multiplier) VALUES (?,?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET "
                "progress=excluded.progress,spins=excluded.spins,boost_until=excluded.boost_until,boost_multiplier=excluded.boost_multiplier",
                (user_id, state["progress"], state["spins"], state["boost_until"], state["boost_multiplier"]))


def _advance(state: dict, spin_boxes: int) -> None:
    earned, state["progress"] = divmod(state["progress"], spin_boxes)
    state["spins"] += earned


def _boxes(annotations_json: str) -> int:
    return sum(1 for item in json.loads(annotations_json).get("objects") or [] if isinstance(item, dict))


def credit(con, user_id: str, image_id: str, submission_id: str, now: float) -> None:
    """Count one hand-in, in its own transaction. Only boxes above what this
    person already handed in for the image are new; handing it in twice adds nothing."""
    settings, state = _settings(con, user_id), _state(con, user_id)
    boosted = state["boost_until"] > now
    if not settings["enabled"] and not boosted:
        return
    counts = {row["id"]: _boxes(row["annotations_json"]) for row in con.execute(
        "SELECT s.id,v.annotations_json FROM hosted_submissions s JOIN hosted_annotation_versions v ON v.id=s.version_id "
        "WHERE s.actor_id=? AND s.image_id=?", (user_id, image_id))}
    total, before = counts.pop(submission_id), max(counts.values(), default=0)
    if total <= before:
        return
    con.execute("INSERT INTO hosted_jackpot_credits VALUES (?,?,?,?,?,?,?)",
                (submission_id, user_id, image_id, before, total, state["boost_multiplier"] if boosted else 1.0, now))
    if settings["enabled"]:
        # Real boxes earn spins; a boost does not speed that up.
        state["progress"] += total - before
        _advance(state, settings["spin_boxes"])
        _store(con, user_id, state)


def boosted_credits(con, user_id: str | None = None) -> dict[tuple[str, str], list]:
    """(person, image) -> hand-ins whose new boxes count more than once."""
    credits: dict[tuple[str, str], list] = {}
    for row in con.execute("SELECT user_id,image_id,boxes_before,boxes_now,multiplier FROM hosted_jackpot_credits WHERE multiplier>1"
                           + (" AND user_id=?" if user_id else ""), (user_id,) if user_id else ()):
        credits.setdefault((row["user_id"], row["image_id"]), []).append(row)
    return credits


def bonus(credits, settled: int, total: int) -> float:
    """Extra boxes for one image, for the part of its count between ``settled``
    and ``total`` that was first handed in during a boost."""
    return round(sum(max(0, min(row["boxes_now"], total) - max(row["boxes_before"], settled)) * (row["multiplier"] - 1) for row in credits), 6)


def overview(con, now: float) -> dict[str, dict]:
    """Settings and results of everyone who has the game, for People."""
    played = {row["user_id"]: row for row in con.execute("SELECT user_id,count(*) AS spins,sum(won) AS wins FROM hosted_jackpot_spins GROUP BY user_id")}
    result = {}
    for (user_id,) in con.execute("SELECT user_id FROM hosted_jackpot_settings").fetchall():
        state, row = _state(con, user_id), played.get(user_id)
        result[user_id] = {**_settings(con, user_id), "progress": state["progress"], "waiting_spins": state["spins"],
                           "played": row["spins"] if row else 0, "won": row["wins"] if row else 0,
                           "boost_until": state["boost_until"] if state["boost_until"] > now else None, "boost_multiplier": state["boost_multiplier"]}
    return result


class JackpotService:
    def __init__(self, store, auth, *, rng=None):
        self.store, self.auth, self.rng = store, auth, rng or secrets.SystemRandom()

    def _public(self, con, user_id: str) -> dict:
        settings, state = _settings(con, user_id), _state(con, user_id)
        left = state["boost_until"] - self.store.clock()
        return {"user_id": user_id, **settings, "progress": state["progress"], "spins": state["spins"],
                "boost": {"seconds": round(left, 1), "multiplier": state["boost_multiplier"]} if left > 0 else None}

    def state(self, actor) -> dict:
        with self.store.read_connection() as con:
            self.store._actor(con, actor)
            return self._public(con, actor.user_id) if actor.role == "annotator" else {"user_id": actor.user_id, "enabled": False, "boost": None}

    def spin(self, actor, operation_id: str) -> dict:
        """Play one earned spin. The same operation asked again gives the same result."""
        with self.store.transaction() as con:
            self.store._actor(con, actor)
            user_id = actor.user_id
            row = con.execute("SELECT * FROM hosted_jackpot_spins WHERE user_id=? AND operation_id=?", (user_id, operation_id)).fetchone()
            if row is None:
                settings, state, now = _settings(con, user_id), _state(con, user_id), self.store.clock()
                if actor.role != "annotator" or not settings["enabled"]:
                    raise DomainError("jackpot_off", 409, "The jackpot is not switched on for you.")
                if state["spins"] < 1:
                    raise DomainError("jackpot_no_spin", 409, "There is no spin to play yet.")
                state["spins"] -= 1
                won, running = self.rng.random() * 100 < settings["win_chance"], state["boost_until"] > now
                symbols = [self.rng.choice(SYMBOLS)] * 3
                while not won and len(set(symbols)) == 1:
                    symbols = [self.rng.choice(SYMBOLS) for _ in range(3)]
                if won:
                    # A second win only adds time: boosts never multiply each other.
                    state["boost_until"] = (state["boost_until"] if running else now + REELS_SECONDS) + settings["boost_minutes"] * 60
                    if not running:
                        state["boost_multiplier"] = settings["multiplier"]
                _store(con, user_id, state)
                con.execute("INSERT INTO hosted_jackpot_spins VALUES (?,?,?,?,?,?,?,?,?)",
                            (user_id, operation_id, now, won, settings["win_chance"], json.dumps(symbols), won and running,
                             settings["boost_minutes"], state["boost_multiplier"]))
                row = con.execute("SELECT * FROM hosted_jackpot_spins WHERE user_id=? AND operation_id=?", (user_id, operation_id)).fetchone()
            return {**self._public(con, user_id), "result": {"won": bool(row["won"]), "symbols": json.loads(row["symbols_json"]), "extended": bool(row["extended"]),
                                                             "minutes": row["boost_minutes"], "multiplier": row["boost_multiplier"]}}

    def configure(self, actor, user_id: str, values: dict) -> dict:
        clean = {"enabled": bool(values["enabled"])}
        for key, (low, high) in LIMITS.items():
            value = values[key]
            if not math.isfinite(value) or not low <= value <= high:
                raise DomainError("jackpot_settings_invalid", 422, "Use 1 to 100,000 boxes per spin, a chance of 0 to 100 %, 1 to 1,440 minutes and a factor of 1 to 10.")
            clean[key] = round(value, 4) if key != "spin_boxes" else int(value)
        with self.store.transaction() as con:
            self.auth.require_admin(actor, con)
            if self.auth._account(con, user_id)["role"] != "annotator":
                raise DomainError("jackpot_annotators_only", 422, "The jackpot is for annotators.")
            con.execute("INSERT INTO hosted_jackpot_settings VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET enabled=excluded.enabled,"
                        "spin_boxes=excluded.spin_boxes,win_chance=excluded.win_chance,boost_minutes=excluded.boost_minutes,multiplier=excluded.multiplier,"
                        "actor_id=excluded.actor_id,updated_at=excluded.updated_at",
                        (user_id, clean["enabled"], clean["spin_boxes"], clean["win_chance"], clean["boost_minutes"], clean["multiplier"], actor.user_id, self.store.clock()))
            state = _state(con, user_id)
            _advance(state, clean["spin_boxes"])
            _store(con, user_id, state)
        return {"user_id": user_id, **clean}
