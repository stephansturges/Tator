"""Server-owned accounts and revocable opaque sessions for hosted Tator.

Tokens are returned only at creation and stored as hashes. This service knows
nothing about browser-supplied roles or caller-selected dataset roots.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import secrets
import time
import uuid
from dataclasses import dataclass
from typing import Any

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from . import jackpot
from .errors import DomainError
from .types import Actor


@dataclass(frozen=True)
class Login:
    actor: Actor
    token: str
    csrf: str
    expires_at: float


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _username(value: str) -> str:
    value = value.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,63}", value):
        raise DomainError("invalid_username", 422, "Use 3–64 letters, numbers, dots, underscores or hyphens.")
    return value


def _display_name(value) -> str | None:
    if value is None:
        return None
    value = " ".join(str(value).split())
    if not value:
        return None
    if len(value) > 100 or any(ord(character) < 32 for character in value):
        raise DomainError("invalid_display_name", 422, "Use a name of at most 100 characters.")
    return value


def _password(value: str) -> str:
    if not isinstance(value, str) or not 12 <= len(value) <= 1024:
        raise DomainError("invalid_password", 422, "Use a password of at least 12 characters.")
    return value


class AuthService:
    """Uses the authority database, including its short transaction boundary."""

    def __init__(self, store: Any, *, clock=time.time, session_seconds=12 * 3600):
        self.store = store
        self.clock = clock
        self.session_seconds = session_seconds
        self.hasher = PasswordHasher(time_cost=2, memory_cost=19456, parallelism=1)
        self._dummy_hash = self.hasher.hash(secrets.token_urlsafe(32))
        # (initial version, submitted version) -> box work. Versions never change.
        self._box_work_cache: dict[tuple[str, str], tuple[int, int, int, int]] = {}
        self._box_total_cache: dict[str, int] = {}
        with store.transaction() as db:
            # Execute individually: executescript would implicitly commit an
            # existing transaction and defeat last-admin/bootstrap locking.
            for sql in (
                """CREATE TABLE IF NOT EXISTS hosted_users (
                    id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('admin','annotator')),
                    disabled INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL, password_changed_at REAL NOT NULL)""",
                """CREATE TABLE IF NOT EXISTS hosted_sessions (
                    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES hosted_users(id),
                    csrf_hash TEXT NOT NULL, created_at REAL NOT NULL, expires_at REAL NOT NULL,
                    instance_id TEXT NOT NULL)""",
                """CREATE TABLE IF NOT EXISTS hosted_auth_links (
                    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES hosted_users(id),
                    purpose TEXT NOT NULL, expires_at REAL NOT NULL, used_at REAL)""",
                """CREATE TABLE IF NOT EXISTS hosted_auth_attempts (
                    id INTEGER PRIMARY KEY, username TEXT NOT NULL, address_hash TEXT NOT NULL,
                    at REAL NOT NULL, succeeded INTEGER NOT NULL DEFAULT 0)""",
                "CREATE INDEX IF NOT EXISTS hosted_auth_attempt_time ON hosted_auth_attempts(at)",
                "CREATE TABLE IF NOT EXISTS hosted_meta (key TEXT PRIMARY KEY,value TEXT NOT NULL)",
                # People's accepted-image count starts again from the latest reset.
                """CREATE TABLE IF NOT EXISTS hosted_work_count_resets (
                    id INTEGER PRIMARY KEY, user_id TEXT NOT NULL REFERENCES hosted_users(id),
                    reset_at REAL NOT NULL, actor_id TEXT NOT NULL)""",
            ):
                db.execute(sql)
            columns = {row[1] for row in db.execute("PRAGMA table_info(hosted_users)")}
            if "authority_epoch" not in columns:
                db.execute("ALTER TABLE hosted_users ADD COLUMN authority_epoch INTEGER NOT NULL DEFAULT 0")
            if "display_name" not in columns:
                db.execute("ALTER TABLE hosted_users ADD COLUMN display_name TEXT")
            if "removed_at" not in columns:
                db.execute("ALTER TABLE hosted_users ADD COLUMN removed_at REAL")
            # Pay per box for an annotator's handed-in work; NULL means unpaid.
            if "box_rate" not in columns:
                db.execute("ALTER TABLE hosted_users ADD COLUMN box_rate REAL")
            if "box_currency" not in columns:
                db.execute("ALTER TABLE hosted_users ADD COLUMN box_currency TEXT")
            # The rate a reset settled at; NULL means nothing was paid by it.
            if "box_rate" not in {row[1] for row in db.execute("PRAGMA table_info(hosted_work_count_resets)")}:
                db.execute("ALTER TABLE hosted_work_count_resets ADD COLUMN box_rate REAL")
            if "password_state" not in columns:
                db.execute("ALTER TABLE hosted_users ADD COLUMN password_state TEXT NOT NULL DEFAULT 'set'")
                # Before this column, a known password came only from bootstrap
                # (the first account) or from redeeming a link, which moves
                # password_changed_at. Every other untouched account still has
                # its random invitation password. Restores clear links, so the
                # state is recorded rather than inferred from links later.
                db.execute("""UPDATE hosted_users SET password_state='pending' WHERE password_changed_at=created_at
                    AND id <> (SELECT id FROM hosted_users ORDER BY created_at, rowid LIMIT 1)""")
            db.execute("INSERT OR IGNORE INTO hosted_meta VALUES ('instance_id',?)", (str(uuid.uuid4()),))

    @property
    def instance_id(self) -> str:
        with self.store.read_connection() as db:
            return db.execute("SELECT value FROM hosted_meta WHERE key='instance_id'").fetchone()[0]

    @staticmethod
    def _actor(row) -> Actor:
        return Actor(user_id=row["id"], role=row["role"], username=row["username"])

    @staticmethod
    def _public(row) -> dict:
        return {key: row[key] for key in ("id", "username", "role", "disabled", "created_at", "display_name", "password_state")}

    @staticmethod
    def _open_work(db, user_id: str) -> int:
        """Editable or awaiting-review images that still belong to this person."""
        return db.execute("""SELECT count(*) FROM hosted_images i
            LEFT JOIN hosted_submissions s ON s.id=i.active_submission
            WHERE (i.state IN ('assigned','returned') AND i.assignee_id=?)
               OR (i.state='submitted' AND (i.assignee_id=? OR s.actor_id=?))""", (user_id, user_id, user_id)).fetchone()[0]

    @staticmethod
    def _account(db, user_id: str):
        row = db.execute("SELECT * FROM hosted_users WHERE id=? AND removed_at IS NULL", (user_id,)).fetchone()
        if row is None:
            raise DomainError("user_not_found", 404)
        return row

    def require_admin(self, actor: Actor, db=None) -> None:
        if db is None:
            with self.store.read_connection() as conn:
                return self.require_admin(actor, conn)
        row = db.execute("SELECT role,disabled FROM hosted_users WHERE id=?", (actor.user_id,)).fetchone()
        if row is None or row["disabled"] or row["role"] != "admin":
            raise DomainError("administrator_required", 403)
        self.store._actor(db, actor, admin=True)

    def bootstrap(self, username: str, password: str) -> dict:
        username, encoded = _username(username), self.hasher.hash(_password(password))
        now, user_id = self.clock(), str(uuid.uuid4())
        with self.store.transaction() as db:
            if db.execute("SELECT 1 FROM hosted_users LIMIT 1").fetchone():
                raise DomainError("already_bootstrapped", 409)
            db.execute("INSERT INTO hosted_users(id,username,password_hash,role,disabled,created_at,password_changed_at) VALUES (?,?,?,?,0,?,?)", (user_id, username, encoded, "admin", now, now))
        return {"id": user_id, "username": username, "role": "admin"}

    def create_user(self, actor: Actor, username: str, role="annotator", *, display_name=None, password=None) -> dict:
        """Create an account with an administrator-chosen password or a one-time invitation."""
        username, display_name = _username(username), _display_name(display_name)
        if role not in ("admin", "annotator"):
            raise DomainError("invalid_role", 422)
        user_id, now = str(uuid.uuid4()), self.clock()
        token = None if password is not None else secrets.token_urlsafe(32)
        encoded = self.hasher.hash(_password(password) if password is not None else secrets.token_urlsafe(48))
        with self.store.transaction() as db:
            self.require_admin(actor, db)
            if db.execute("SELECT 1 FROM hosted_users WHERE username=?", (username,)).fetchone():
                raise DomainError("username_exists", 409, "That username is already used, possibly by a removed account.")
            db.execute("INSERT INTO hosted_users(id,username,password_hash,role,disabled,created_at,password_changed_at,display_name,password_state) "
                       "VALUES (?,?,?,?,0,?,?,?,?)", (user_id, username, encoded, role, now, now, display_name, "pending" if token else "set"))
            if token:
                db.execute("INSERT INTO hosted_auth_links VALUES (?,?,?,?,NULL)", (_digest(token), user_id, "invite", now + 86400))
        result = {"id": user_id, "username": username, "role": role, "display_name": display_name, "password_state": "pending" if token else "set"}
        if token:
            result.update(invite_token=token, expires_at=now + 86400)
        return result

    def list_users(self, actor: Actor, *, include_removed: bool = False, work: bool = True) -> list[dict]:
        """Accounts with their open work; ``work=False`` leaves out the completed-work
        counts, which read every accepted annotation, for callers that need only names."""
        now = self.clock()
        with self.store.read_connection() as db:
            self.require_admin(actor, db)
            links = {row["user_id"]: {"purpose": row["purpose"], "expires_at": row["expires_at"], "expired": row["expires_at"] <= now}
                     for row in db.execute("SELECT user_id,purpose,expires_at FROM hosted_auth_links WHERE used_at IS NULL ORDER BY expires_at")}
            admins = db.execute("SELECT count(*) FROM hosted_users WHERE role='admin' AND disabled=0 AND removed_at IS NULL").fetchone()[0]
            open_work = dict(db.execute("""SELECT who, count(*) FROM (
                    SELECT assignee_id AS who FROM hosted_images WHERE state IN ('assigned','returned','submitted') AND assignee_id IS NOT NULL
                    UNION ALL
                    SELECT s.actor_id FROM hosted_images i JOIN hosted_submissions s ON s.id=i.active_submission
                    WHERE i.state='submitted' AND (i.assignee_id IS NULL OR i.assignee_id<>s.actor_id)
                ) GROUP BY who""").fetchall())

            def account(row) -> dict:
                value = self._public(row)
                value.update(link=links.get(row["id"]), self=row["id"] == actor.user_id, removed=row["removed_at"] is not None,
                             last_administrator=row["role"] == "admin" and not row["disabled"] and admins <= 1,
                             open_work=open_work.get(row["id"], 0),
                             box_rate=row["box_rate"], box_currency=row["box_currency"] or "EUR")
                return value
            rows = db.execute("SELECT * FROM hosted_users" + ("" if include_removed else " WHERE removed_at IS NULL") + " ORDER BY username").fetchall()
            if not work:
                return [account(row) for row in rows]
            # Completed work: images an administrator approved from this
            # person's submission, i.e. accepted into the dataset, since the
            # person's latest count reset (all time without one). An image
            # counts once however many times it was approved.
            since = dict(db.execute("SELECT user_id, MAX(reset_at) FROM hosted_work_count_resets GROUP BY user_id").fetchall())
            window = """FROM hosted_reviews r JOIN hosted_submissions s ON s.id=r.submission_id
                    LEFT JOIN (SELECT user_id, MAX(reset_at) AS since FROM hosted_work_count_resets GROUP BY user_id) z ON z.user_id=s.actor_id"""
            accepted: dict[str, dict] = {}
            for row in db.execute(f"""SELECT s.actor_id AS who, i.dataset_id, d.name, COUNT(DISTINCT r.image_id) AS n, MAX(r.created_at) AS last
                    {window} JOIN hosted_images i ON i.id=r.image_id JOIN hosted_datasets d ON d.id=i.dataset_id
                    WHERE r.action='approved' AND r.created_at >= COALESCE(z.since, 0)
                    GROUP BY s.actor_id, i.dataset_id ORDER BY n DESC"""):
                entry = accepted.setdefault(row["who"], {"accepted": 0, "last_accepted_at": None, "by_dataset": []})
                entry["accepted"] += row["n"]
                entry["last_accepted_at"] = max(entry["last_accepted_at"] or 0, row["last"])
                entry["by_dataset"].append({"dataset_id": row["dataset_id"], "name": row["name"], "accepted": row["n"]})
            # Boxes: from each accepted image's latest approved submission,
            # compared with what the person was handed (the assignment's
            # starting version, which may hold pre-labels).
            latest: dict[tuple[str, str], tuple[str, str, str | None]] = {}
            for row in db.execute(f"""SELECT s.actor_id AS who, r.image_id, i.dataset_id, s.version_id, m.initial_version
                    {window} JOIN hosted_images i ON i.id=r.image_id
                    LEFT JOIN hosted_assignment_members m ON m.assignment_id=s.assignment_id AND m.image_id=s.image_id
                    WHERE r.action='approved' AND r.created_at >= COALESCE(z.since, 0) ORDER BY r.created_at"""):
                latest[(row["who"], row["image_id"])] = (row["dataset_id"], row["version_id"], row["initial_version"])
            boxes = self._box_work(db, [(initial, version) for _, version, initial in latest.values()])
            for (who, _), (dataset_id, version, initial) in latest.items():
                entry = accepted.get(who)
                if entry is None:
                    continue
                total, drawn, edited, removed = boxes[(initial or "", version)]
                for key, value in (("boxes", total), ("boxes_drawn", drawn), ("boxes_edited", edited), ("boxes_removed", removed)):
                    entry[key] = entry.get(key, 0) + value
                for item in entry["by_dataset"]:
                    if item["dataset_id"] == dataset_id:
                        item["boxes"] = item.get("boxes", 0) + total
            returned = dict(db.execute(f"""SELECT s.actor_id, COUNT(*) {window}
                    WHERE r.action='returned' AND r.created_at >= COALESCE(z.since, 0) GROUP BY s.actor_id""").fetchall())
            handed_in, games = self._handed_in(db), jackpot.overview(db, now)
            users = []
            for row in rows:
                value = account(row)
                value["jackpot"] = games.get(row["id"], dict(jackpot.DEFAULTS))
                paid = handed_in.get(row["id"], self._no_handed_in())
                value.update(work={**accepted.get(row["id"], {"accepted": 0, "last_accepted_at": None, "by_dataset": []}),
                                   "returned": returned.get(row["id"], 0), "counted_since": since.get(row["id"]),
                                   "handed_in": {**paid, "value": self._worth(paid, row["box_rate"])}})
                users.append(value)
            return users

    @staticmethod
    def _no_handed_in() -> dict:
        return {"images": 0, "boxes": 0, "bonus_boxes": 0, "waiting": 0, "last_at": None}

    @staticmethod
    def _worth(work: dict, rate) -> float | None:
        return round((work["boxes"] + work["bonus_boxes"]) * rate, 6) if rate else None

    def _handed_in(self, db, user_id: str | None = None) -> dict[str, dict]:
        """Paid work: the boxes in the images each person handed in since their
        latest count reset. An image counts once, at its latest submission. One
        returned for changes stops counting until it is handed in again; one
        waiting for review counts already (``waiting`` says how many). A reset
        settles what counted at that moment, so an image handed in again after
        it adds only the boxes above the number already settled. Boxes handed in
        during a jackpot boost add ``bonus_boxes`` on top."""
        rows = db.execute(f"""SELECT who, img, version_id, created_at,
                    sid IN (SELECT active_submission FROM hosted_images WHERE state='submitted' AND active_submission IS NOT NULL) AS waiting
                FROM (SELECT s.actor_id AS who, s.image_id AS img, s.version_id, s.created_at, s.id AS sid,
                             ROW_NUMBER() OVER (PARTITION BY s.actor_id, s.image_id ORDER BY s.created_at DESC, s.rowid DESC) AS n
                      FROM hosted_submissions s{" WHERE s.actor_id=?" if user_id else ""}) latest
                LEFT JOIN (SELECT user_id, MAX(reset_at) AS since FROM hosted_work_count_resets GROUP BY user_id) z ON z.user_id=latest.who
                WHERE n=1 AND created_at >= COALESCE(z.since, 0)
                  AND sid NOT IN (SELECT submission_id FROM hosted_reviews WHERE action='returned' AND submission_id IS NOT NULL)""",
                          (user_id,) if user_id else ()).fetchall()
        settled = self._settled_versions(db, {(row["who"], row["img"]) for row in rows}, user_id)
        totals = self._box_totals(db, [row["version_id"] for row in rows] + [version for versions in settled.values() for version in versions])
        boosted = jackpot.boosted_credits(db, user_id)
        work: dict[str, dict] = {}
        for row in rows:
            entry = work.setdefault(row["who"], self._no_handed_in())
            paid = max((totals[version] for version in settled.get((row["who"], row["img"]), ())), default=0)
            entry["images"] += 1
            entry["boxes"] += max(0, totals[row["version_id"]] - paid)
            entry["bonus_boxes"] = round(entry["bonus_boxes"] + jackpot.bonus(boosted.get((row["who"], row["img"]), ()), paid, totals[row["version_id"]]), 6)
            entry["waiting"] += 1 if row["waiting"] else 0
            entry["last_at"] = max(entry["last_at"] or 0, row["created_at"])
        return work

    @staticmethod
    def _settled_versions(db, wanted: set[tuple[str, str]], user_id: str | None) -> dict[tuple[str, str], set[str]]:
        """For each wanted (person, image): the versions that counted at one of
        the person's paid resets, being the latest hand-in then and not returned."""
        resets: dict[str, list[float]] = {}
        for row in db.execute(f"SELECT user_id, reset_at FROM hosted_work_count_resets WHERE box_rate > 0{' AND user_id=?' if user_id else ''} ORDER BY reset_at",
                              (user_id,) if user_id else ()):
            resets.setdefault(row["user_id"], []).append(row["reset_at"])
        settled: dict[tuple[str, str], set[str]] = {}
        for who, moments in resets.items():
            if not any(person == who for person, _ in wanted):
                continue
            earlier: dict[str, list] = {}
            for row in db.execute("""SELECT s.image_id, s.version_id, s.created_at,
                        (SELECT MIN(r.created_at) FROM hosted_reviews r WHERE r.submission_id=s.id AND r.action='returned') AS returned_at
                    FROM hosted_submissions s WHERE s.actor_id=? AND s.created_at < ? ORDER BY s.created_at, s.rowid""", (who, moments[-1])):
                if (who, row["image_id"]) in wanted:
                    earlier.setdefault(row["image_id"], []).append(row)
            for image_id, hand_ins in earlier.items():
                for moment in moments:
                    before = [row for row in hand_ins if row["created_at"] < moment]
                    if before and (before[-1]["returned_at"] is None or before[-1]["returned_at"] >= moment):
                        settled.setdefault((who, image_id), set()).add(before[-1]["version_id"])
        return settled

    def _box_totals(self, db, versions: list[str]) -> dict[str, int]:
        """Objects in each annotation version. Versions never change."""
        missing = sorted({version for version in versions if version not in self._box_total_cache})
        for start in range(0, len(missing), 500):
            chunk = missing[start:start + 500]
            for row in db.execute(f"SELECT id, annotations_json FROM hosted_annotation_versions WHERE id IN ({','.join('?' * len(chunk))})", chunk):
                try:
                    value = json.loads(row["annotations_json"]).get("objects") or []
                except (ValueError, AttributeError):
                    value = []
                self._box_total_cache[row["id"]] = sum(1 for item in value if isinstance(item, dict))
        return {version: self._box_total_cache.get(version, 0) for version in versions}

    def earnings(self, actor: Actor) -> dict:
        """What the signed-in annotator's handed-in boxes are worth since their
        latest count reset, at the price per box an administrator set."""
        with self.store.read_connection() as db:
            row = db.execute("SELECT role,box_rate,box_currency FROM hosted_users WHERE id=? AND removed_at IS NULL", (actor.user_id,)).fetchone()
            if row is None:
                raise DomainError("user_not_found", 404)
            rate = row["box_rate"] if row["role"] == "annotator" else None
            if not rate:
                return {"user_id": actor.user_id, "rate": None}
            work = self._handed_in(db, actor.user_id).get(actor.user_id, self._no_handed_in())
            since = db.execute("SELECT MAX(reset_at) FROM hosted_work_count_resets WHERE user_id=?", (actor.user_id,)).fetchone()[0]
            return {"user_id": actor.user_id, "rate": rate, "currency": row["box_currency"] or "EUR", **work,
                    "value": self._worth(work, rate), "counted_since": since}

    def set_box_rate(self, actor: Actor, user_id: str, rate, currency: str | None) -> dict:
        """The price per box of this person's handed-in work; None or 0 stops paying."""
        if rate is not None:
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or not 0 <= rate <= 1000:
                raise DomainError("invalid_box_rate", 422, "Use a price per box from 0 to 1000.")
            rate = round(float(rate), 6) or None
        currency = (currency or "EUR").strip().upper()
        if not re.fullmatch(r"[A-Z]{3}", currency):
            raise DomainError("invalid_currency", 422, "Use a three-letter currency code, such as EUR.")
        with self.store.transaction() as db:
            self.require_admin(actor, db)
            self._account(db, user_id)
            db.execute("UPDATE hosted_users SET box_rate=?,box_currency=? WHERE id=?", (rate, currency, user_id))
        return {"user_id": user_id, "box_rate": rate, "box_currency": currency}

    def _box_work(self, db, pairs: list[tuple[str | None, str]]) -> dict[tuple[str, str], tuple[int, int, int, int]]:
        """Boxes in each submitted version, and how many of them the person
        drew (new), edited (moved, resized or reclassed) or removed, compared
        with the starting version. Matching is by object id."""
        wanted = {(initial or "", version) for initial, version in pairs}
        missing = [pair for pair in wanted if pair not in self._box_work_cache]
        ids = sorted({value for pair in missing for value in pair if value})
        objects: dict[str, list] = {}
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            for row in db.execute(f"SELECT id, annotations_json FROM hosted_annotation_versions WHERE id IN ({','.join('?' * len(chunk))})", chunk):
                try:
                    value = json.loads(row["annotations_json"]).get("objects") or []
                except (ValueError, AttributeError):
                    value = []
                objects[row["id"]] = [item for item in value if isinstance(item, dict)]
        shape = lambda item: (item.get("class_id"), json.dumps(item.get("bbox")), json.dumps(item.get("polygon")))
        for initial, version in missing:
            before = {item.get("id"): shape(item) for item in objects.get(initial, [])}
            after = objects.get(version, [])
            drawn = sum(1 for item in after if item.get("id") not in before)
            edited = sum(1 for item in after if item.get("id") in before and before[item.get("id")] != shape(item))
            removed = len(before.keys() - {item.get("id") for item in after})
            self._box_work_cache[(initial, version)] = (len(after), drawn, edited, removed)
        return {pair: self._box_work_cache[pair] for pair in wanted}

    def reset_work_count(self, actor: Actor, user_id: str) -> dict:
        """Start this person's accepted-image count and earnings again from now.

        Only the count's starting point moves: reviews and history are kept."""
        with self.store.transaction() as db:
            self.require_admin(actor, db)
            self._account(db, user_id)
            now = self.clock()
            db.execute("""INSERT INTO hosted_work_count_resets(user_id,reset_at,actor_id,box_rate)
                          SELECT id,?,?,box_rate FROM hosted_users WHERE id=?""", (now, actor.user_id, user_id))
            return {"user_id": user_id, "counted_since": now}

    def set_profile(self, actor: Actor, user_id: str, display_name) -> dict:
        display_name = _display_name(display_name)
        with self.store.transaction() as db:
            self.require_admin(actor, db)
            self._account(db, user_id)
            db.execute("UPDATE hosted_users SET display_name=? WHERE id=?", (display_name, user_id))
            return self._public(db.execute("SELECT * FROM hosted_users WHERE id=?", (user_id,)).fetchone())

    def set_password(self, actor: Actor, user_id: str, password: str) -> dict:
        """Administrator-chosen password; signs the person out and cancels open links."""
        encoded, now = self.hasher.hash(_password(password)), self.clock()
        with self.store.transaction() as db:
            self.require_admin(actor, db)
            row = self._account(db, user_id)
            if row["disabled"]:
                raise DomainError("user_not_available", 409, "Enable this account before setting its password.")
            db.execute("UPDATE hosted_users SET password_hash=?,password_changed_at=?,password_state='set',authority_epoch=authority_epoch+1 WHERE id=?",
                       (encoded, now, user_id))
            db.execute("DELETE FROM hosted_auth_links WHERE user_id=?", (user_id,))
            db.execute("DELETE FROM hosted_sessions WHERE user_id=?", (user_id,))
            self._forget_failed_logins(db, user_id)
            return self._public(db.execute("SELECT * FROM hosted_users WHERE id=?", (user_id,)).fetchone())

    @staticmethod
    def _forget_failed_logins(db, user_id: str) -> None:
        # Guesses against the old password no longer matter once a new one is
        # set, so the person is not locked out right after a reset. The
        # per-address limit is unchanged.
        db.execute("DELETE FROM hosted_auth_attempts WHERE succeeded=0 AND username=(SELECT username FROM hosted_users WHERE id=?)", (user_id,))

    def cancel_links(self, actor: Actor, user_id: str) -> dict:
        with self.store.transaction() as db:
            self.require_admin(actor, db)
            self._account(db, user_id)
            removed = db.execute("DELETE FROM hosted_auth_links WHERE user_id=? AND used_at IS NULL", (user_id,)).rowcount
        return {"cancelled": removed}

    def remove_user(self, actor: Actor, user_id: str) -> dict:
        """Hide an account permanently. Attribution and history stay intact."""
        now = self.clock()
        with self.store.transaction() as db:
            self.require_admin(actor, db)
            row = self._account(db, user_id)
            if user_id == actor.user_id:
                raise DomainError("own_account_protected", 409, "You cannot remove your own account.")
            if row["role"] == "admin" and not row["disabled"]:
                count = db.execute("SELECT count(*) FROM hosted_users WHERE role='admin' AND disabled=0 AND removed_at IS NULL").fetchone()[0]
                if count <= 1:
                    raise DomainError("last_administrator", 409, "Keep at least one active administrator.")
            work = self._open_work(db, user_id)
            if work:
                raise DomainError("user_has_open_work", 409, f"This person still has {work} unfinished or submitted image(s). Review, recall or move them first.")
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='hosted_tranches'").fetchone():
                tranches = db.execute("SELECT count(*) FROM hosted_tranches WHERE annotator_id=? AND lifecycle IN ('draft','active')", (user_id,)).fetchone()[0]
                if tranches:
                    raise DomainError("user_has_open_tranches", 409, f"This person is the annotator of {tranches} open tranche(s). Change their annotator or close them first.")
            db.execute("UPDATE hosted_users SET disabled=1,removed_at=?,authority_epoch=authority_epoch+1 WHERE id=?", (now, user_id))
            db.execute("DELETE FROM hosted_sessions WHERE user_id=?", (user_id,))
            db.execute("DELETE FROM hosted_auth_links WHERE user_id=?", (user_id,))
        return {"id": user_id, "removed": True}

    def set_user(self, actor: Actor, user_id: str, *, disabled: bool, role: str,
                 expected_role: str | None = None, expected_disabled: bool | None = None) -> dict:
        if role not in ("admin", "annotator"):
            raise DomainError("invalid_role", 422)
        with self.store.transaction() as db:
            self.require_admin(actor, db)
            row = self._account(db, user_id)
            if user_id == actor.user_id and (bool(disabled) or role != row["role"]):
                raise DomainError("own_account_protected", 409, "You cannot disable or demote your own account. Another administrator can change it.")
            if expected_role is not None and (row["role"] != expected_role or bool(row["disabled"]) != expected_disabled):
                raise DomainError("user_changed", 409, "This account changed. Refresh before editing it again.")
            if row["role"] == "admin" and not row["disabled"] and (disabled or role != "admin"):
                count = db.execute("SELECT count(*) FROM hosted_users WHERE role='admin' AND disabled=0 AND removed_at IS NULL").fetchone()[0]
                if count <= 1:
                    raise DomainError("last_administrator", 409)
            db.execute("UPDATE hosted_users SET disabled=?,role=?,authority_epoch=authority_epoch+? WHERE id=?", (int(disabled), role, int(bool(row["disabled"]) != bool(disabled) or row["role"] != role), user_id))
            db.execute("DELETE FROM hosted_sessions WHERE user_id=?", (user_id,))
            if disabled:
                db.execute("DELETE FROM hosted_auth_links WHERE user_id=?", (user_id,))
            return self._public(db.execute("SELECT * FROM hosted_users WHERE id=?", (user_id,)).fetchone())

    def reset_link(self, actor: Actor, user_id: str) -> dict:
        """New one-time link: a 24-hour invitation until a password exists, else a one-hour reset."""
        now, token = self.clock(), secrets.token_urlsafe(32)
        with self.store.transaction() as db:
            self.require_admin(actor, db)
            row = db.execute("SELECT disabled,password_state FROM hosted_users WHERE id=? AND removed_at IS NULL", (user_id,)).fetchone()
            if row is None or row["disabled"]:
                raise DomainError("user_not_available", 404)
            purpose, lifetime = ("invite", 86400) if row["password_state"] == "pending" else ("reset", 3600)
            db.execute("DELETE FROM hosted_auth_links WHERE user_id=?", (user_id,))
            db.execute("DELETE FROM hosted_sessions WHERE user_id=?", (user_id,))
            db.execute("UPDATE hosted_users SET authority_epoch=authority_epoch+1 WHERE id=?", (user_id,))
            db.execute("INSERT INTO hosted_auth_links VALUES (?,?,?,?,NULL)", (_digest(token), user_id, purpose, now + lifetime))
        return {"reset_token": token, "expires_at": now + lifetime, "purpose": purpose}

    def redeem(self, token: str, password: str) -> None:
        encoded, now = self.hasher.hash(_password(password)), self.clock()
        with self.store.transaction() as db:
            row = db.execute("SELECT l.*,u.disabled FROM hosted_auth_links l JOIN hosted_users u ON u.id=l.user_id WHERE l.token_hash=?", (_digest(token),)).fetchone()
            if row is None or row["used_at"] is not None or row["expires_at"] <= now or row["disabled"]:
                raise DomainError("invalid_or_expired_link", 400)
            db.execute("UPDATE hosted_users SET password_hash=?,password_changed_at=?,password_state='set',authority_epoch=authority_epoch+1 WHERE id=?", (encoded, now, row["user_id"]))
            db.execute("UPDATE hosted_auth_links SET used_at=? WHERE token_hash=?", (now, _digest(token)))
            db.execute("DELETE FROM hosted_sessions WHERE user_id=?", (row["user_id"],))
            self._forget_failed_logins(db, row["user_id"])

    def login(self, username: str, password: str, address: str) -> Login:
        # Record attempts before expensive hashing so parallel callers cannot
        # all pass a stale rate-limit check.
        username, now = str(username).strip().lower()[:128], self.clock()
        address_hash = _digest(address)
        with self.store.transaction() as db:
            db.execute("DELETE FROM hosted_auth_attempts WHERE at<?", (now - 900,))
            per_user = db.execute("SELECT count(*) FROM hosted_auth_attempts WHERE username=? AND succeeded=0", (username,)).fetchone()[0]
            per_address = db.execute("SELECT count(*) FROM hosted_auth_attempts WHERE address_hash=?", (address_hash,)).fetchone()[0]
            if per_user >= 10 or per_address >= 100:
                raise DomainError("login_rate_limited", 429)
            attempt = db.execute("INSERT INTO hosted_auth_attempts(username,address_hash,at) VALUES (?,?,?)", (username, address_hash, now)).lastrowid
            row = db.execute("SELECT * FROM hosted_users WHERE username=?", (username,)).fetchone()
        encoded = row["password_hash"] if row else self._dummy_hash
        valid = False
        try:
            valid = len(password) <= 1024 and self.hasher.verify(encoded, password)
        except (VerificationError, InvalidHashError, TypeError):
            pass
        if not valid or row is None:
            raise DomainError("invalid_credentials", 401, "Username or password is incorrect.")
        if row["disabled"]:
            # Only someone who knows the password learns that the account is
            # disabled, so they ask an administrator instead of resetting it.
            raise DomainError("actor_inactive", 403, "This account can no longer sign in. Ask an administrator.")
        token = secrets.token_urlsafe(32)
        csrf = _digest("tator-csrf\0" + token)
        expires_at = now + self.session_seconds
        with self.store.transaction() as db:
            current = db.execute("SELECT * FROM hosted_users WHERE id=?", (row["id"],)).fetchone()
            if current is None or current["disabled"] or current["password_hash"] != encoded:
                raise DomainError("invalid_credentials", 401)
            instance = db.execute("SELECT value FROM hosted_meta WHERE key='instance_id'").fetchone()[0]
            db.execute("DELETE FROM hosted_sessions WHERE expires_at<=?", (now,))
            db.execute("INSERT INTO hosted_sessions VALUES (?,?,?,?,?,?)", (_digest(token), row["id"], _digest(csrf), now, expires_at, instance))
            db.execute("UPDATE hosted_auth_attempts SET succeeded=1 WHERE id=?", (attempt,))
            actor = self._actor(current)
        return Login(actor, token, csrf, expires_at)

    def authenticate(self, token: str, *, csrf: str | None = None) -> Actor:
        with self.store.read_connection() as db:
            row = db.execute("""SELECT u.*,s.csrf_hash,s.expires_at,s.instance_id
                FROM hosted_sessions s JOIN hosted_users u ON u.id=s.user_id
                WHERE s.token_hash=?""", (_digest(token),)).fetchone()
            instance = db.execute("SELECT value FROM hosted_meta WHERE key='instance_id'").fetchone()[0]
        if row is None or row["disabled"] or row["expires_at"] <= self.clock() or row["instance_id"] != instance:
            raise DomainError("login_required", 401)
        if csrf is not None and not hmac.compare_digest(row["csrf_hash"], _digest(csrf)):
            raise DomainError("csrf_rejected", 403)
        return Actor(user_id=row["id"], role=row["role"], username=row["username"],
                     session_id=_digest(token), instance_id=instance)

    def session_csrf(self, token: str) -> str:
        # Stable within a login so a second tab cannot invalidate the first
        # tab's next save. Rotating the opaque login token rotates this too.
        self.authenticate(token)
        return _digest("tator-csrf\0" + token)

    def logout(self, token: str) -> None:
        with self.store.transaction() as db:
            db.execute("DELETE FROM hosted_sessions WHERE token_hash=?", (_digest(token),))

    @staticmethod
    def invalidate_restored_sessions(db) -> None:
        for table in ("hosted_sessions", "hosted_auth_links", "hosted_editor_leases"):
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                db.execute(f"DELETE FROM {table}")
        db.execute("INSERT OR REPLACE INTO hosted_meta VALUES ('instance_id',?)", (str(uuid.uuid4()),))
