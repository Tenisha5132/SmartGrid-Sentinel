"""Message broker for the agents: one identity and key per agent, a fixed permission table, freshness, and a chained log.

The gate trusts exactly one kind of message from outside: a site confirmation signed by the operator, for this incident,
within its lifetime. Everything an agent writes is advice. Keys are per process here; a deployment would use hardware keys.
"""
import hashlib
import hmac
import json
import secrets

PERMISSIONS = {
    "watcher": {"read_alerts", "report_status"},
    "defender": {"read_status", "propose_open"},
    "healer": {"read_status", "propose_close", "propose_load"},
    "investigator": {"read_status", "request_check"},
    "operator": {"read_status", "confirm_site", "reject_site", "stop"},
    "gate": {"read_status", "command"},
    "planner": {"publish_schedule"},
}
LIFETIME = 12  # five-minute steps: a confirmation is good for one hour
LONGER = {"publish_schedule": 576}  # a day-ahead schedule is made the day before and used for a day


class Rejected(Exception):
    pass


class Broker:
    def __init__(self, incident):
        self.incident, self.log, self.tip = incident, [], "0" * 64
        self._keys = {r: secrets.token_bytes(32) for r in PERMISSIONS}
        self._seq = {r: 0 for r in PERMISSIONS}

    def key(self, role):
        """Handed to the agent's process once, at start. No agent ever holds another agent's key."""
        return self._keys[role]

    @staticmethod
    def sign(key, msg):
        return hmac.new(key, json.dumps(msg, sort_keys=True).encode(), hashlib.sha256).hexdigest()

    def submit(self, msg, tag, now):
        try:
            self._check(msg, tag, now)
            verdict = "accepted"
        except Rejected as e:
            verdict = f"rejected: {e}"
        entry = dict(msg=msg, verdict=verdict, at=now, prev=self.tip)
        self.tip = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
        self.log.append(entry)
        return verdict == "accepted"

    def _check(self, msg, tag, now):
        role = msg.get("from")
        if role not in PERMISSIONS or not hmac.compare_digest(self.sign(self._keys[role], msg), tag):
            raise Rejected("bad signature")
        if msg.get("kind") not in PERMISSIONS[role]:
            raise Rejected("not permitted")
        if msg.get("incident") != self.incident or not 0 <= now - msg.get("at", now + 1) < LONGER.get(msg["kind"], LIFETIME):
            raise Rejected("stale or from another incident")
        if msg.get("seq", 0) <= self._seq[role]:
            raise Rejected("replayed")
        self._seq[role] = msg["seq"]

    def _areas(self, kind, since):
        return {e["msg"]["area"] for e in self.log if e["verdict"] == "accepted" and e["msg"]["kind"] == kind and e["msg"]["at"] > since}

    def confirmed(self, now):
        """Areas the gate may treat as honest: accepted operator confirmations that have not expired."""
        return self._areas("confirm_site", now - LIFETIME) - self.rejected()

    def rejected(self):
        """Areas the operator found to be lying. Their readings are dropped for the rest of the incident."""
        return self._areas("reject_site", -1)

    def genuine(self, schedule):
        """The schedule (bytes) is the last one the planner signed. The gate must not use any other."""
        signed = [e["msg"]["digest"] for e in self.log if e["verdict"] == "accepted" and e["msg"]["kind"] == "publish_schedule"]
        return bool(signed) and hmac.compare_digest(signed[-1], hashlib.sha256(schedule).hexdigest())

    def intact(self, anchor):
        """The chain matches the last tip that was copied outside the broker."""
        tip = "0" * 64
        for e in self.log:
            if e["prev"] != tip:
                return False
            tip = hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest()
        return tip == anchor


class Client:
    """What one agent holds: its own name and key."""

    def __init__(self, broker, role):
        self.broker, self.role, self._key, self._seq = broker, role, broker.key(role), 0

    def send(self, kind, now, **body):
        self._seq += 1
        msg = {**body, "from": self.role, "kind": kind, "incident": self.broker.incident, "at": now, "seq": self._seq}
        tag = Broker.sign(self._key, msg)
        return self.broker.submit(msg, tag, now), msg, tag
