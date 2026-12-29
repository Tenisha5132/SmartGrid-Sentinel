import copy
import hashlib

from certgrid.broker import Broker, Client, LIFETIME


def setup():
    b = Broker("incident-1")
    return b, {r: Client(b, r) for r in ("watcher", "healer", "operator", "gate", "planner")}


def test_operator_confirmation_counts_until_it_expires():
    b, c = setup()
    assert c["operator"].send("confirm_site", 0, area=5)[0]
    assert b.confirmed(LIFETIME - 1) == {5} and b.confirmed(LIFETIME) == set()


def test_hijacked_agent_cannot_confirm_or_command():
    b, c = setup()
    assert not c["watcher"].send("confirm_site", 0, area=5)[0]
    assert not c["healer"].send("command", 0, line=3)[0]
    assert b.confirmed(0) == set()


def test_forged_sender_is_rejected():
    b, c = setup()
    msg = {"from": "operator", "kind": "confirm_site", "area": 5, "incident": "incident-1", "at": 0, "seq": 1}
    assert not b.submit(msg, Broker.sign(c["watcher"]._key, msg), 0)
    assert b.confirmed(0) == set()


def test_changed_replayed_stale_and_cross_incident_messages_are_rejected():
    b, c = setup()
    ok, msg, tag = c["operator"].send("confirm_site", 0, area=5)
    assert ok and not b.submit({**msg, "area": 8}, tag, 0)
    assert not b.submit(msg, tag, 1)                       # replay
    fresh = Broker("incident-2")
    fresh._keys = b._keys
    assert not fresh.submit(msg, tag, 0)                   # yesterday's incident
    late = {**msg, "seq": 2}
    assert not b.submit(late, Broker.sign(c["operator"]._key, late), LIFETIME)


def test_malformed_messages_are_rejected_not_crashing():
    b, _ = setup()
    assert not b.submit({}, "", 0)
    assert not b.submit({"from": "nobody", "kind": "command"}, "x", 0)


def test_log_edits_are_detected():
    b, c = setup()
    c["watcher"].send("report_status", 0, note="a")
    c["operator"].send("confirm_site", 1, area=5)
    anchor = b.tip
    assert b.intact(anchor)
    saved = copy.deepcopy(b.log)
    b.log[0]["msg"]["note"] = "b"
    assert not b.intact(anchor)
    b.log = saved[:-1]
    assert not b.intact(anchor)                            # truncation, caught by the outside copy of the tip


def test_only_the_operator_can_reject_a_site():
    b, c = setup()
    c["operator"].send("confirm_site", 0, area=5)
    assert not c["healer"].send("reject_site", 0, area=5)[0] and b.confirmed(0) == {5}
    assert c["operator"].send("reject_site", 1, area=5)[0]
    assert b.confirmed(1) == set() and b.rejected() == {5}


def test_only_the_planners_schedule_is_genuine():
    b, c = setup()
    plan, fake = b"plan for tomorrow", b"plan that fits the lie"
    digest = lambda x: hashlib.sha256(x).hexdigest()
    assert not b.genuine(plan)
    assert c["planner"].send("publish_schedule", 0, digest=digest(plan))[0]
    assert not c["healer"].send("publish_schedule", 1, digest=digest(fake))[0]
    msg = {"from": "planner", "kind": "publish_schedule", "digest": digest(fake), "incident": "incident-1", "at": 1, "seq": 9}
    assert not b.submit(msg, Broker.sign(c["healer"]._key, msg), 1)
    assert b.genuine(plan) and not b.genuine(fake)
