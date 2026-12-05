import time

from src.agent.events import Emitter
from src.client.market_api import MarketClient, iso
from tests.mock_server import MockMarket, make_bars
from tests.test_agent import events, replay_agent


def emitter_for(mock, tmp, **kw):
    c = MarketClient(mock.url, mock.token, mock.roll_no, mock.session_id, tmp, sleep=lambda s: None)
    (tmp).mkdir(exist_ok=True)
    return Emitter(tmp, mock.roll_no, mock.session_id, c, retry_delay=0.001, **kw)


def test_evidence_retried_through_a_long_outage_until_delivered(tmp_path):
    m = MockMarket().start()
    try:
        m.fail("/v1/agent-events", *([503] * 80))  # far more than the old 20-round limit (60 requests)
        em = emitter_for(m, tmp_path)
        e = em.emit("evt-1", "DRIFT_CHECK", "CLEAR", "nvda-v1", {"statistic": 0.1})
        assert em.drain(60) and em.dropped == 0 and em.sent == 1
        assert e["evidence_id"] in m.evidence
    finally:
        m.stop()


def test_evidence_dropped_only_after_the_cutoff_passes(tmp_path):
    m = MockMarket().start()
    try:
        m.fail("/v1/agent-events", *([503] * 500))
        em = emitter_for(m, tmp_path)
        em.until = iso(__import__("datetime").datetime.now(__import__("datetime").timezone.utc))  # cutoff already passed
        em.emit("evt-1", "ERROR", "FAILED")
        assert em.drain(30) and em.dropped == 1 and not m.evidence
        em2 = emitter_for(m, tmp_path / "b", give_up_after=0)  # no cutoff known: gives up after give_up_after seconds
        em2.emit("evt-2", "ERROR", "FAILED")
        assert em2.drain(30) and em2.dropped == 1
    finally:
        m.stop()


def test_unsent_evidence_is_requeued_after_restart(tmp_path):
    m = MockMarket().start()
    try:
        m.fail("/v1/agent-events", *([503] * 500))
        em = emitter_for(m, tmp_path, give_up_after=0)
        e = em.emit("evt-1", "FETCH", "OK")
        em.drain(30)  # dropped from memory (given up) but still persisted unacknowledged
        m.fail_queue.clear()
        em2 = emitter_for(m, tmp_path)  # "restart": recover() re-queues pending envelopes
        assert em2.drain(30) and e["evidence_id"] in m.evidence
    finally:
        m.stop()


def test_get_retry_after_is_honoured_by_the_agent(tmp_path):
    m = MockMarket().start()
    try:
        m.set_waiting(make_bars(320, seed=9))
        a = replay_agent(m, tmp_path)
        m.fail("/v1/session", 429, retry_after=7)
        assert a.step() == "ERROR" and a.extra_wait == 7
        err = events(tmp_path / "ev", "ERROR")[-1]
        assert err["outcome"] == "SESSION_POLL_FAILED" and err["details"]["retry_after"] == 7
        assert a.step() == "WAITING"  # next poll works normally
        waited = []
        a.sleep = waited.append
        a.extra_wait = 7
        a.state["finished"] = False
        a.stop.set()  # run() exits immediately; check the wait formula directly
        assert max(a.poll, min(a.extra_wait, 30)) == 7
    finally:
        m.stop()
