from fastapi.testclient import TestClient

import app.main as main
from app.models import AskResponse
from app.ratelimit import SlidingWindowLimiter


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_limiter_allows_up_to_max_then_reports_wait():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(max_calls=3, window_s=60, clock=clock)
    assert [limiter.try_acquire() for _ in range(3)] == [0, 0, 0]
    clock.now += 20
    assert limiter.try_acquire() == 40  # oldest call frees up 40s from now


def test_limiter_frees_slots_after_window():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(max_calls=1, window_s=60, clock=clock)
    assert limiter.try_acquire() == 0
    assert limiter.try_acquire() > 0
    clock.now += 60
    assert limiter.try_acquire() == 0


def test_ask_endpoint_returns_429_with_retry_after(monkeypatch):
    monkeypatch.setattr(main.settings, "llm_api_key", "test-key")
    monkeypatch.setattr(main, "ask_rate_limiter", SlidingWindowLimiter(max_calls=2, window_s=60))
    monkeypatch.setattr(main, "get_agent", lambda: None)
    monkeypatch.setattr(main, "ask", lambda agent, q: AskResponse(answer="ok", cited_ntsb_numbers=[]))
    client = TestClient(main.app)

    codes = [client.post("/ask", json={"question": "How many accidents?"}).status_code for _ in range(2)]
    blocked = client.post("/ask", json={"question": "How many accidents?"})

    assert codes == [200, 200]
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) > 0
    assert "per minute" in blocked.json()["detail"]
