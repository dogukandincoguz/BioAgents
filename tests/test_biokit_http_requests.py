"""Tests for the request loop of the shared biokit HTTP core.

``test_biokit_http.py`` covers the caps, the URL policy and the backoff
arithmetic in isolation. This file covers the loop that uses them: retries,
redirects, the response cache, the per-host rate limiter, and what the client
says when it finally gives up.

Nothing here touches the network. The session is replaced with a scripted fake
and the clock is faked, so a test for a 30-second backoff costs no time.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest
import requests

from biokit._http import (
    CACHE_FOREVER,
    DEFAULT_BACKOFF_CAP,
    RETRYABLE_STATUS,
    USER_AGENT,
    HttpClient,
    HttpError,
    _HostLimiter,
    _parse_retry_after,
)

if TYPE_CHECKING:
    from pathlib import Path

URL = "https://www.ebi.ac.uk/thing"


class FakeResponse:
    """The handful of attributes ``_request`` actually reads off a response."""

    def __init__(
        self,
        status_code: int = 200,
        text: str = "{}",
        headers: dict[str, str] | None = None,
        *,
        redirect: bool = False,
        permanent: bool = False,
    ) -> None:
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}
        self.is_redirect = redirect
        self.is_permanent_redirect = permanent

    @property
    def ok(self) -> bool:
        return self.status_code < 400


class FakeSession:
    """Serves a scripted list of responses (or raises a scripted exception)."""

    def __init__(self, *scripted: FakeResponse | Exception) -> None:
        self.scripted = list(scripted)
        self.calls: list[dict[str, Any]] = []
        self.headers: dict[str, str] = {}

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": method, "url": url, **kwargs})
        if not self.scripted:
            raise AssertionError(f"unscripted {method} {url} (call {len(self.calls)})")
        item = self.scripted.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def no_sleeping(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record backoff sleeps instead of serving them. Returns the sleeps."""
    slept: list[float] = []
    monkeypatch.setattr("biokit._http.time.sleep", slept.append)
    return slept


def _client(
    *scripted: FakeResponse | Exception,
    cache_dir: Path | None = None,
    hosts: tuple[str, ...] = ("www.ebi.ac.uk",),
    rate_limits: dict[str, float] | None = None,
    max_retries: int = 5,
) -> tuple[HttpClient, FakeSession]:
    client = HttpClient(
        allowed_hosts=hosts,
        cache_dir=cache_dir,
        rate_limits=rate_limits,
        max_retries=max_retries,
    )
    session = FakeSession(*scripted)
    client._session = session  # type: ignore[assignment]  # test double
    return client, session


# --------------------------------------------------------------------------
# The happy path
# --------------------------------------------------------------------------


def test_a_successful_get_returns_the_parsed_json(no_sleeping: list[float]) -> None:
    """One request, no sleeping, the body parsed."""
    # Arrange
    client, session = _client(FakeResponse(text=json.dumps({"id": "CHEMBL25"})))

    # Act
    payload = client.get_json(URL, {"q": "aspirin"})

    # Assert
    assert payload == {"id": "CHEMBL25"}
    assert len(session.calls) == 1
    assert no_sleeping == []


def test_a_get_sends_the_parameters_headers_and_both_timeouts(
    no_sleeping: list[float],
) -> None:
    """Redirects must stay off: the allowlist is re-checked per hop by hand,
    and letting requests follow them would skip that check entirely."""
    # Arrange
    client, session = _client(FakeResponse())

    # Act
    client.get_json(URL, {"q": "x"}, timeout=5.0, headers={"Accept": "application/json"})

    # Assert
    call = session.calls[0]
    assert call["params"] == {"q": "x"}
    assert call["headers"] == {"Accept": "application/json"}
    assert call["timeout"] == (10.0, 5.0)
    assert call["allow_redirects"] is False


def test_get_text_returns_the_body_unparsed(no_sleeping: list[float]) -> None:
    """A FASTA record is not JSON and must not be run through a parser."""
    # Arrange
    client, _ = _client(FakeResponse(text=">sp|P69905\nMVLSPADK"))

    # Act / Assert
    assert client.get_text(URL) == ">sp|P69905\nMVLSPADK"


def test_post_text_posts_its_form_data(no_sleeping: list[float]) -> None:
    """NCBI's BLAST submission is a form POST; the body must arrive as data."""
    # Arrange
    client, session = _client(FakeResponse(text="RID=ABC123"))

    # Act
    body = client.post_text(URL, {"CMD": "Put", "QUERY": "MVLS"})

    # Assert
    assert body == "RID=ABC123"
    assert session.calls[0]["method"] == "POST"
    assert session.calls[0]["data"] == {"CMD": "Put", "QUERY": "MVLS"}
    assert session.calls[0]["params"] is None


def test_the_user_agent_names_the_client_and_no_user(tmp_path: Path) -> None:
    """Several of these APIs ask for a contact string. Sending the operator's
    address would leak a personal detail to four external services."""
    # Arrange / Act
    client = HttpClient(allowed_hosts=["www.ebi.ac.uk"], cache_dir=tmp_path)

    # Assert
    assert client._session.headers["User-Agent"] == USER_AGENT
    assert "@" not in USER_AGENT
    assert "biokit" in USER_AGENT


# --------------------------------------------------------------------------
# Caching
# --------------------------------------------------------------------------


def test_a_cached_json_response_is_served_without_a_second_request(
    tmp_path: Path, no_sleeping: list[float]
) -> None:
    """Re-running a task should not re-download the world."""
    # Arrange
    client, session = _client(FakeResponse(text='{"n": 1}'), cache_dir=tmp_path)

    # Act
    first = client.get_json(URL, cache_ttl=CACHE_FOREVER)
    second = client.get_json(URL, cache_ttl=CACHE_FOREVER)

    # Assert
    assert first == second == {"n": 1}
    assert len(session.calls) == 1


def test_a_cached_text_response_is_served_from_disk_as_text(
    tmp_path: Path, no_sleeping: list[float]
) -> None:
    """Text is stored raw, so the hit path has to run it back through the
    parser rather than returning the JSON-decoded form of it."""
    # Arrange
    client, session = _client(FakeResponse(text="PDB ATOM records"), cache_dir=tmp_path)

    # Act
    first = client.get_text(URL, cache_ttl=CACHE_FOREVER)
    second = client.get_text(URL, cache_ttl=CACHE_FOREVER)

    # Assert
    assert first == second == "PDB ATOM records"
    assert len(session.calls) == 1


def test_a_request_without_a_ttl_is_never_served_from_disk(
    tmp_path: Path, no_sleeping: list[float]
) -> None:
    """A cached poll of a running job would be replayed for the life of the
    entry, and the job would never be seen to finish."""
    # Arrange
    client, session = _client(
        FakeResponse(text='{"status": "RUNNING"}'),
        FakeResponse(text='{"status": "FINISHED"}'),
        cache_dir=tmp_path,
    )

    # Act
    first = client.get_json(URL)
    second = client.get_json(URL)

    # Assert
    assert first == {"status": "RUNNING"}
    assert second == {"status": "FINISHED"}
    assert len(session.calls) == 2


def test_a_post_is_never_cached_even_with_a_cache_directory(
    tmp_path: Path, no_sleeping: list[float]
) -> None:
    """A POST submits work; replaying its answer would hide a second job."""
    # Arrange
    client, session = _client(
        FakeResponse(text="RID=1"), FakeResponse(text="RID=2"), cache_dir=tmp_path
    )

    # Act
    assert client.post_text(URL, {"CMD": "Put"}) == "RID=1"
    assert client.post_text(URL, {"CMD": "Put"}) == "RID=2"

    # Assert
    assert len(session.calls) == 2


def test_a_payload_that_will_not_serialise_is_dropped_not_raised(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The cache is an optimisation. Failing to write one must never fail the
    request whose answer is already in hand."""
    # Arrange: a self-referential payload, which json refuses with ValueError.
    client = HttpClient(allowed_hosts=["www.ebi.ac.uk"], cache_dir=tmp_path)
    path = client._cache_path("GET", URL, None)
    assert path is not None
    circular: dict[str, Any] = {}
    circular["self"] = circular

    # Act
    with caplog.at_level("DEBUG", logger="biokit._http"):
        client._cache_write(path, circular)

    # Assert
    assert not path.exists()
    assert "Could not cache response" in caplog.text


def test_a_cache_directory_that_disappeared_does_not_fail_the_request(
    tmp_path: Path, no_sleeping: list[float]
) -> None:
    """A tmpdir reaper or a full disk must not turn a completed download into
    an exception the caller never asked about."""
    # Arrange
    cache = tmp_path / "cache"
    client, _session = _client(FakeResponse(text='{"n": 1}'), cache_dir=cache)
    for entry in cache.iterdir():
        entry.unlink()
    cache.rmdir()

    # Act
    payload = client.get_json(URL, cache_ttl=CACHE_FOREVER)

    # Assert
    assert payload == {"n": 1}


# --------------------------------------------------------------------------
# Retrying
# --------------------------------------------------------------------------


def test_a_dropped_connection_is_retried_and_the_second_attempt_is_kept(
    no_sleeping: list[float],
) -> None:
    """EBI and NCBI both drop connections for a URL that works seconds later."""
    # Arrange
    client, session = _client(
        requests.ConnectionError("connection reset"),
        FakeResponse(text='{"ok": true}'),
    )

    # Act
    payload = client.get_json(URL)

    # Assert
    assert payload == {"ok": True}
    assert len(session.calls) == 2
    assert len(no_sleeping) == 1, "it must back off between the two attempts"


@pytest.mark.parametrize("status", sorted(RETRYABLE_STATUS))
def test_every_retryable_status_is_retried_rather_than_raised(
    status: int, no_sleeping: list[float]
) -> None:
    """429 and the 5xx family are what these services answer under load."""
    # Arrange
    client, session = _client(FakeResponse(status_code=status, text="busy"), FakeResponse())

    # Act
    client.get_json(URL)

    # Assert
    assert len(session.calls) == 2


def test_a_retry_after_header_is_honoured_instead_of_the_backoff(
    no_sleeping: list[float],
) -> None:
    """NCBI answers 429 with the interval it wants; ignoring it earns a ban."""
    # Arrange
    client, _ = _client(FakeResponse(status_code=429, headers={"Retry-After": "3"}), FakeResponse())

    # Act
    client.get_json(URL)

    # Assert
    assert no_sleeping == [3.0]


def test_a_backoff_without_a_retry_after_stays_under_the_cap(
    no_sleeping: list[float],
) -> None:
    """The jitter multiplies the base, so the cap is what keeps one slow
    service from eating the whole time budget in a single sleep."""
    # Arrange: eight 503s with nothing left to serve afterwards.
    client, _ = _client(*[FakeResponse(status_code=503, text="busy")] * 8, max_retries=8)

    # Act
    with pytest.raises(HttpError):
        client.get_json(URL)

    # Assert
    assert no_sleeping
    assert max(no_sleeping) <= DEFAULT_BACKOFF_CAP * 1.5


def test_a_body_that_is_not_the_promised_json_is_retried(
    no_sleeping: list[float],
) -> None:
    """EBI serves an HTML error page with a 200 when it is overloaded.
    Raising on it would report a parse bug instead of a transient outage."""
    # Arrange
    client, session = _client(
        FakeResponse(text="<html>Service Unavailable</html>"),
        FakeResponse(text='{"recovered": true}'),
    )

    # Act
    payload = client.get_json(URL)

    # Assert
    assert payload == {"recovered": True}
    assert len(session.calls) == 2


def test_a_bad_request_fails_immediately_and_quotes_the_server(
    no_sleeping: list[float],
) -> None:
    """A malformed query will not fix itself, so retrying it four more times
    only wastes the time budget the next source needs."""
    # Arrange
    client, session = _client(FakeResponse(status_code=400, text="bad filter: molecule_chembl_id"))

    # Act / Assert
    with pytest.raises(HttpError) as error:
        client.get_json(URL)

    assert error.value.status == 400
    assert error.value.transient is False
    assert "bad filter: molecule_chembl_id" in str(error.value)
    assert len(session.calls) == 1
    assert no_sleeping == []


def test_a_very_long_error_body_is_truncated_before_it_reaches_the_agent(
    no_sleeping: list[float],
) -> None:
    """A 2MB HTML error page pasted into a transcript is how a run runs out
    of context without having computed anything."""
    # Arrange
    client, _ = _client(FakeResponse(status_code=404, text="x" * 5000))

    # Act / Assert
    with pytest.raises(HttpError) as error:
        client.get_json(URL)

    assert "x" * 300 in str(error.value)
    assert "x" * 301 not in str(error.value)


def test_giving_up_names_the_attempts_the_budget_and_the_last_failure(
    no_sleeping: list[float],
) -> None:
    """The message is the only diagnosis an agent gets for a dead source."""
    # Arrange
    client, session = _client(*[FakeResponse(status_code=503, text="busy")] * 3, max_retries=3)

    # Act / Assert
    with pytest.raises(HttpError) as error:
        client.get_json(URL, budget=120.0)

    message = str(error.value)
    assert "failed after 3 attempts" in message
    assert "within 120s" in message
    assert "503" in message
    assert error.value.status == 503
    assert error.value.transient is True
    assert len(session.calls) == 3


def test_a_server_side_failure_tells_the_agent_not_to_rewrite_the_query(
    no_sleeping: list[float],
) -> None:
    """Without this the agent reinterprets an outage as a bad query and burns
    its remaining steps rewriting a request that was already correct."""
    # Arrange
    client, _ = _client(requests.Timeout("read timed out"), max_retries=1)

    # Act / Assert
    with pytest.raises(HttpError) as error:
        client.get_json(URL)

    message = str(error.value)
    assert "Do not rewrite the query" in message
    assert "record the gap and move on" in message
    assert error.value.status is None


def test_the_time_budget_stops_the_retries_before_the_attempts_run_out(
    monkeypatch: pytest.MonkeyPatch, no_sleeping: list[float]
) -> None:
    """Five attempts against a dead host would otherwise block a run for
    minutes past the deadline its caller promised."""
    # Arrange: a clock that jumps a minute per reading.
    ticks = iter([0.0, 10.0, 70.0, 130.0, 190.0, 250.0, 310.0])
    monkeypatch.setattr("biokit._http.time.monotonic", lambda: next(ticks))
    client, session = _client(*[FakeResponse(status_code=503)] * 5, max_retries=5)

    # Act / Assert
    with pytest.raises(HttpError, match="failed after 5 attempts"):
        client.get_json(URL, budget=60.0)

    assert len(session.calls) == 1, "the second attempt is already past the deadline"


def test_a_budget_already_spent_issues_no_request_at_all(
    monkeypatch: pytest.MonkeyPatch, no_sleeping: list[float]
) -> None:
    """A caller that has run out of time gets an error, not a request."""
    # Arrange
    monkeypatch.setattr("biokit._http.time.monotonic", lambda: 1000.0)
    client, session = _client()

    # Act / Assert
    with pytest.raises(HttpError, match="failed after 5 attempts"):
        client.get_json(URL, budget=0.0)

    assert session.calls == []


# --------------------------------------------------------------------------
# Redirects
# --------------------------------------------------------------------------


def test_a_redirect_is_followed_to_the_location_the_server_gave(
    no_sleeping: list[float],
) -> None:
    """These APIs redirect /entry to /entry/ routinely."""
    # Arrange
    client, session = _client(
        FakeResponse(status_code=302, headers={"Location": "/moved"}, redirect=True),
        FakeResponse(text='{"arrived": true}'),
    )

    # Act
    payload = client.get_json(URL)

    # Assert
    assert payload == {"arrived": True}
    assert session.calls[1]["url"] == "https://www.ebi.ac.uk/moved"


def test_a_permanent_redirect_is_followed_too(no_sleeping: list[float]) -> None:
    """308 sets is_permanent_redirect rather than is_redirect."""
    # Arrange
    client, session = _client(
        FakeResponse(status_code=308, headers={"Location": "/elsewhere"}, permanent=True),
        FakeResponse(text="{}"),
    )

    # Act
    client.get_json(URL)

    # Assert
    assert session.calls[1]["url"] == "https://www.ebi.ac.uk/elsewhere"


def test_a_redirect_off_the_allowlist_is_refused_rather_than_followed(
    no_sleeping: list[float],
) -> None:
    """The allowlist is the whole of the egress policy. A client that checked
    only the first URL could be walked anywhere by a compromised service."""
    # Arrange
    client, session = _client(
        FakeResponse(
            status_code=302, headers={"Location": "https://evil.example.com/x"}, redirect=True
        )
    )

    # Act / Assert
    with pytest.raises(HttpError, match=re.escape("Refusing 'https://evil.example.com/x'")):
        client.get_json(URL)

    assert len(session.calls) == 1


def test_a_redirect_to_plain_http_is_refused(no_sleeping: list[float]) -> None:
    """A downgrade to http on an allowed host is still a downgrade."""
    # Arrange
    client, _ = _client(
        FakeResponse(status_code=302, headers={"Location": "http://www.ebi.ac.uk/x"}, redirect=True)
    )

    # Act / Assert
    with pytest.raises(HttpError, match="only calls HTTPS"):
        client.get_json(URL)


def test_a_redirect_drops_the_original_query_parameters(no_sleeping: list[float]) -> None:
    """The Location already carries whatever the server wants; re-appending
    the old params would duplicate or contradict them."""
    # Arrange
    client, session = _client(
        FakeResponse(status_code=302, headers={"Location": "/moved?page=2"}, redirect=True),
        FakeResponse(text="{}"),
    )

    # Act
    client.get_json(URL, {"page": "1"})

    # Assert
    assert session.calls[0]["params"] == {"page": "1"}
    assert session.calls[1]["params"] is None


def test_a_redirect_chain_cannot_outlive_the_retry_budget(
    no_sleeping: list[float],
) -> None:
    """A server redirecting to itself would otherwise loop forever."""
    # Arrange
    loop = FakeResponse(status_code=302, headers={"Location": URL}, redirect=True)
    client, session = _client(*[loop] * 3, max_retries=3)

    # Act / Assert
    with pytest.raises(HttpError, match="failed after 3 attempts"):
        client.get_json(URL)

    assert len(session.calls) == 3


# --------------------------------------------------------------------------
# Per-host rate limiting
# --------------------------------------------------------------------------


def test_a_limiter_waits_out_the_remainder_of_its_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NCBI bans a client that exceeds three requests a second."""
    # Arrange: two calls 0.1s apart against a 0.4s minimum interval.
    slept: list[float] = []
    now = [100.0]
    monkeypatch.setattr("biokit._http.time.sleep", slept.append)
    monkeypatch.setattr("biokit._http.time.monotonic", lambda: now[0])
    limiter = _HostLimiter(min_interval=0.4)

    # Act
    limiter.wait()
    now[0] = 100.1
    limiter.wait()

    # Assert
    assert slept == [pytest.approx(0.3)]


def test_a_limiter_does_not_wait_when_the_interval_has_already_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sleeping anyway would halve the throughput of every unthrottled read."""
    # Arrange
    slept: list[float] = []
    now = [100.0]
    monkeypatch.setattr("biokit._http.time.sleep", slept.append)
    monkeypatch.setattr("biokit._http.time.monotonic", lambda: now[0])
    limiter = _HostLimiter(min_interval=0.4)

    # Act
    limiter.wait()
    now[0] = 101.0
    limiter.wait()

    # Assert
    assert slept == []


def test_a_rate_limited_host_is_throttled_on_every_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The limit has to apply to the request loop, not only to the helper."""
    # Arrange
    waited: list[str] = []
    client, _ = _client(
        FakeResponse(text="{}"),
        FakeResponse(text="{}"),
        rate_limits={"www.ebi.ac.uk": 0.4},
    )
    monkeypatch.setattr(client._limiters["www.ebi.ac.uk"], "wait", lambda: waited.append("ebi"))

    # Act
    client.get_json(URL)
    client.get_json(URL)

    # Assert
    assert waited == ["ebi", "ebi"]


def test_a_host_with_no_declared_limit_is_not_throttled(
    monkeypatch: pytest.MonkeyPatch, no_sleeping: list[float]
) -> None:
    """Only the services that ask for spacing should pay for it."""
    # Arrange
    client, session = _client(FakeResponse(text="{}"), rate_limits={"other.example.org": 5.0})

    # Act
    client.get_json(URL)

    # Assert
    assert len(session.calls) == 1
    assert no_sleeping == []


def test_a_redirect_across_hosts_adopts_the_new_hosts_limiter(
    no_sleeping: list[float],
) -> None:
    """A redirect from an unthrottled host to a throttled one must not escape
    the throttle -- that is how a client gets a service-wide ban."""
    # Arrange
    waited: list[str] = []
    client, _ = _client(
        FakeResponse(
            status_code=302,
            headers={"Location": "https://eutils.ncbi.nlm.nih.gov/entry"},
            redirect=True,
        ),
        FakeResponse(text="{}"),
        hosts=("www.ebi.ac.uk", "eutils.ncbi.nlm.nih.gov"),
        rate_limits={"eutils.ncbi.nlm.nih.gov": 0.4},
    )
    client._limiters["eutils.ncbi.nlm.nih.gov"].wait = lambda: waited.append("ncbi")  # type: ignore[method-assign]  # test double

    # Act
    client.get_json(URL)

    # Assert
    assert waited == ["ncbi"]


# --------------------------------------------------------------------------
# JSON POST & idempotency
# --------------------------------------------------------------------------


def test_post_json_sends_payload_and_never_caches(tmp_path: Path, no_sleeping: list[float]) -> None:
    """post_json must transmit JSON body + headers, parse JSON, and bypass disk cache."""
    # Arrange
    client, session = _client(
        FakeResponse(text=json.dumps({"columns": ["id"], "rows": [{"id": "uniprot:P00519"}]})),
        FakeResponse(text="null"),
        cache_dir=tmp_path,
    )
    payload = {"query": "MATCH (n) RETURN n.id", "limit": 1}

    # Act
    first = client.post_json(
        URL,
        payload,
        headers={"Authorization": "Bearer secret", "Accept": "application/json"},
    )
    second = client.post_json(URL, payload)

    # Assert
    assert first == {"columns": ["id"], "rows": [{"id": "uniprot:P00519"}]}
    assert second is None
    assert len(session.calls) == 2
    assert session.calls[0]["method"] == "POST"
    assert session.calls[0]["json"] == payload
    assert session.calls[0]["data"] is None
    assert session.calls[0]["params"] is None
    assert session.calls[0]["headers"] == {
        "Authorization": "Bearer secret",
        "Accept": "application/json",
    }
    assert list(tmp_path.iterdir()) == []
    assert no_sleeping == []


@pytest.mark.parametrize(
    ("scripted", "expected_status", "match"),
    [
        (FakeResponse(status_code=429, text="rate limited"), 429, "429 from"),
        (FakeResponse(status_code=503, text="busy"), 503, "503 from"),
        (requests.ConnectionError("reset"), None, f"POST {URL} failed: reset"),
        (FakeResponse(status_code=200, text="<html>oops</html>"), None, "Unparseable body from"),
    ],
)
def test_non_idempotent_post_json_does_not_retry(
    scripted: FakeResponse | Exception,
    expected_status: int | None,
    match: str,
    no_sleeping: list[float],
) -> None:
    """Default post_json(idempotent=False) must fail on the first transient failure."""
    # Arrange
    client, session = _client(scripted, FakeResponse(text='{"ok": true}'))

    # Act / Assert
    with pytest.raises(HttpError, match=re.escape(match)) as exc_info:
        client.post_json(URL, {"k": "v"})

    assert exc_info.value.transient is True
    assert exc_info.value.status == expected_status
    assert len(session.calls) == 1
    assert no_sleeping == []


def test_idempotent_post_json_retries_transient_failures_and_succeeds(
    no_sleeping: list[float],
) -> None:
    """Read-only JSON POSTs (idempotent=True) retry 429, 5xx, timeouts, and bad JSON."""
    # Arrange
    client, session = _client(
        FakeResponse(status_code=429, headers={"Retry-After": "2"}),
        FakeResponse(status_code=503),
        requests.Timeout("read timed out"),
        FakeResponse(status_code=200, text="<html>gateway</html>"),
        FakeResponse(status_code=200, text=json.dumps({"rows": [1, 2]})),
    )

    # Act
    result = client.post_json(URL, {"query": "RETURN 1"}, idempotent=True)

    # Assert
    assert result == {"rows": [1, 2]}
    assert len(session.calls) == 5
    assert no_sleeping[0] == 2.0


@pytest.mark.parametrize("status_code", [400, 401, 403])
def test_idempotent_post_json_fails_fast_on_client_errors(
    status_code: int, no_sleeping: list[float]
) -> None:
    """4xx errors are caller errors and must never be retried even when idempotent=True."""
    # Arrange
    client, session = _client(
        FakeResponse(status_code=status_code, text="bad request"),
        FakeResponse(text='{"ok": true}'),
    )

    # Act / Assert
    with pytest.raises(HttpError, match=f"{status_code} from") as exc_info:
        client.post_json(URL, {"query": "BAD"}, idempotent=True)

    assert exc_info.value.status == status_code
    assert exc_info.value.transient is False
    assert len(session.calls) == 1
    assert no_sleeping == []


# --------------------------------------------------------------------------
# Redirect hardening (POST rewrite & cross-host credential stripping)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("status_code", [301, 302, 303])
def test_post_json_redirect_301_302_303_rewrites_to_get_and_drops_body(
    status_code: int, no_sleeping: list[float]
) -> None:
    """RFC 9110: 301/302/303 after POST converts to GET without body or body headers."""
    # Arrange
    target = "https://www.ebi.ac.uk/final"
    caller_headers = {
        "Authorization": "Bearer tok",
        "Content-Type": "application/json",
        "Content-Length": "16",
        "Accept": "application/json",
    }
    client, session = _client(
        FakeResponse(status_code=status_code, headers={"Location": target}, redirect=True),
        FakeResponse(text=json.dumps({"ok": True})),
    )

    # Act
    result = client.post_json(URL, {"x": 1}, headers=caller_headers)

    # Assert
    assert result == {"ok": True}
    assert len(session.calls) == 2
    assert session.calls[1]["method"] == "GET"
    assert session.calls[1]["url"] == target
    assert session.calls[1]["json"] is None
    assert session.calls[1]["data"] is None
    assert session.calls[1]["headers"] == {
        "Authorization": "Bearer tok",
        "Accept": "application/json",
    }
    # Caller's original dict must not be mutated.
    assert "Content-Type" in caller_headers
    assert no_sleeping == []


def test_post_text_redirect_302_rewrites_to_get_and_drops_form_data(
    no_sleeping: list[float],
) -> None:
    """Form POSTs must also drop data on 302 redirects."""
    # Arrange
    client, session = _client(
        FakeResponse(status_code=302, headers={"Location": "/done"}, redirect=True),
        FakeResponse(text="ok"),
    )

    # Act
    body = client.post_text(URL, data={"a": "1"}, headers={"content-type": "text/plain"})

    # Assert
    assert body == "ok"
    assert session.calls[1]["method"] == "GET"
    assert session.calls[1]["data"] is None
    assert "content-type" not in session.calls[1]["headers"]


@pytest.mark.parametrize("status_code", [307, 308])
def test_post_json_redirect_307_308_preserves_method_and_payload(
    status_code: int, no_sleeping: list[float]
) -> None:
    """307/308 redirects must keep POST method, JSON body, and Content-Type."""
    # Arrange
    target = "https://www.ebi.ac.uk/v2/cypher"
    payload = {"query": "RETURN 1"}
    client, session = _client(
        FakeResponse(
            status_code=status_code,
            headers={"Location": target},
            redirect=(status_code == 307),
            permanent=(status_code == 308),
        ),
        FakeResponse(text=json.dumps({"rows": [1]})),
    )

    # Act
    result = client.post_json(
        URL,
        payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer tok"},
    )

    # Assert
    assert result == {"rows": [1]}
    assert session.calls[1]["method"] == "POST"
    assert session.calls[1]["url"] == target
    assert session.calls[1]["json"] == payload
    assert session.calls[1]["headers"] == {
        "Content-Type": "application/json",
        "Authorization": "Bearer tok",
    }


def test_cross_host_redirect_strips_sensitive_headers_but_keeps_safe_ones(
    no_sleeping: list[float],
) -> None:
    """Credentials must never follow a redirect onto a different host, even if allowed."""
    # Arrange
    target = "https://eutils.ncbi.nlm.nih.gov/entry"
    client, session = _client(
        FakeResponse(status_code=302, headers={"Location": target}, redirect=True),
        FakeResponse(text=json.dumps({"ok": True})),
        hosts=("www.ebi.ac.uk", "eutils.ncbi.nlm.nih.gov"),
    )

    # Act
    result = client.get_json(
        URL,
        headers={
            "authorization": "Bearer secret",
            "Cookie": "sid=123",
            "Proxy-Authorization": "Basic abc",
            "Accept": "application/json",
        },
    )

    # Assert
    assert result == {"ok": True}
    assert session.calls[1]["url"] == target
    assert session.calls[1]["headers"] == {"Accept": "application/json"}


def test_redirect_to_disallowed_host_is_refused_before_second_request(
    no_sleeping: list[float],
) -> None:
    """A redirect to an unapproved host must fail immediately without leaking headers."""
    # Arrange
    client, session = _client(
        FakeResponse(
            status_code=302,
            headers={"Location": "https://evil.example.com/steal"},
            redirect=True,
        ),
    )

    # Act / Assert
    with pytest.raises(HttpError, match="Refusing"):
        client.post_json(URL, {"q": 1}, headers={"Authorization": "Bearer secret"})

    assert len(session.calls) == 1


# --------------------------------------------------------------------------
# Retry-After parsing (numeric & HTTP-date)
# --------------------------------------------------------------------------


def test_retry_after_http_date_sleeps_exact_remaining_seconds(
    monkeypatch: pytest.MonkeyPatch, no_sleeping: list[float]
) -> None:
    """HTTP-date Retry-After headers must be parsed against UTC wall clock."""

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return datetime(2026, 12, 26, 15, 0, 0, tzinfo=tz or UTC)

    # Arrange
    monkeypatch.setattr("biokit._http.datetime", _FrozenDateTime)
    client, _ = _client(
        FakeResponse(
            status_code=429,
            headers={"Retry-After": "Sat, 26 Dec 2026 15:00:10 GMT"},
        ),
        FakeResponse(text='{"ok": true}'),
    )

    # Act
    result = client.get_json(URL)

    # Assert
    assert result == {"ok": True}
    assert no_sleeping == [pytest.approx(10.0)]


def test_parse_retry_after_handles_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blank, past, naive, negative, non-finite, and invalid headers behave safely."""

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return datetime(2026, 12, 26, 15, 0, 0, tzinfo=tz or UTC)

    monkeypatch.setattr("biokit._http.datetime", _FrozenDateTime)

    assert _parse_retry_after(None) is None
    assert _parse_retry_after("   ") is None
    assert _parse_retry_after("3.5") == pytest.approx(3.5)
    assert _parse_retry_after("-4") == 0.0
    assert _parse_retry_after("nan") is None
    assert _parse_retry_after("inf") is None
    assert _parse_retry_after("not-a-date") is None
    # Past HTTP-date clamps to 0.0 rather than falling back.
    assert _parse_retry_after("Sat, 26 Dec 2026 14:59:50 GMT") == 0.0
    # Naive HTTP-date (e.g. -0000) is interpreted as UTC.
    assert _parse_retry_after("Sat, 26 Dec 2026 15:00:05 -0000") == pytest.approx(5.0)
