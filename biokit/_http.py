"""Shared HTTP core for every data source biokit talks to.

One client, used by every module under ``biokit.data``. The three copies this
replaces (``bioagents/tools``, ``bioagents/tools/custom_tools`` and
``bioagents/workflows/drug_discovery``) drifted apart, and retry fixes landed in
only one of them.

Four properties, each answering something the benchmark actually broke on:

**A hard pagination cap, reported honestly.** One benchmark task issued 1,925
ChEMBL requests walking the entire activity table, appended every response to
the agent transcript verbatim, and died asking a 1M-token model for 10.5M
tokens. Another spent its whole budget pulling 16,000 records for a task that
needed 100 molecules. :class:`Page` therefore carries ``truncated`` and
``total``, so a capped read tells the caller to narrow the query instead of
silently looking complete.

**Retries that honour Retry-After.** EBI and NCBI both answer 5xx or 429
intermittently for the same URL that succeeds seconds later.

**An on-disk response cache.** Re-running a task should not re-download the
world; it also makes benchmark re-runs cheap and more deterministic.

**An HTTPS host allowlist re-checked on every redirect**, carried over from the
previous ``http_client`` because it was the tightest code in that tree.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import requests

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping

logger = logging.getLogger(__name__)

DEFAULT_CONNECT_TIMEOUT = 10.0
DEFAULT_READ_TIMEOUT = 60.0
DEFAULT_MAX_RETRIES = 5
DEFAULT_BACKOFF_BASE = 1.5
DEFAULT_BACKOFF_CAP = 30.0
DEFAULT_TIME_BUDGET = 180.0

#: Default ceiling on records returned by one paginated read. Deliberately small
#: enough that hitting it is a signal to narrow the query, not a nuisance.
DEFAULT_MAX_RECORDS = 1000

#: Default ceiling on requests issued by one paginated read.
DEFAULT_MAX_PAGES = 20

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

_REDIRECT_DROP_BODY_STATUS = frozenset({301, 302, 303})
_SENSITIVE_HEADERS = frozenset({"authorization", "cookie", "proxy-authorization"})
_BODY_HEADERS = frozenset({"content-type", "content-length"})
_RETRY_SENTINEL = object()

#: Pass as ``cache_ttl`` for a response that never goes stale, such as a PDB
#: file for a released structure. ``cache_ttl=None`` means *do not cache* —
#: the safe default, because a cached poll of a running job would be replayed
#: for the life of the entry and the job would never be seen to finish.
CACHE_FOREVER = float("inf")

USER_AGENT = "biokit/1.0 (computational biology agent; +https://github.com/HUBioDataLab)"


class HttpError(RuntimeError):
    """A request failed. ``transient`` says whether retrying could help."""

    def __init__(self, message: str, *, status: int | None = None, transient: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.transient = transient


@dataclass(frozen=True)
class Page:
    """Result of a paginated read.

    Attributes:
        records: The records actually fetched.
        total: Total matching records the server reports, when it reports one.
        truncated: True when a cap stopped the read before the end of the result
            set. A caller seeing this should narrow its query rather than loop.
        pages_fetched: Number of requests issued.
        cap_reason: Which cap stopped the read, for the message shown to an agent.
    """

    records: list[Any]
    total: int | None = None
    truncated: bool = False
    pages_fetched: int = 0
    cap_reason: str | None = None

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.records)

    def summary(self) -> str:
        """A one-line description suitable for putting in front of a model."""
        total = "unknown" if self.total is None else f"{self.total:,}"
        head = f"{len(self.records):,} records (of {total} matching)"
        if not self.truncated:
            return head
        return (
            f"{head} — TRUNCATED at {self.cap_reason}. "
            "Narrow the query (add filters) rather than paginating further."
        )


@dataclass
class _HostLimiter:
    """Minimum spacing between requests to one host."""

    min_interval: float
    _last: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def wait(self) -> None:
        with self._lock:
            delay = self._last + self.min_interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._last = time.monotonic()


@dataclass
class _RequestState:
    """Mutable per-attempt request state updated across redirect hops."""

    method: str
    url: str
    host: str
    params: Mapping[str, Any] | None
    data: Mapping[str, Any] | None
    json_body: Any
    headers: dict[str, str]


def _strip_headers(headers: Mapping[str, str], drop: frozenset[str]) -> dict[str, str]:
    """Return a copy of *headers* omitting keys in *drop* (case-insensitive)."""
    return {key: value for key, value in headers.items() if key.lower() not in drop}


def _parse_retry_after(retry_after: str | None) -> float | None:
    """Parse an HTTP Retry-After header as delay seconds (numeric or HTTP-date)."""
    raw = (retry_after or "").strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        pass
    else:
        return max(0.0, seconds) if math.isfinite(seconds) else None
    try:
        target = parsedate_to_datetime(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if target.tzinfo is None:
        target = target.replace(tzinfo=UTC)
    return max(0.0, (target - datetime.now(tz=UTC)).total_seconds())


class HttpClient:
    """HTTPS client for a fixed set of public scientific APIs."""

    def __init__(
        self,
        *,
        allowed_hosts: Iterable[str],
        cache_dir: Path | str | None = None,
        rate_limits: Mapping[str, float] | None = None,
        user_agent: str = USER_AGENT,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        """
        Args:
            allowed_hosts: Hostnames this client may contact, redirects included.
            cache_dir: Where to cache successful JSON/text responses. ``None``
                disables caching.
            rate_limits: Minimum seconds between requests, per hostname.
            user_agent: Sent on every request. Several of these APIs ask for a
                contact string; a generic client name is used deliberately so no
                user detail leaves the machine.
            max_retries: Attempts per request before giving up.
        """
        self.allowed_hosts = frozenset(allowed_hosts)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.max_retries = max_retries
        self._session = requests.Session()
        self._session.headers["User-Agent"] = user_agent
        self._limiters = {
            host: _HostLimiter(interval) for host, interval in (rate_limits or {}).items()
        }
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -- policy ---------------------------------------------------------

    def _check_url(self, url: str) -> str:
        parsed = urllib.parse.urlsplit(url)
        if (
            parsed.scheme != "https"
            or parsed.hostname not in self.allowed_hosts
            or parsed.port not in (None, 443)
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise HttpError(
                f"Refusing {url!r}: biokit only calls HTTPS on allowed hosts "
                f"({', '.join(sorted(self.allowed_hosts))})"
            )
        return parsed.hostname or ""

    # -- cache ----------------------------------------------------------

    def _cache_path(self, method: str, url: str, params: Mapping[str, Any] | None) -> Path | None:
        if self.cache_dir is None:
            return None
        key = json.dumps(
            [method, url, sorted((params or {}).items(), key=str)], sort_keys=True, default=str
        )
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _cache_read(self, path: Path | None, ttl: float | None) -> Any | None:
        """Read a cached payload. ``ttl=None`` never hits: caching is opt-in."""
        if path is None or ttl is None or not path.exists():
            return None
        if (time.time() - path.stat().st_mtime) > ttl:
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _cache_write(self, path: Path | None, payload: Any) -> None:
        if path is None:
            return
        try:
            path.write_text(json.dumps(payload, default=str), encoding="utf-8")
        except (OSError, TypeError, ValueError):
            logger.debug("Could not cache response at %s", path)

    # -- requests -------------------------------------------------------

    def get_json(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float = DEFAULT_READ_TIMEOUT,
        budget: float = DEFAULT_TIME_BUDGET,
        cache_ttl: float | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        """GET *url* and parse the body as JSON, with retries and caching."""
        return self._request(
            "GET",
            url,
            params=params,
            timeout=timeout,
            budget=budget,
            cache_ttl=cache_ttl,
            headers=headers,
            parse=json.loads,
        )

    def get_text(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float = DEFAULT_READ_TIMEOUT,
        budget: float = DEFAULT_TIME_BUDGET,
        cache_ttl: float | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> str:
        """GET *url* and return the body as text, with retries and caching."""
        return str(
            self._request(
                "GET",
                url,
                params=params,
                timeout=timeout,
                budget=budget,
                cache_ttl=cache_ttl,
                headers=headers,
                parse=lambda body: body,
            )
        )

    def post_text(
        self,
        url: str,
        data: Mapping[str, Any] | None = None,
        *,
        timeout: float = DEFAULT_READ_TIMEOUT,
        budget: float = DEFAULT_TIME_BUDGET,
        headers: Mapping[str, str] | None = None,
    ) -> str:
        """POST form *data* and return the body as text. Never cached."""
        return str(
            self._request(
                "POST",
                url,
                data=data,
                timeout=timeout,
                budget=budget,
                cache_ttl=None,
                headers=headers,
                parse=lambda body: body,
            )
        )

    def post_json(
        self,
        url: str,
        json_body: Any = None,
        *,
        timeout: float = DEFAULT_READ_TIMEOUT,
        budget: float = DEFAULT_TIME_BUDGET,
        headers: Mapping[str, str] | None = None,
        idempotent: bool = False,
    ) -> Any:
        """POST JSON *json_body* and parse the response as JSON. Never cached.

        Retries on transport errors and retryable HTTP status codes only when
        *idempotent* is true (for example, read-only query endpoints).
        """
        return self._request(
            "POST",
            url,
            json_body=json_body,
            timeout=timeout,
            budget=budget,
            cache_ttl=None,
            headers=headers,
            parse=json.loads,
            retry_on_error=idempotent,
        )

    def _follow_redirect(self, state: _RequestState, status_code: int, target: str) -> None:
        """Resolve a redirect in place, guarding hosts, credentials and POST rewrites."""
        next_url = urllib.parse.urljoin(state.url, target)
        new_host = self._check_url(next_url)
        if new_host != state.host:
            state.headers = _strip_headers(state.headers, _SENSITIVE_HEADERS)
        if (status_code in _REDIRECT_DROP_BODY_STATUS and state.method == "POST") or (
            status_code == 303 and state.method not in ("GET", "HEAD")
        ):
            state.method = "GET"
            state.data = None
            state.json_body = None
            state.headers = _strip_headers(state.headers, _BODY_HEADERS)
        state.url = next_url
        state.host = new_host
        state.params = None

    def _interpret_response(
        self,
        response: requests.Response,
        url: str,
        parse: Callable[[str], Any],
        *,
        retry_on_error: bool,
    ) -> tuple[Any, HttpError | None]:
        """Parse a non-redirect response, returning ``(_RETRY_SENTINEL, err)`` to retry."""
        if response.status_code in RETRYABLE_STATUS:
            err = HttpError(
                f"{response.status_code} from {url}",
                status=response.status_code,
                transient=True,
            )
            if not retry_on_error:
                raise err
            return _RETRY_SENTINEL, err

        if not response.ok:
            # A malformed query will not fix itself; fail fast and say why.
            raise HttpError(
                f"{response.status_code} from {url}: {response.text[:300]}",
                status=response.status_code,
            )

        try:
            return parse(response.text), None
        except ValueError as exc:
            # An HTML error page where JSON was promised is transient at EBI.
            err = HttpError(f"Unparseable body from {url}: {exc}", transient=True)
            if not retry_on_error:
                raise err from exc
            return _RETRY_SENTINEL, err

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        json_body: Any = None,
        timeout: float,
        budget: float,
        cache_ttl: float | None,
        headers: Mapping[str, str] | None,
        parse: Callable[[str], Any],
        retry_on_error: bool = True,
    ) -> Any:
        host = self._check_url(url)

        # Caching is opt-in per request. Without a TTL nothing is stored, so a
        # status poll cannot be answered from disk after the job has moved on.
        cache_path = (
            self._cache_path(method, url, params)
            if method == "GET" and cache_ttl is not None
            else None
        )
        cached = self._cache_read(cache_path, cache_ttl)
        if cached is not None:
            logger.debug("cache hit %s %s", method, url)
            return parse(cached) if isinstance(cached, str) else cached

        state = _RequestState(
            method=method,
            url=url,
            host=host,
            params=params,
            data=data,
            json_body=json_body,
            headers=dict(headers or {}),
        )
        deadline = time.monotonic() + budget
        last: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            if time.monotonic() >= deadline:
                break
            limiter = self._limiters.get(state.host)
            if limiter is not None:
                limiter.wait()
            try:
                response = self._session.request(
                    state.method,
                    state.url,
                    params=state.params,
                    data=state.data,
                    json=state.json_body,
                    headers=dict(state.headers),
                    timeout=(DEFAULT_CONNECT_TIMEOUT, timeout),
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                if not retry_on_error:
                    raise HttpError(
                        f"{state.method} {state.url} failed: {exc}", transient=True
                    ) from exc
                last = exc
                self._sleep_before_retry(attempt, None, deadline)
                continue

            if response.is_redirect or response.is_permanent_redirect:
                self._follow_redirect(
                    state, response.status_code, response.headers.get("Location", "")
                )
                continue

            parsed, retry_error = self._interpret_response(
                response, state.url, parse, retry_on_error=retry_on_error
            )
            if retry_error is not None:
                last = retry_error
                retry_after = (
                    response.headers.get("Retry-After")
                    if response.status_code in RETRYABLE_STATUS
                    else None
                )
                self._sleep_before_retry(attempt, retry_after, deadline)
                continue

            self._cache_write(cache_path, parsed if not isinstance(parsed, str) else response.text)
            return parsed

        status = getattr(last, "status", None)
        hint = (
            " This is a server-side or network failure, not a bad query — the same "
            "request may succeed later. Do not rewrite the query; record the gap and "
            "move on, or try a different source."
            if status is None or status in RETRYABLE_STATUS
            else ""
        )
        raise HttpError(
            f"{state.method} {state.url} failed after {self.max_retries} attempts "
            f"within {budget:g}s: {last}.{hint}",
            status=status,
            transient=True,
        ) from last

    @staticmethod
    def _sleep_before_retry(attempt: int, retry_after: str | None, deadline: float) -> None:
        """Back off, preferring the server's own Retry-After when it sends one."""
        delay = _parse_retry_after(retry_after)
        if delay is None:
            delay = min(DEFAULT_BACKOFF_BASE**attempt, DEFAULT_BACKOFF_CAP)
            # Non-cryptographic retry jitter to avoid thundering herds.
            delay *= 0.5 + random.random()  # nosec B311
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(delay, remaining))

    # -- pagination -----------------------------------------------------

    def paginate(
        self,
        fetch_page: Callable[[int], tuple[list[Any], int | None, bool]],
        *,
        max_records: int = DEFAULT_MAX_RECORDS,
        max_pages: int = DEFAULT_MAX_PAGES,
    ) -> Page:
        """Collect pages under hard caps, reporting truncation honestly.

        Args:
            fetch_page: Called with a 0-based page index; returns
                ``(records, total, has_more)``.
            max_records: Stop once this many records are collected.
            max_pages: Stop after this many requests.

        Returns:
            A :class:`Page`. When ``truncated`` is set the caller must narrow its
            query; looping past the cap is exactly the failure this prevents.
        """
        if max_records <= 0 or max_pages <= 0:
            raise ValueError("max_records and max_pages must be positive")

        records: list[Any] = []
        total: int | None = None
        pages = 0
        cap_reason: str | None = None

        while pages < max_pages:
            page_records, page_total, has_more = fetch_page(pages)
            pages += 1
            if page_total is not None:
                total = page_total
            records.extend(page_records)

            if len(records) >= max_records:
                del records[max_records:]
                if has_more or (total is not None and total > len(records)):
                    cap_reason = f"max_records={max_records}"
                break
            if not has_more:
                break
        else:
            cap_reason = f"max_pages={max_pages}"

        return Page(
            records=records,
            total=total,
            truncated=cap_reason is not None,
            pages_fetched=pages,
            cap_reason=cap_reason,
        )
