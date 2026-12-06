"""
Garmin Personal API client
==========================
Thin wrapper around Garmin's official Personal API
(https://personal.connectapi.garmin.com).

Auth flow:
  1. POST the long-lived personal API key (env ``GARMIN_TOKEN``, ``GCDC_...``)
     to the token service -> short-lived JWT (plain-text body).
  2. Call data endpoints with ``Authorization: Bearer <jwt>``.
The JWT is cached in memory and re-exchanged once on a 401.

Secrets are never logged.
"""
from __future__ import annotations

import logging
import os
import time
from datetime import date, timedelta
from typing import Any, Iterator, Optional, Tuple

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

log = logging.getLogger("garmin_personal_api")

BASE_URL = "https://personal.connectapi.garmin.com"
TOKEN_PATH = "/personalapitoken-service/personal-api/personal-api-key/token"
MAX_RANGE_DAYS = 28
AUTH_RETRY_WAITS = (5, 20, 60)  # seconds between token-exchange attempts on 429 / 5xx / network errors


class GarminAPIError(Exception):
    """Generic API failure (non-retryable status or retries exhausted)."""

    def __init__(self, message: str, status: Optional[int] = None, path: str = ""):
        super().__init__(message)
        self.status = status
        self.path = path


class GarminAuthError(GarminAPIError):
    """Missing / rejected API key."""


class GarminNotAvailable(GarminAPIError):
    """Endpoint is not exposed by the Personal API (404)."""


class _Retryable(GarminAPIError):
    """429 / 5xx / network error: retried with backoff."""


def date_chunks(start: date, end: date, max_days: int = MAX_RANGE_DAYS) -> Iterator[Tuple[date, date]]:
    """Yield inclusive (chunk_start, chunk_end) windows of at most ``max_days`` days."""
    cur = start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=max_days - 1), end)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


class GarminPersonalAPI:
    def __init__(
        self,
        api_key: Optional[str] = None,
        throttle: float = 0.3,
        timeout: float = 30.0,
        session: Optional[requests.Session] = None,
        base_url: str = BASE_URL,
    ):
        self.api_key = api_key or os.getenv("GARMIN_TOKEN")
        if not self.api_key:
            raise GarminAuthError(
                "GARMIN_TOKEN is not set. Create a Personal API key in Garmin Connect "
                "(Settings -> Personal API) and put it in .env as GARMIN_TOKEN=GCDC_..."
            )
        self.throttle = throttle
        self.timeout = timeout
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()
        self._jwt: Optional[str] = None
        self._last_call = 0.0

    # ── auth ──────────────────────────────────────────────────
    def authenticate(self) -> None:
        """Exchange the API key for a JWT (cached in memory). A network error, 429 or 5xx is retried after
        AUTH_RETRY_WAITS seconds (Garmin answered 504 for the 06:30 sync once; the next hour was fine)."""
        resp = None
        for attempt, wait in enumerate((0, *AUTH_RETRY_WAITS)):
            if wait:
                log.warning("Garmin token exchange failed (%s); retrying in %ss",
                            resp.status_code if resp is not None else "network error", wait)
                time.sleep(wait)
            try:
                resp = self.session.post(
                    self.base_url + TOKEN_PATH,
                    headers={"Authorization": f"ApiKey {self.api_key}"},
                    timeout=self.timeout,
                )
            except requests.RequestException as e:
                if attempt == len(AUTH_RETRY_WAITS):
                    raise GarminAPIError(f"Token exchange failed: {type(e).__name__}") from e
                resp = None
                continue
            if resp.status_code != 429 and resp.status_code < 500:
                break
        if resp.status_code in (401, 403):
            raise GarminAuthError(
                f"Garmin rejected the API key (HTTP {resp.status_code}). The key may be expired - "
                "regenerate it in Garmin Connect -> Settings -> Personal API.",
                status=resp.status_code,
            )
        if resp.status_code != 200:
            raise GarminAPIError(f"Token exchange failed (HTTP {resp.status_code})", status=resp.status_code)
        jwt = resp.text.strip().strip('"').strip()
        if not jwt:
            raise GarminAuthError("Token exchange returned an empty token.")
        self._jwt = jwt

    # ── requests ──────────────────────────────────────────────
    def _throttle(self) -> None:
        wait = self.throttle - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        retry=retry_if_exception_type(_Retryable),
        reraise=True,
    )
    def _request(self, path: str, params: Optional[dict], accept: str = "application/json") -> requests.Response:
        self._throttle()
        try:
            resp = self.session.get(
                self.base_url + path,
                params=params,
                headers={"Authorization": f"Bearer {self._jwt}", "Accept": accept},
                timeout=self.timeout,
            )
        except requests.RequestException as e:
            raise _Retryable(f"Network error on {path}: {type(e).__name__}", path=path) from e
        if resp.status_code == 429 or resp.status_code >= 500:
            raise _Retryable(f"HTTP {resp.status_code} on {path}", status=resp.status_code, path=path)
        return resp

    def get(self, path: str, **params: Any) -> Any:
        """GET ``path`` and return parsed JSON, or ``None`` for 204/empty bodies.

        Raises GarminNotAvailable on 404, GarminAuthError on persistent 401/403,
        GarminAPIError otherwise.
        """
        params = {k: v for k, v in params.items() if v is not None} or None
        if not self._jwt:
            self.authenticate()
        resp = self._request(path, params)
        if resp.status_code == 401:
            log.info("JWT rejected; re-exchanging API key once.")
            self.authenticate()
            resp = self._request(path, params)
        if resp.status_code in (401, 403):
            raise GarminAuthError(f"HTTP {resp.status_code} on {path}", status=resp.status_code, path=path)
        if resp.status_code == 404:
            raise GarminNotAvailable(f"HTTP 404 on {path}", status=404, path=path)
        if resp.status_code == 204 or not resp.content:
            return None
        if resp.status_code >= 400:
            raise GarminAPIError(f"HTTP {resp.status_code} on {path}", status=resp.status_code, path=path)
        try:
            return resp.json()
        except ValueError as e:
            raise GarminAPIError(f"Non-JSON response on {path}", status=resp.status_code, path=path) from e

    def get_bytes(self, path: str, **params: Any) -> Optional[bytes]:
        """GET ``path`` and return the raw response body (e.g. a zipped FIT file).

        Same auth / 401 re-exchange / backoff / throttle behaviour as :meth:`get`.
        Returns ``None`` for 204/empty bodies; raises GarminNotAvailable on 404.
        """
        params = {k: v for k, v in params.items() if v is not None} or None
        if not self._jwt:
            self.authenticate()
        accept = "*/*"
        resp = self._request(path, params, accept)
        if resp.status_code == 401:
            log.info("JWT rejected; re-exchanging API key once.")
            self.authenticate()
            resp = self._request(path, params, accept)
        if resp.status_code in (401, 403):
            raise GarminAuthError(f"HTTP {resp.status_code} on {path}", status=resp.status_code, path=path)
        if resp.status_code == 404:
            raise GarminNotAvailable(f"HTTP 404 on {path}", status=404, path=path)
        if resp.status_code >= 400:
            raise GarminAPIError(f"HTTP {resp.status_code} on {path}", status=resp.status_code, path=path)
        if resp.status_code == 204 or not resp.content:
            return None
        return resp.content
