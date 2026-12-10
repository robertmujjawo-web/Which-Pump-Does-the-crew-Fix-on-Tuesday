"""HTTP access with retries, and paged reads from a Socrata endpoint.

The collectors have to be re-runnable on another network, so every request
gets a timeout, a bounded retry with backoff, and a loud failure when the
server answers with something other than data. A collector that writes an HTML
error page into a CSV is a common way a pipeline stops being reproducible.

Two behaviours are specific to this project:

1. Paged reads are ordered. Socrata paging with $limit and $offset is only
   deterministic if the query carries an $order; without it page 2 can repeat
   or skip rows from page 1, so the file is a different size on every run.

2. A JSON error body is an error. Socrata answers a bad dataset id with HTTP
   404 and {"error": true, "code": "dataset.missing"}, and a throttled request
   with 429 and a JSON message. Both parse as valid JSON, so response.json()
   succeeds and nothing looks wrong until the data is empty.
"""

from __future__ import annotations

import time
from typing import Any, Iterator

import requests

from config import USER_AGENT

DEFAULT_TIMEOUT = 60
MAX_ATTEMPTS = 4
BACKOFF_BASE = 2.0


class CollectionError(RuntimeError):
    """Raised when a source cannot be collected. Never swallowed."""


class Session:
    """A requests session with a fixed User-Agent and bounded retries.

    The User-Agent names the coursework and carries no personal contact
    details.
    """

    def __init__(self, timeout: int = DEFAULT_TIMEOUT) -> None:
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": USER_AGENT,
                                      "Accept": "application/json"})
        self.timeout = timeout

    # -- low level ---------------------------------------------------------
    def get_json(self, url: str, params: dict[str, Any] | None = None,
                 attempts: int = MAX_ATTEMPTS) -> Any:
        """GET and parse JSON, retrying on transport and 5xx/429 failures.

        A 4xx other than 429 is not retried: a malformed query will still be
        malformed on the fourth attempt.
        """
        last: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                response = self._session.get(url, params=params,
                                             timeout=self.timeout)
            except requests.RequestException as exc:          # transport
                last = exc
            else:
                if response.status_code == 200:
                    return self._parse(response, url)
                if response.status_code == 429 or response.status_code >= 500:
                    last = CollectionError(
                        f"HTTP {response.status_code} from {url}")
                else:
                    raise CollectionError(
                        f"HTTP {response.status_code} from {url}: "
                        f"{response.text[:300]}")
            if attempt < attempts:
                wait = BACKOFF_BASE ** attempt
                print(f"    attempt {attempt} failed ({last}); "
                      f"retrying in {wait:.0f}s")
                time.sleep(wait)
        raise CollectionError(f"gave up on {url} after {attempts} attempts: "
                              f"{last}")

    @staticmethod
    def _parse(response: requests.Response, url: str) -> Any:
        # Check the body, not the Content-Type header: the World Bank WDS
        # API serves good JSON as text/plain, so a header check rejects a
        # working source, while an error page shows in its first bytes.
        head = response.text.lstrip()[:200].lower()
        if head.startswith(("<!doctype", "<html", "<?xml")):
            raise CollectionError(
                f"{url} returned markup rather than data. First 200 "
                f"characters: {response.text.lstrip()[:200]!r}. This is what "
                f"an HTML error or login page looks like; it is not data.")
        try:
            payload = response.json()
        except ValueError as exc:
            raise CollectionError(f"{url} returned unparseable JSON") from exc

        # A Socrata error body parses cleanly. Catch it here, not downstream.
        if isinstance(payload, dict) and payload.get("error") is True:
            raise CollectionError(
                f"{url} returned an error payload: "
                f"code={payload.get('code')!r} "
                f"message={payload.get('message')!r}. If the code is "
                f"'dataset.missing' the resource id has changed - resolve it "
                f"through the catalogue API rather than hard-coding it.")
        return payload

    # -- paged -------------------------------------------------------------
    def socrata_pages(self, url: str, where: str, order: str,
                      page_size: int, select: str | None = None,
                      max_pages: int = 60) -> Iterator[list[dict]]:
        """Yield pages of Socrata records, deterministically ordered.

        max_pages is a guard against an unexpected server response turning the
        run into an unbounded download.
        """
        for page in range(max_pages):
            params: dict[str, Any] = {
                "$where": where,
                "$order": order,
                "$limit": page_size,
                "$offset": page * page_size,
            }
            if select:
                params["$select"] = select
            batch = self.get_json(url, params)
            if not isinstance(batch, list):
                raise CollectionError(
                    f"expected a list of records from {url}, got "
                    f"{type(batch).__name__}")
            if not batch:
                return
            yield batch
            if len(batch) < page_size:
                return
        raise CollectionError(
            f"page guard of {max_pages} reached on {url}. Either the filter is "
            f"too wide or the server is paging unexpectedly; do not raise the "
            f"guard without checking which.")
