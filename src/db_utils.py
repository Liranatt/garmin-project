"""
Shared database utilities.
Single source of truth for PostgreSQL connection-string resolution.
"""

from __future__ import annotations

import os
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

DEFAULT_SSLMODE = "prefer"


def with_sslmode(url: str, default: str | None = None) -> str:
    """Return *url* with an ``sslmode`` query parameter.

    An ``sslmode`` already present in the URL (or a key/value DSN) wins; otherwise
    ``POSTGRES_SSLMODE`` is used, falling back to ``prefer``.
    """
    if not url:
        return url
    mode = os.getenv("POSTGRES_SSLMODE") or default or DEFAULT_SSLMODE
    if "://" not in url:  # key=value DSN
        return url if "sslmode=" in url else f"{url} sslmode={mode}"
    parts = urlsplit(url)
    if "sslmode" in parse_qs(parts.query):
        return url
    query = f"{parts.query}&" if parts.query else ""
    return urlunsplit(parts._replace(query=query + urlencode({"sslmode": mode})))


def get_conn_str() -> str:
    """Return PostgreSQL connection string.

    Checks POSTGRES_CONNECTION_STRING first, falls back to DATABASE_URL
    (Heroku standard).  Normalises postgres:// to postgresql:// for psycopg2
    and makes sure ``sslmode`` is set (URL > POSTGRES_SSLMODE > ``prefer``).
    """
    url = os.getenv("POSTGRES_CONNECTION_STRING") or os.getenv("DATABASE_URL") or ""
    url = url.strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    return with_sslmode(url)


def connect(conn_str: str | None = None, **kwargs):
    """psycopg2.connect() using the resolved connection string (sslmode applied)."""
    import psycopg2

    cs = with_sslmode(conn_str) if conn_str else get_conn_str()
    if cs.startswith("postgres://"):
        cs = "postgresql://" + cs[len("postgres://"):]
    return psycopg2.connect(cs, **kwargs)
