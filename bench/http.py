"""httpx helpers that always ignore system proxy settings.

Windows stores a proxy in the registry; httpx reads it via urllib.getproxies()
but does not apply urllib's localhost bypass list, so every call to
127.0.0.1 would be sent to the system proxy and come back as 502.
"""
from __future__ import annotations

import httpx


def get(url: str, **kw):
    kw.setdefault("trust_env", False)
    return httpx.get(url, **kw)


def post(url: str, **kw):
    kw.setdefault("trust_env", False)
    return httpx.post(url, **kw)


def client(**kw) -> httpx.Client:
    kw.setdefault("trust_env", False)
    return httpx.Client(**kw)


def async_client(**kw) -> httpx.AsyncClient:
    kw.setdefault("trust_env", False)
    return httpx.AsyncClient(**kw)
