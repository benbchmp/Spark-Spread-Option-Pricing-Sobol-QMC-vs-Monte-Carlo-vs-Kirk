"""Minimal Bloomberg Desktop API (blpapi) wrapper.

Three entry points: `search_instruments`, `ref`, `hist`.
Connection parameters come from config.yaml (`bloomberg:` section).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import pandas as pd

try:
    import blpapi
except ImportError:  # tests and offline use must not require blpapi
    blpapi = None

REFDATA = "//blp/refdata"
INSTRUMENTS = "//blp/instruments"


class BloombergError(RuntimeError):
    """Raised when the Bloomberg session, service or request fails."""


@contextmanager
def session(host: str = "localhost", port: int = 8194) -> Iterator["blpapi.Session"]:
    """Open a blpapi session and always stop it on exit."""
    if blpapi is None:
        raise BloombergError("blpapi is not installed (see requirements.txt for the Bloomberg index).")
    opts = blpapi.SessionOptions()
    opts.setServerHost(host)
    opts.setServerPort(port)
    sess = blpapi.Session(opts)
    if not sess.start():
        raise BloombergError(
            f"Cannot start session on {host}:{port}. Is the Terminal running and logged in, "
            "and is the Desktop API (bbcomm) listening?"
        )
    try:
        yield sess
    finally:
        sess.stop()


def _open(sess: "blpapi.Session", service: str) -> "blpapi.Service":
    """Open a service and return it."""
    if not sess.openService(service):
        raise BloombergError(f"Cannot open service {service}.")
    return sess.getService(service)


def _collect(sess: "blpapi.Session", timeout_ms: int) -> list:
    """Collect all messages of a request until the final RESPONSE event."""
    messages = []
    while True:
        event = sess.nextEvent(timeout_ms)
        etype = event.eventType()
        if etype == blpapi.Event.TIMEOUT:
            raise BloombergError(f"Request timed out after {timeout_ms} ms.")
        for msg in event:
            if etype in (blpapi.Event.RESPONSE, blpapi.Event.PARTIAL_RESPONSE):
                if msg.hasElement("responseError"):
                    raise BloombergError(str(msg.getElement("responseError")))
                messages.append(msg)
        if etype == blpapi.Event.RESPONSE:
            return messages


def search_instruments(query: str, max_results: int = 20, yellow_key: str = "YK_FILTER_NONE",
                       host: str = "localhost", port: int = 8194, timeout_ms: int = 30000) -> pd.DataFrame:
    """Search securities via //blp/instruments (instrumentListRequest).

    Returns a DataFrame with columns `security` and `description`.
    """
    with session(host, port) as sess:
        req = _open(sess, INSTRUMENTS).createRequest("instrumentListRequest")
        req.set("query", query)
        req.set("yellowKeyFilter", yellow_key)
        req.set("maxResults", max_results)
        sess.sendRequest(req)
        rows = []
        for msg in _collect(sess, timeout_ms):
            results = msg.getElement("results")
            for i in range(results.numValues()):
                item = results.getValueAsElement(i)
                rows.append({
                    "security": item.getElementAsString("security"),
                    "description": item.getElementAsString("description"),
                })
    return pd.DataFrame(rows, columns=["security", "description"])


def ref(tickers: list[str], fields: list[str], host: str = "localhost", port: int = 8194,
        timeout_ms: int = 30000) -> pd.DataFrame:
    """ReferenceDataRequest: one row per ticker, one column per field (NaN if missing)."""
    with session(host, port) as sess:
        req = _open(sess, REFDATA).createRequest("ReferenceDataRequest")
        for t in tickers:
            req.getElement("securities").appendValue(t)
        for f in fields:
            req.getElement("fields").appendValue(f)
        sess.sendRequest(req)
        out: dict[str, dict] = {}
        for msg in _collect(sess, timeout_ms):
            sec_data = msg.getElement("securityData")
            for i in range(sec_data.numValues()):
                sec = sec_data.getValueAsElement(i)
                name = sec.getElementAsString("security")
                row: dict = {}
                if sec.hasElement("securityError"):
                    row["error"] = str(sec.getElement("securityError").getElementAsString("message"))
                fd = sec.getElement("fieldData")
                for f in fields:
                    row[f] = fd.getElementValue(f) if fd.hasElement(f) else None
                out[name] = row
    return pd.DataFrame.from_dict(out, orient="index")


def hist(tickers: list[str], fields: list[str] | None, start: str, end: str,
         periodicity: str = "DAILY", host: str = "localhost", port: int = 8194,
         timeout_ms: int = 30000) -> dict[str, pd.DataFrame]:
    """HistoricalDataRequest. `start`/`end` as YYYYMMDD. Returns {ticker: DataFrame indexed by date}."""
    fields = fields or ["PX_LAST"]
    with session(host, port) as sess:
        req = _open(sess, REFDATA).createRequest("HistoricalDataRequest")
        for t in tickers:
            req.getElement("securities").appendValue(t)
        for f in fields:
            req.getElement("fields").appendValue(f)
        req.set("startDate", start)
        req.set("endDate", end)
        req.set("periodicitySelection", periodicity)
        sess.sendRequest(req)
        out: dict[str, pd.DataFrame] = {}
        for msg in _collect(sess, timeout_ms):
            sec = msg.getElement("securityData")
            name = sec.getElementAsString("security")
            if sec.hasElement("securityError"):
                raise BloombergError(f"{name}: {sec.getElement('securityError')}")
            fd = sec.getElement("fieldData")
            rows = []
            for i in range(fd.numValues()):
                pt = fd.getValueAsElement(i)
                row = {"date": pd.Timestamp(str(pt.getElementAsDatetime("date")))}
                for f in fields:
                    row[f] = pt.getElementAsFloat(f) if pt.hasElement(f) else float("nan")
                rows.append(row)
            df = pd.DataFrame(rows, columns=["date", *fields]).set_index("date")
            out[name] = pd.concat([out[name], df]) if name in out else df
    return out
