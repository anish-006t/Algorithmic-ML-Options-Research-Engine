"""Angel One SmartAPI access: login, instrument lookup and historical candles.

Credentials are read from the environment (or a git-ignored ``.env``):
``SMARTAPI_API_KEY``, ``SMARTAPI_CLIENT_CODE``, ``SMARTAPI_PIN`` and
``SMARTAPI_TOTP_SECRET``. See ``.env.example``.

The broker limits how many days one candle request may span and how often
requests may be made; both are module constants so they are easy to adjust if
Angel One changes them.
"""
from __future__ import annotations

import json
import os
import time as _time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from .candles import rows_to_frame

SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)
NIFTY_INDEX_TOKEN = "99926000"  # NSE "Nifty 50" index
MAX_DAYS_PER_REQUEST = {"ONE_MINUTE": 30, "FIVE_MINUTE": 100, "ONE_DAY": 2000}
REQUEST_INTERVAL_S = 0.35  # stay under ~3 historical requests per second
MAX_RETRIES = 3


class SmartAPIError(RuntimeError):
    pass


class SmartAPIClient:
    def __init__(self, connection=None, cache_dir: str | Path = "data"):
        self._conn = connection
        self.cache_dir = Path(cache_dir)
        self._last_request = 0.0

    # ---- session -------------------------------------------------------
    def login(self) -> None:
        """Open a session with TOTP two-factor login."""
        import pyotp
        from dotenv import load_dotenv
        from SmartApi import SmartConnect

        load_dotenv()
        env = {k: os.environ.get(k) for k in (
            "SMARTAPI_API_KEY", "SMARTAPI_CLIENT_CODE", "SMARTAPI_PIN", "SMARTAPI_TOTP_SECRET")}
        missing = [k for k, v in env.items() if not v]
        if missing:
            raise SmartAPIError(f"missing credentials in environment/.env: {missing}")
        conn = SmartConnect(api_key=env["SMARTAPI_API_KEY"])
        totp = pyotp.TOTP(env["SMARTAPI_TOTP_SECRET"]).now()
        resp = conn.generateSession(env["SMARTAPI_CLIENT_CODE"], env["SMARTAPI_PIN"], totp)
        if not resp or not resp.get("status"):
            raise SmartAPIError(f"login failed: {resp and resp.get('message')}")
        self._conn = conn

    @property
    def conn(self):
        if self._conn is None:
            raise SmartAPIError("not logged in; call login() first")
        return self._conn

    # ---- instruments ---------------------------------------------------
    def scrip_master(self, refresh: bool = False) -> pd.DataFrame:
        """Angel One's instrument list, cached daily under ``cache_dir``."""
        path = self.cache_dir / f"scrip_master_{datetime.now():%Y%m%d}.json"
        if refresh or not path.exists():
            import requests
            resp = requests.get(SCRIP_MASTER_URL, timeout=60)
            resp.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(resp.text)
        return pd.DataFrame(json.loads(path.read_text()))

    def futures_contracts(self, name: str = "NIFTY") -> pd.DataFrame:
        """Listed index futures for ``name``, soonest expiry first."""
        sm = self.scrip_master()
        fut = sm[(sm["exch_seg"] == "NFO") & (sm["instrumenttype"] == "FUTIDX")
                 & (sm["name"] == name)].copy()
        fut["expiry"] = pd.to_datetime(fut["expiry"], format="%d%b%Y")
        fut["lotsize"] = fut["lotsize"].astype(int)
        return fut.sort_values("expiry")[["token", "symbol", "expiry", "lotsize"]]

    # ---- candles -------------------------------------------------------
    def fetch_candles(self, exchange: str, token: str, start: datetime, end: datetime,
                      interval: str = "ONE_MINUTE") -> pd.DataFrame:
        """Candles for ``[start, end]``, split into requests the broker accepts."""
        span = timedelta(days=MAX_DAYS_PER_REQUEST[interval])
        frames = []
        chunk_start = start
        while chunk_start <= end:
            chunk_end = min(chunk_start + span, end)
            rows = self._request_candles(exchange, token, chunk_start, chunk_end, interval)
            frames.append(rows_to_frame(rows))
            chunk_start = chunk_end + timedelta(minutes=1)
        frames = [f for f in frames if len(f)]
        if not frames:
            return rows_to_frame([])
        df = pd.concat(frames)
        return df[~df.index.duplicated(keep="last")].sort_index()

    def _request_candles(self, exchange, token, start, end, interval) -> list[list]:
        params = {
            "exchange": exchange,
            "symboltoken": str(token),
            "interval": interval,
            "fromdate": start.strftime("%Y-%m-%d %H:%M"),
            "todate": end.strftime("%Y-%m-%d %H:%M"),
        }
        last_error = None
        for attempt in range(MAX_RETRIES):
            self._throttle()
            try:
                resp = self.conn.getCandleData(params)
            except Exception as e:  # network errors, broker throttling
                last_error = e
            else:
                if resp and resp.get("status"):
                    return resp.get("data") or []
                last_error = resp and resp.get("message")
            _time.sleep(2 ** attempt)
        raise SmartAPIError(f"candle request failed for {params}: {last_error}")

    def _throttle(self) -> None:
        wait = REQUEST_INTERVAL_S - (_time.monotonic() - self._last_request)
        if wait > 0:
            _time.sleep(wait)
        self._last_request = _time.monotonic()
