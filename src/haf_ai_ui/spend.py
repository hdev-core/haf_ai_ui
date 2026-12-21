"""The daily spending cap.

Before every model call the service reserves an upper bound of what the call can cost; after it,
the reservation is replaced by the real cost. A call goes ahead only if the day's spending plus
every open reservation plus its own still fits under the cap, so concurrent questions cannot
overshoot it together. The day's total is written to a file, so a restart does not reset it.
Days are UTC.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


def utc_day(now: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(now))


@dataclass
class Reservation:
    amount: float
    open: bool = True


class SpendLedger:
    def __init__(self, cap_usd: float, path: Path | None, clock: Callable[[], float] = time.time):
        self.cap = cap_usd
        self._path = path
        self._clock = clock
        self._day = utc_day(clock())
        self._spent = 0.0
        self._reserved = 0.0
        self._load()

    def _load(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("not an object")
            if data.get("day") == self._day:
                self._spent = max(0.0, float(data["spent_usd"]))
        except (OSError, ValueError, KeyError, TypeError):
            # An unreadable ledger must not reopen the budget: assume the day is spent.
            log.error("spending file %s is unreadable; treating today's budget as used up", self._path)
            self._spent = self.cap

    def check_writable(self) -> None:
        """Write the file once at startup: if it cannot be kept, a restart would reopen the budget."""
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            probe = self._path.with_suffix(".probe")
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()

    def _save(self) -> None:
        if self._path is None:
            return
        tmp = self._path.with_suffix(".tmp")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps({"day": self._day, "spent_usd": round(self._spent, 6)}), encoding="utf-8")
            os.replace(tmp, self._path)
        except OSError:
            log.exception("could not write the spending file %s", self._path)

    def _roll(self) -> None:
        today = utc_day(self._clock())
        if today != self._day:
            self._day = today
            self._spent = 0.0
            self._save()

    @property
    def spent(self) -> float:
        self._roll()
        return self._spent

    def remaining(self) -> float:
        self._roll()
        return max(0.0, self.cap - self._spent - self._reserved)

    def try_reserve(self, amount: float) -> Reservation | None:
        self._roll()
        if self._spent + self._reserved + amount > self.cap:
            return None
        self._reserved += amount
        return Reservation(amount)

    def settle(self, reservation: Reservation, actual: float) -> None:
        """Replace a reservation by the real cost (which may be higher: it is charged in full)."""
        self._close(reservation)
        self._roll()
        self._spent += max(0.0, actual)
        self._save()

    def release(self, reservation: Reservation) -> None:
        """Drop a reservation whose call never reached the model."""
        self._close(reservation)

    def _close(self, reservation: Reservation) -> None:
        if reservation.open:
            reservation.open = False
            self._reserved = max(0.0, self._reserved - reservation.amount)
