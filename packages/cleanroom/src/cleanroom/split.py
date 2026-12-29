"""Time-ordered splits: learn from the past, leave a gap, evaluate on the future.

A `Split` is an ordered list of half-open time windows, train first and test
last, with an optional validation window between them. Consecutive windows
must be separated by at least `min_gap`. Rows that fall in a gap, or outside
every window, are dropped.

The split decides which rows are *evaluated* in each window. Inputs built
from history (for example rolling statistics) may still read earlier rows;
keeping those inputs past-only is a separate, separately tested guarantee.

Several splits (rolling origins, a named holdout period) are expressed as a
list of `Split` objects, so callers that handle one split handle many;
`rolling_origins` builds such a list.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, TypeVar

import polars as pl

Frame = TypeVar("Frame", pl.DataFrame, pl.LazyFrame)


class SplitError(ValueError):
    """The split configuration itself is invalid."""


class LeakError(AssertionError):
    """Data assigned to the windows breaks the time order or the minimum gap."""


def _to_datetime(value: Any) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, str):
        return datetime.fromisoformat(value)
    raise SplitError(f"cannot read {value!r} as a date")


@dataclass(frozen=True)
class Window:
    """Rows with start <= time < end. `start=None` means from the beginning of the data."""

    start: datetime | None
    end: datetime

    def __post_init__(self) -> None:
        if self.start is not None and self.start >= self.end:
            raise SplitError(f"window start {self.start} must be before end {self.end}")

    def mask(self, time_col: str) -> pl.Expr:
        inside = pl.col(time_col) < self.end
        if self.start is not None:
            inside = inside & (pl.col(time_col) >= self.start)
        return inside

    def to_dict(self) -> dict[str, str | None]:
        return {
            "start": None if self.start is None else self.start.isoformat(),
            "end": self.end.isoformat(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Window:
        end = _to_datetime(d["end"])
        if end is None:
            raise SplitError("window end is required")
        return cls(_to_datetime(d.get("start")), end)


@dataclass(frozen=True)
class Split:
    train: Window
    test: Window
    valid: Window | None = None
    min_gap: timedelta = field(default=timedelta(0))

    def __post_init__(self) -> None:
        if self.min_gap < timedelta(0):
            raise SplitError(f"min_gap must not be negative, got {self.min_gap}")
        windows = self.windows()
        for name, w in windows[1:]:
            if w.start is None:
                raise SplitError(f"only the first window may be open-ended; {name} is not")
        for (prev_name, prev), (name, cur) in zip(windows, windows[1:], strict=False):
            assert cur.start is not None
            if prev.end > cur.start:
                raise SplitError(f"{prev_name} must end before {name} starts")
            if cur.start - prev.end < self.min_gap:
                raise SplitError(
                    f"gap between {prev_name} and {name} is {cur.start - prev.end}, "
                    f"smaller than min_gap {self.min_gap}"
                )

    def windows(self) -> list[tuple[str, Window]]:
        """Windows in time order, as (name, window) pairs."""
        out = [("train", self.train)]
        if self.valid is not None:
            out.append(("valid", self.valid))
        out.append(("test", self.test))
        return out

    def apply(self, df: Frame, time_col: str) -> dict[str, Frame]:
        """Assign rows to windows. Returns {"train": ..., ["valid": ...,] "test": ...}."""
        return {name: df.filter(w.mask(time_col)) for name, w in self.windows()}

    def check(self, parts: dict[str, pl.DataFrame], time_col: str) -> None:
        """Verify on the actual data that parts sit in their windows, ordered and gapped.

        Raises LeakError if any row lies outside its own part's window, or if any
        row of a later part is not at least `min_gap` after every row of an
        earlier part. Empty parts pass.
        """
        names = [n for n, _ in self.windows()]
        if list(parts) != names:
            raise LeakError(f"expected parts {names}, got {list(parts)}")
        bounds = {n: (p[time_col].min(), p[time_col].max()) for n, p in parts.items() if p.height}
        for name, w in self.windows():
            if name not in bounds:
                continue
            first, last = bounds[name]
            if (w.start is not None and first < w.start) or last >= w.end:
                outside = last if last >= w.end else first
                raise LeakError(
                    f"{name} has a row at {outside}, outside its window [{w.start}, {w.end})"
                )
        present = [n for n in names if n in bounds]
        for earlier, later in zip(present, present[1:], strict=False):
            latest_earlier = bounds[earlier][1]
            earliest_later = bounds[later][0]
            if not latest_earlier < earliest_later:
                raise LeakError(
                    f"{earlier} has a row at {latest_earlier}, not before {later}'s "
                    f"first row at {earliest_later}"
                )
            if earliest_later - latest_earlier < self.min_gap:
                raise LeakError(
                    f"observed gap between {earlier} and {later} is "
                    f"{earliest_later - latest_earlier}, smaller than {self.min_gap}"
                )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"min_gap_days": self.min_gap / timedelta(days=1)}
        for name, w in self.windows():
            d[name] = w.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Split:
        return cls(
            train=Window.from_dict(d["train"]),
            test=Window.from_dict(d["test"]),
            valid=Window.from_dict(d["valid"]) if d.get("valid") else None,
            min_gap=timedelta(days=d.get("min_gap_days", 0)),
        )


def rolling_origins(
    start: Any,
    end: Any,
    step: timedelta,
    horizon: timedelta,
    gap: timedelta = timedelta(0),
    train_start: Any = None,
) -> list[Split]:
    """Rolling-origin evaluation: refit at a series of dates and score the next stretch.

    The k-th split trains on [train_start, origin_k), skips `gap`, and tests on
    [origin_k + gap, origin_k + gap + horizon), where origin_k = start + k * step.
    Origins continue while the test window ends at or before `end`. Training
    windows expand (they all begin at `train_start`, or at the start of the
    data when it is None). Each split has `min_gap = gap`, so `Split.check`
    re-verifies the gap on the rows. Test windows overlap when step < horizon.
    """
    first = _to_datetime(start)
    last = _to_datetime(end)
    if first is None or last is None:
        raise SplitError("start and end are required")
    for name, value in (("step", step), ("horizon", horizon)):
        if not isinstance(value, timedelta) or value <= timedelta(0):
            raise SplitError(f"{name} must be a positive timedelta, got {value!r}")
    if not isinstance(gap, timedelta) or gap < timedelta(0):
        raise SplitError(f"gap must be a non-negative timedelta, got {gap!r}")
    origin_train_start = _to_datetime(train_start)
    splits = []
    origin = first
    while origin + gap + horizon <= last:
        splits.append(
            Split(
                train=Window(origin_train_start, origin),
                test=Window(origin + gap, origin + gap + horizon),
                min_gap=gap,
            )
        )
        origin += step
    if not splits:
        raise SplitError(
            f"no origin fits: the first test window would end at {first + gap + horizon}, "
            f"after end {last}"
        )
    return splits
