"""Best-effort stderr summaries, independent of private receipts and protocol output."""

import argparse
import asyncio
import math
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal
from functools import wraps
from inspect import iscoroutinefunction
from time import monotonic

# Bulk checks can include thousands of internal previews. Keep one summary
# for that operation without silencing other tasks or ledger notices.
_summarizing = ContextVar("summarizing", default=False)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally repeats rejected arguments, including values and file paths.
        super().error("Invalid arguments. Check the required options and types with --help.")


def status(event, **metrics):
    """Use fixed event and field names at the call site. Values are numeric only."""
    if sys.stderr is None:
        return
    try:
        parts = [f"AI RosterBench | {event}"]
        for key, value in metrics.items():
            if type(value) not in (int, bool) and not (
                (type(value) is float and math.isfinite(value))
                or (type(value) is Decimal and value.is_finite())
            ):
                value = "unknown"
            parts.append(f"{key}={value}")
        print(" ".join(parts), file=sys.stderr, flush=True)
    except Exception:
        # A closed pipe or broken logging sink must never change a receipt or outcome.
        pass


@contextmanager
def progress(event):
    """Report elapsed time without rendering arguments, return values or exceptions."""
    start = monotonic()
    metrics = {}
    try:
        yield metrics
    except asyncio.CancelledError, KeyboardInterrupt, GeneratorExit:
        status(f"{event} interrupted", elapsed_s=round(monotonic() - start, 4), **metrics)
        raise
    except Exception:
        status(f"{event} failed", elapsed_s=round(monotonic() - start, 4), **metrics)
        raise
    else:
        outcome = "failed" if metrics.get("ok") is False or metrics.get("exit_code") else "done"
        status(f"{event} {outcome}", elapsed_s=round(monotonic() - start, 4), **metrics)


def operation(event, *fields, summary=None, batch=False):
    """Select only explicit aggregate fields. Preserve signatures for Python and MCP."""

    def record(metrics, result):
        try:
            for name in fields:
                metrics[name] = result.get(name)
            if summary is not None:
                metrics.update(summary(result))
        except Exception:
            # Diagnostic extraction is never a reason to retry an operation.
            metrics["summary_unavailable"] = True
        return result

    def decorate(function):
        if iscoroutinefunction(function):

            @wraps(function)
            async def async_call(*args, **kwargs):
                if batch and _summarizing.get():
                    return await function(*args, **kwargs)
                with _summarizing.set(batch or _summarizing.get()), progress(event) as metrics:
                    return record(metrics, await function(*args, **kwargs))

            return async_call

        @wraps(function)
        def call(*args, **kwargs):
            if batch and _summarizing.get():
                return function(*args, **kwargs)
            with _summarizing.set(batch or _summarizing.get()), progress(event) as metrics:
                return record(metrics, function(*args, **kwargs))

        return call

    return decorate
