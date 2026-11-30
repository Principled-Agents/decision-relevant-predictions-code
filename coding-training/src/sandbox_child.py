"""Child process for the sandbox. Driven by a JSON spec on stdin, streaming
one JSON line per result to the real stdout (so a crash mid-way still leaves
partial results); the program's own stdout/stderr go to /dev/null.

The program defines functions; it is exec'd once into a namespace and every
assertion runs in a copy of that namespace.

mode "asserts": {"program", "assertions": [...], "prelude": [...], "timeout_s", "memory_mb"}
    -> {"index": i, "status": "PASS|FAIL|ERROR|TIMEOUT", "detail": "..."} per assertion,
       or {"load_error": "ExcType"} if the program failed to load.
mode "quality": {"program", "tests_code", "entry_point", "atol", "max_tests", "skip": [...],
                 "time_budget_s", "timeout_s", "memory_mb"}
    -> {"total": n}, then {"index": i, "ok": bool, "timeout": bool} per hidden test
       (indices in "skip" are not run; a timed-out test is retried once), and
       {"unrun": [i, ...]} for tests not reached within time_budget_s,
       or {"load_error": ...}.

This file runs with `python -I` and imports nothing from the package.
"""

import json
import math
import os
import resource
import signal
import sys
import time


class _Timeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _is_floats(x) -> bool:
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)):
        return len(x) > 0 and all(isinstance(i, float) for i in x)
    return False


def matches(out, exp, atol: float) -> bool:
    """EvalPlus-style comparison: exact match, else float closeness."""
    try:
        if out == exp:
            return True
    except Exception:
        pass
    try:
        if _is_floats(exp) or _is_floats(out):
            tol = atol if atol else 1e-6
            if isinstance(exp, (list, tuple)):
                return len(out) == len(exp) and all(
                    math.isclose(float(o), float(e), rel_tol=1e-7, abs_tol=tol) for o, e in zip(out, exp)
                )
            return math.isclose(float(out), float(exp), rel_tol=1e-7, abs_tol=tol)
    except Exception:
        pass
    return False


def _run_tests(emit, spec, n: int, one_test):
    """Driver of the quality mode: `one_test(i) -> (ok, timed_out)` over the
    first n tests minus `skip`, within the wall-clock budget, with one retry
    on timeout."""
    skip = set(spec.get("skip", []))
    emit({"total": n})
    budget = float(spec.get("time_budget_s", 0) or 0)
    started = time.monotonic()
    for i in range(n):
        if i in skip:
            continue
        if budget and time.monotonic() - started > budget:
            emit({"unrun": [j for j in range(i, n) if j not in skip]})
            break
        ok, timed_out = False, False
        for attempt in range(2):
            ok, timed_out = one_test(i)
            if not timed_out:
                break
        emit({"index": i, "ok": bool(ok), "timeout": timed_out})


def main():
    spec = json.loads(sys.stdin.read())
    out = os.fdopen(os.dup(1), "w", buffering=1)
    devnull = open(os.devnull, "w")
    os.dup2(devnull.fileno(), 1)
    os.dup2(devnull.fileno(), 2)
    sys.stdout = devnull
    sys.stderr = devnull
    sys.stdin = open(os.devnull)

    mem = int(spec.get("memory_mb", 512)) * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    except (ValueError, OSError):
        pass
    mode = spec.get("mode", "asserts")
    sys.setrecursionlimit(5000)
    sys.set_int_max_str_digits(0)  # test modules may hold integers of thousands of digits
    signal.signal(signal.SIGALRM, _on_alarm)
    timeout = float(spec.get("timeout_s", 2.0))

    def emit(obj):
        out.write(json.dumps(obj) + "\n")
        out.flush()

    def timed_exec(code, ns):
        signal.setitimer(signal.ITIMER_REAL, timeout)
        try:
            exec(code, ns)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    namespace = {"__name__": "__solution__"}
    for mod in spec.get("prelude", []):
        try:
            namespace[mod] = __import__(mod)
        except Exception:
            pass

    try:
        timed_exec(compile(spec["program"], "<solution>", "exec"), namespace)
    except _Timeout:
        emit({"load_error": "Timeout"})
        return
    except BaseException as e:  # noqa: BLE001 - report any load failure
        emit({"load_error": type(e).__name__})
        return

    if mode == "quality":
        tns = {}
        try:
            timed_exec(compile(spec["tests_code"], "<tests>", "exec"), tns)
            inputs, results = tns["inputs"], tns["results"]
            fn = namespace[spec["entry_point"]]
        except BaseException as e:  # noqa: BLE001
            emit({"load_error": "tests:" + type(e).__name__})
            return
        n = min(len(inputs), len(results), int(spec.get("max_tests", len(inputs))))
        atol = float(spec.get("atol", 0.0))

        def one_test(i):
            signal.setitimer(signal.ITIMER_REAL, timeout)
            try:
                return matches(fn(*inputs[i]), results[i], atol), False
            except _Timeout:
                return False, True
            except BaseException:  # noqa: BLE001
                return False, False
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)

        _run_tests(emit, spec, n, one_test)
        return

    for i, src in enumerate(spec["assertions"]):
        ns = dict(namespace)
        try:
            code = compile(src, f"<assert {i}>", "exec")
        except SyntaxError:
            emit({"index": i, "status": "ERROR", "detail": "SyntaxError"})
            continue
        signal.setitimer(signal.ITIMER_REAL, timeout)
        try:
            exec(code, ns)
            status, detail = "PASS", ""
        except _Timeout:
            status, detail = "TIMEOUT", ""
        except AssertionError:
            status, detail = "FAIL", ""
        except BaseException as e:  # noqa: BLE001
            status, detail = "ERROR", type(e).__name__
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        emit({"index": i, "status": status, "detail": detail})


if __name__ == "__main__":
    main()
