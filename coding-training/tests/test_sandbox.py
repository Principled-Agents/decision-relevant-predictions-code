import time

from src.config import SandboxConfig
from src.sandbox import CRASH, ERROR, FAIL, PASS, TIMEOUT, Sandbox
from tests.conftest import aset

PROG = "def f(x):\n    return x + 1\n"


def make_sandbox(**kw):
    cfg = SandboxConfig(timeout_s=1.0, workers=2, **kw)
    return Sandbox(cfg)


def test_pass_fail_error():
    sb = make_sandbox()
    out = sb.run(PROG, aset("assert f(1) == 2", "assert f(1) == 3", "assert f('a')", "assert 1/0"))
    assert [o.status for o in out] == [PASS, FAIL, ERROR, ERROR]
    assert out[2].detail == "TypeError" and out[2].label() == "ERROR (TypeError)"
    assert out[3].detail == "ZeroDivisionError"


def test_timeout_then_recovery():
    sb = make_sandbox()
    prog = "def f(x):\n    while True:\n        pass\n"
    t0 = time.time()
    out = sb.run(prog, aset("assert f(1)", "assert 2 == 2", "assert 2 == 3"))
    assert [o.status for o in out] == [TIMEOUT, PASS, FAIL]
    assert time.time() - t0 < 10


def test_crash_recovery():
    sb = make_sandbox()
    prog = "import os\ndef f(x):\n    os._exit(7)\n"
    out = sb.run(prog, aset("assert f(1)", "assert 2 == 2"))
    assert [o.status for o in out] == [CRASH, PASS]
    assert sb.n_runs == 2


def test_load_error():
    sb = make_sandbox()
    out = sb.run("def f(x:\n", aset("assert f(1)", "assert 1"))
    assert all(o.status == ERROR and o.detail == "load:SyntaxError" for o in out)
    out = sb.run("raise ValueError('x')\n", aset("assert 1"))
    assert out[0].detail == "load:ValueError"


def test_load_timeout():
    sb = make_sandbox()
    out = sb.run("while True:\n    pass\n", aset("assert 1"))
    assert out[0].status == TIMEOUT


def test_memory_limit():
    sb = make_sandbox(memory_mb=256)
    out = sb.run("def f(n):\n    return [0] * n\n", aset("assert len(f(10 ** 9)) == 10 ** 9", "assert f(2) == [0, 0]"))
    assert out[0].status == ERROR and out[0].detail == "MemoryError"
    assert out[1].status == PASS


def test_prelude_and_isolation():
    sb = make_sandbox()
    out = sb.run(PROG, aset("assert math.isclose(f(1.0), 2.0)", "assert (g := 1)", "assert 'g' not in dir()"))
    assert [o.status for o in out] == [PASS, PASS, PASS]


def test_no_output_leak_and_stdin():
    sb = make_sandbox()
    prog = "print('hello')\ndef f(x):\n    print(x)\n    return input()\n"
    out = sb.run(prog, aset("assert f(1) == ''"))
    assert out[0].status in (ERROR, FAIL)


def test_cache_and_dedup():
    sb = make_sandbox()
    a = aset("assert f(1) == 2")
    outs = sb.run_many([(PROG, a), (PROG, a), (PROG, aset("assert f(1) == 2"))])
    assert sb.n_runs == 1 and all(o[0].status == PASS for o in outs)
    sb.run(PROG, a)
    assert sb.n_runs == 1


def test_empty_set():
    sb = make_sandbox()
    assert sb.run(PROG, aset()) == ()


def test_run_quality():
    sb = make_sandbox()
    tests = "inputs = [[1], [5], [10]]\nresults = [2, 6, 11]\n"
    q = lambda *a, **k: (lambda r: (r.passed, r.total))(sb.run_quality(*a, **k))
    assert q(PROG, tests, "f", 0.0, 10, 0.5) == (3, 3)
    assert q("def f(x):\n    return x + 1 if x < 5 else x + 3\n", tests, "f", 0.0, 10, 0.5) == (1, 3)
    assert q(PROG, tests, "f", 0.0, 2, 0.5) == (2, 2)  # cap
    r = sb.run_quality("def f(x:\n", tests, "f", 0.0, 10, 0.5)
    assert (r.passed, r.total) == (0, 0) and r.load_error == "SyntaxError"
    assert q(PROG, "inputs = [[1]]\nresults = [1.0000001]\n", "f", 0.0, 10, 0.5) == (0, 1)
    assert q("def f(x):\n    return 2.0000001\n", "inputs = [[1]]\nresults = [2.0]\n", "f", 0.0, 10, 0.5) == (1, 1)
    slow = "def f(x):\n    while x == 5:\n        pass\n    return x + 1\n"
    r = sb.run_quality(slow, tests, "f", 0.0, 10, 0.3)
    assert (r.passed, r.total, r.timed_out) == (2, 3, (1,))  # the hang counts as a failure and is reported
    assert r.failed == (1,)
    assert sb.run_quality("def f(x):\n    return x + 1 if x < 5 else x + 3\n", tests, "f", 0.0, 10, 0.5).failed == (1, 2)
    assert q(slow, tests, "f", 0.0, 10, 0.3, skip=(1,)) == (2, 2)  # skipped tests are not counted
    # a wall-clock budget: the hang at test 1 eats the budget, test 2 is reported unrun and not counted
    r = sb.run_quality(slow, tests, "f", 0.0, 10, 0.3, time_budget_s=0.2)
    assert (r.passed, r.total, r.timed_out, r.unrun) == (1, 2, (1,), (2,)) and r.excluded == (1, 2)

