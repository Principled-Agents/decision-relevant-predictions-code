"""Simplicity function over assertion sets.

    S(Π) = 1 - |Π| / max_asserts

where |Π| is the number of assertions and max_asserts is the cap on a reported
set (sandbox.max_asserts). S(empty) = 1, every assertion costs the same
1 / max_asserts, and S is clamped at 0 beyond the cap, so its range is [0, 1]
and a refinement (more assertions) never scores higher. No report can go
beyond the cap: a resulting set larger than it, the previous assertions of an
`add` included, is malformed (rollout.TurnEngine.resolve), so S has no flat
region over the sets an agent can report. Since a start set could still be
larger (mechanism.start_tests_max), the termination rule
(mechanisms.terminates) compares S values, not sizes.
"""


class Simplicity:
    def __init__(self, max_asserts: int):
        if max_asserts <= 0:
            raise ValueError("sandbox.max_asserts must be positive")
        self.max_asserts = max_asserts

    def of_size(self, size: int) -> float:
        """S of a set of `size` assertions."""
        return max(0.0, 1.0 - size / self.max_asserts)

    def __call__(self, assertion_set) -> float:
        return self.of_size(len(assertion_set))
