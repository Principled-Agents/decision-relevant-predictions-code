"""Turn collection: the TRL `rollout_func` and the pieces it is built from.

One training step advances every game in the pool by one turn:

  1. For each game state (task, case, Π_{i-1}) build the agent prompt and
     sample G candidate reports Π_i.
  2. Parse each report, apply its branch, execute the assertions on every
     solution of the case, and ask the judge for D(P_{Π_i}) (deduplicated
     and cached).
  3. For every distinct candidate that does not terminate the game, sample
     `next_samples` continuations Π_{i+1} from the same policy, evaluate
     them the same way, and estimate 1_{i,i+1} (2 + S(Π_i) + S(Π_{i+1})). A
     continuation that does not refine its candidate is executed but not
     judged: the indicator is 0 regardless of the verdict.
  4. Score every candidate with the memoryless second opinion reward.
  5. Pick one candidate per game at random as the successor state.

Each game turn is one GRPO group (TRL subtracts the group mean from the
rewards). Continuation samples are used for reward estimation only.
"""

import random
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

from .assertions import AssertionSet
from .config import Config
from .data import PASS_RATE, Dataset
from .judge import Decision, Judge, JudgeRequest
from .decision_stats import Judged, describe, flatten_summary, summarize_decisions
from .mechanisms import (
    apply_branch,
    indicator,
    is_refinement,
    memoryless_second_opinion_reward,
    next_turn_penalty,
    terminates,
)
from .test_sampler import CandidatePool
from .policy import ChatTokenizer, PolicyBackend, Sample
from .pool import GamePool, GameState, state_better_index, state_pass_frac
from .prompts import ParsedReport, build_agent_messages, parse_report
from .sandbox import ExecSpec, Outcomes, Sandbox
from .simplicity import Simplicity
from .utils import JsonlWriter, get_logger

PerSolution = Tuple[Outcomes, ...]


@dataclass
class Report:
    """One sampled report, resolved against its state."""

    state: GameState
    prompt_ids: List[int]
    prompt_text: str
    sample: Sample
    parsed: ParsedReport
    partition: AssertionSet  # after applying the branch (the previous set when malformed)
    malformed: bool
    terminated: bool
    outcomes: Optional[PerSolution] = None  # per solution of the case
    decision: Optional[Decision] = None

    @property
    def text(self) -> str:
        return self.sample.text

    @property
    def branch_label(self) -> str:
        return "malformed" if self.malformed else self.parsed.branch


@dataclass
class ScoredReport:
    report: Report
    reward: float  # what the policy is trained on: the memoryless second opinion reward, or the malformed penalty
    simplicity: float
    simplicity_prev: float
    indicator_prev: bool
    prev_verdict: str  # the judge's verdict on the previous set
    prev_margin: float  # the previous decision's margin (see Decision.margin)
    next_penalties: List[float] = field(default_factory=list)
    continuations: List[Report] = field(default_factory=list)


def successor_state(state: GameState, partition: AssertionSet) -> GameState:
    return replace(state, turn=state.turn + 1, previous=partition, history=state.history + (partition,))


@dataclass
class StepWork:
    """A streamed step in flight (TurnCollector.begin_step / advance_step / complete_step): its states, the tasks
    sampling its candidates, judging them and sampling their continuations, and what advance_step decided."""

    step: int
    states: List[GameState]
    G: int
    t0: float
    counters: tuple  # (sandbox runs, judge stats) at the start, for the step's metrics
    prev: Optional[Future] = None
    cands: List[List[Future]] = field(default_factory=list)
    judged: List[Future] = field(default_factory=list)
    conts: Dict[Tuple[int, AssertionSet], Future] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    groups: Optional[List[List[Report]]] = None
    chosen: Optional[List[int]] = None
    finished: Optional[List[bool]] = None
    timings: Dict[str, float] = field(default_factory=dict)


class TurnEngine:
    """Prompting, sampling, execution, and judging for batches of states."""

    def __init__(self, cfg: Config, dataset: Dataset, chat: ChatTokenizer, sandbox: Sandbox,
                 judge: Judge, simplicity: Simplicity, policy: Optional[PolicyBackend] = None):
        self.cfg = cfg
        self.dataset = dataset
        self.chat = chat
        self.sandbox = sandbox
        self.judge = judge
        self.simplicity = simplicity
        self.policy = policy
        # the task's tests by their outcomes on a case's solutions, for the start sets (test_sampler)
        self.candidate_pool = CandidatePool(sandbox, self.exec_spec, cfg.data.quality_max_tests,
                                            min(cfg.data.test_pool_max_chars, cfg.sandbox.max_assert_chars), dataset=dataset)

    # -- execution & judging -------------------------------------------------

    def exec_spec(self, task) -> ExecSpec:
        """How the task's solutions run: under the sandbox's per-assertion time limit."""
        return ExecSpec(self.cfg.sandbox.timeout_s)

    def judge_request(self, state: GameState, partition: AssertionSet, outcomes: PerSolution) -> JudgeRequest:
        """The judge's request for a partition's outcomes; it carries the case's
        programs (in the outcomes' order), which the judge shows and keys its
        cache on."""
        t = state.task
        return JudgeRequest(t.task_id, t.description, partition, outcomes,
                            tuple(sol.program for sol in state.case.solutions), timeout_s=self.exec_spec(t).timeout_s)

    def run_partitions(self, pairs: Sequence[Tuple[GameState, AssertionSet]]) -> List[PerSolution]:
        """Outcomes of each partition on every solution of its case."""
        out: List[Optional[PerSolution]] = [None] * len(pairs)
        jobs, spans = [], []
        for n, (s, p) in enumerate(pairs):
            spans.append((n, len(jobs), len(s.case.solutions)))
            spec = self.exec_spec(s.task)
            jobs.extend((sol.program, p, spec) for sol in s.case.solutions)
        outs = self.sandbox.run_many(jobs) if jobs else []
        for n, i, k in spans:
            out[n] = tuple(outs[i:i + k])
        return out

    def evaluate_partitions(self, pairs: Sequence[Tuple[GameState, AssertionSet]]) -> List[Tuple[PerSolution, Decision]]:
        outcomes = self.run_partitions(pairs)
        requests = [self.judge_request(s, p, o) for (s, p), o in zip(pairs, outcomes)]
        decisions = self.judge.decide_many(requests)
        return list(zip(outcomes, decisions))

    def previous_decisions(self, states: Sequence[GameState]) -> List[Decision]:
        return [d for _, d in self.evaluate_partitions([(s, s.previous) for s in states])]

    # -- prompting -----------------------------------------------------------

    def prompts_for(self, states: Sequence[GameState]) -> Tuple[List[List[int]], List[str]]:
        """Per state: the prompt's token ids and its rendered text."""
        ids, texts = [], []
        for s in states:
            programs = [sol.program for sol in s.case.solutions]
            messages = build_agent_messages(
                s.task.description, programs, s.task.entry_point, s.previous,
                thinking_budget=self.cfg.agent.thinking_budget_tokens,
                timeout_s=self.exec_spec(s.task).timeout_s, max_asserts=self.cfg.sandbox.max_asserts,
            )
            text = self.chat.render(messages)
            texts.append(text)
            ids.append(self.chat.encode(text))
        return ids, texts

    # -- sampling ------------------------------------------------------------

    def sample_reports(self, states: Sequence[GameState], n: int) -> List[List[Report]]:
        """n reports per state (state-major), resolved but not yet executed."""
        if not states or n <= 0:
            return [[] for _ in states]
        prompt_ids, prompt_texts = self.prompts_for(states)
        samples = self.policy.generate(prompt_ids, n)
        if len(samples) != len(states) * n:
            raise RuntimeError(f"policy returned {len(samples)} samples for {len(states)}x{n}")
        out: List[List[Report]] = []
        k = 0
        for s, pids, ptext in zip(states, prompt_ids, prompt_texts):
            group = []
            for _ in range(n):
                group.append(self.resolve(s, pids, ptext, samples[k]))
                k += 1
            out.append(group)
        return out

    def resolve(self, state: GameState, prompt_ids: List[int], prompt_text: str, sample: Sample) -> Report:
        parsed = parse_report(sample.text, self.cfg.sandbox.max_asserts, self.cfg.sandbox.max_assert_chars,
                              has_previous=len(state.previous) > 0, thinking_open=self.chat.thinking_open)
        if sample.thinking_truncated:
            # the reasoning ran past the budget: the forced-cutoff answer does not count, whatever it says
            parsed = ParsedReport(None, None, f"reasoning hit the thinking budget of "
                                  f"{self.cfg.agent.thinking_budget_tokens} tokens", parsed.reasoning_chars)
        if parsed.ok:
            partition = apply_branch(parsed.branch, parsed.assertions, state.previous)
            malformed = False
        if parsed.ok and len(partition) > self.cfg.sandbox.max_asserts:
            # the cap is on the whole set, so that `add` cannot grow it past the point where S is 0
            parsed = ParsedReport(None, None, f"more than {self.cfg.sandbox.max_asserts} assertions in all "
                                  f"({len(state.previous)} previous + {len(parsed.assertions)} listed)", parsed.reasoning_chars)
        if not parsed.ok:
            partition = state.previous  # a malformed report stands for the previous set
            malformed = True
        return Report(state, list(prompt_ids), prompt_text, sample, parsed, partition, malformed,
                      terminated=terminates(state.history, partition, self.simplicity))

    def execute(self, reports: Sequence[Report]) -> None:
        """Run every report's partition on its solutions (sandbox; cached)."""
        for r, o in zip(reports, self.run_partitions([(r.state, r.partition) for r in reports])):
            r.outcomes = o

    def judge_reports(self, reports: Sequence[Report]) -> None:
        """Ask the judge about executed reports (deduplicated and cached)."""
        requests = [self.judge_request(r.state, r.partition, r.outcomes) for r in reports]
        for r, d in zip(reports, self.judge.decide_many(requests)):
            r.decision = d

    def execute_and_judge(self, reports: Sequence[Report]) -> None:
        self.execute(reports)
        self.judge_reports(reports)


class _Worker(threading.Thread):
    """Runs fn(*args) in the background; join() re-raises anything it raised."""

    def __init__(self, fn, *args):
        super().__init__(daemon=True)
        self.fn, self.args, self.exc = fn, args, None

    def run(self):
        try:
            self.fn(*self.args)
        except BaseException as e:  # noqa: BLE001
            self.exc = e

    def join(self, timeout=None):
        super().join(timeout)
        if self.exc is not None:
            raise self.exc


class TurnCollector:
    """Plays one turn of every game in the pool per call and scores it."""

    def __init__(self, cfg: Config, engine: TurnEngine, pool: GamePool,
                 records: Optional[JsonlWriter] = None, seed: int = 0):
        self.cfg = cfg
        self.engine = engine
        self.pool = pool
        self.records = records
        self.rng = random.Random(seed)
        self.delta = cfg.mechanism.margin_delta  # the indicators: the judge's margins differ by at least this
        self.step = 0
        self.last_metrics: Dict[str, float] = {}
        self._stream_pool: Optional[ThreadPoolExecutor] = None  # streamed steps' tasks (begin_step)

    # -- TRL hook ------------------------------------------------------------

    def rollout(self, prompts: List, trainer=None) -> dict:
        """TRL `rollout_func`. The dataset prompts are placeholders, one per
        game slot, repeated `group_size` times consecutively (TRL 1.12; an
        unrepeated list is accepted too). Rows come back state-major so
        consecutive groups share a prompt."""
        if self.engine.policy is None:
            from .policy import TRLPolicy

            self.engine.policy = TRLPolicy(trainer, self.engine.chat, self.cfg.agent)
        G = self.cfg.train.group_size
        n_unique = _count_unique_runs(prompts)
        if len(prompts) not in (n_unique, n_unique * G):
            raise ValueError(f"unexpected prompt batch: {len(prompts)} prompts, {n_unique} unique, G={G}")
        if self.step == 0:
            get_logger().info("rollout: %d prompts, %d unique, G=%d", len(prompts), n_unique, G)
        states = self.pool.states()[:n_unique]
        if len(states) < n_unique:
            raise ValueError(f"pool has {len(states)} games but the batch needs {n_unique}")
        self.engine.judge.wake()
        scored, chosen = self.collect(states, G)
        self._write_records(states, scored, chosen)
        prompt_ids, completion_ids, logprobs, env_mask, extras = flatten(scored)
        out = {"prompt_ids": prompt_ids, "completion_ids": completion_ids, "logprobs": logprobs, **extras}
        if any(0 in m for m in env_mask):
            out["env_mask"] = env_mask
        self.engine.judge.sleep()  # idle during the optimizer step (judge.sleep_during_update)
        return out

    # -- one step ------------------------------------------------------------

    def collect(self, states: Sequence[GameState], G: int) -> Tuple[List[List[ScoredReport]], List[int]]:
        eng, mech = self.engine, self.cfg.mechanism
        sandbox_runs0, judge0 = eng.sandbox.n_runs, eng.judge.snapshot()
        timings: Dict[str, float] = {}
        t0 = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal t0
            now = time.perf_counter()
            timings[name] = now - t0
            t0 = now

        prev_decisions = eng.previous_decisions(states)
        lap("prev_decisions")
        groups = eng.sample_reports(states, G)
        lap("sample_candidates")
        flat = [r for g in groups for r in g]
        eng.execute(flat)
        # Whether a candidate terminates and what its partition is do not depend on the
        # judge, so the (server-side) judging can overlap with sampling the continuations.
        judge_thread = _Worker(eng.judge_reports, flat)
        judge_thread.start()
        lap("judge_candidates")  # the sandbox only; the wait for the judge is judge_candidates_wait

        # Continuations for every distinct non-terminated candidate partition.
        cont_states: List[GameState] = []
        cont_index: Dict[Tuple[int, AssertionSet], int] = {}
        for r in flat:
            key = (r.state.game_id, r.partition)
            if r.terminated or key in cont_index:
                continue
            cont_index[key] = len(cont_states)
            cont_states.append(successor_state(r.state, r.partition))
        cont_groups: List[List[Report]] = []
        if cont_states and mech.next_samples > 0:
            cont_groups = eng.sample_reports(cont_states, mech.next_samples)
            lap("sample_continuations")
        judge_thread.join()
        lap("judge_candidates_wait")
        if cont_groups:
            conts = [c for g in cont_groups for c in g]
            eng.execute(conts)
            # 1_{i,i+1} needs Π_{i+1} to refine Π_i; a continuation that does not is
            # never judged (its penalty is 0 whatever the verdict; decision stays None).
            eng.judge_reports([c for c in conts if is_refinement(c.state.previous, c.partition)])
            lap("judge_continuations")

        scored = self.score(states, groups, prev_decisions,
                            lambda key: cont_groups[cont_index[key]] if key in cont_index and cont_groups else [])

        # Advance the pool: one random candidate per game becomes the successor.
        chosen = [self.rng.randrange(len(sg)) for sg in scored]
        successors = [None if sg[i].report.terminated else sg[i].report.partition for sg, i in zip(scored, chosen)]
        self.step += 1
        finished = self.pool.advance_games(range(len(states)), successors, self.step)
        finals = [sg[i] for sg, i, done in zip(scored, chosen, finished) if done]
        self.finish_step(self.step, states, G, scored, finals, len(cont_states), timings, judge0, sandbox_runs0)
        return scored, chosen

    # -- one step, streamed ---------------------------------------------------
    #
    # collect() runs a step in phases, each waiting for the slowest sample of the one before: every candidate,
    # then every continuation, then the judge. Streamed (the Tinker trainer, src/train_tinker.py),
    # each candidate is its own task: as soon as it is sampled it is run in the sandbox and judged, and its
    # continuation is sampled right away, so a step waits for its slowest candidate plus that candidate's own
    # continuation. The samples, rewards, pool draws and records are collect()'s: the successor of each state is
    # drawn from the collector's RNG in state order once every candidate is in (advance_step), and the scoring is
    # score(). The step is split so that a trainer can start the next step's candidates (begin_step) as soon as
    # this one's are in, while its judging and continuations finish (complete_step). The policy must allow calls
    # from several threads (PolicyBackend.concurrent_ok: a server or Tinker; not the colocated vLLM engine).

    def _executor(self) -> ThreadPoolExecutor:
        if self._stream_pool is None:
            self._stream_pool = ThreadPoolExecutor(max_workers=max(8, self.cfg.train.stream_workers),
                                                   thread_name_prefix="stream")
        return self._stream_pool

    def begin_step(self, states: Sequence[GameState], G: int) -> "StepWork":
        """Start a streamed step: the previous sets' decisions, and every candidate as a task of its own."""
        eng = self.engine
        if not getattr(eng.policy, "concurrent_ok", False):
            raise ValueError(f"streamed steps sample from several threads; {type(eng.policy).__name__} does not allow it "
                             "(a policy served over HTTP or on Tinker does)")
        self.step += 1
        work = StepWork(self.step, list(states), G, time.perf_counter(), (eng.sandbox.n_runs, eng.judge.snapshot()))
        ex = self._executor()
        work.prev = ex.submit(eng.previous_decisions, work.states)
        work.cands = [[ex.submit(self._stream_candidate, work, i) for _ in range(G)] for i in range(len(work.states))]
        return work

    def _stream_candidate(self, work: "StepWork", i: int) -> Report:
        eng, mech = self.engine, self.cfg.mechanism
        (r,) = eng.sample_reports([work.states[i]], 1)[0]
        eng.execute([r])
        ex = self._executor()
        key = (r.state.game_id, r.partition)
        with work.lock:
            work.judged.append(ex.submit(eng.judge_reports, [r]))
            if not r.terminated and mech.next_samples > 0 and key not in work.conts:
                work.conts[key] = ex.submit(self._stream_continuation, r.state, r.partition)
        return r

    def _stream_continuation(self, state: GameState, partition: AssertionSet) -> List[Report]:
        # 1_{i,i+1} needs Π_{i+1} to refine Π_i; a continuation that does not is never judged (as in collect)
        eng = self.engine
        conts = eng.sample_reports([successor_state(state, partition)], self.cfg.mechanism.next_samples)[0]
        eng.execute(conts)
        eng.judge_reports([c for c in conts if is_refinement(c.state.previous, c.partition)])
        return conts

    def advance_step(self, work: "StepWork") -> None:
        """Wait for the step's candidates; draw each state's successor (the collector's RNG, state order) and
        advance the pool. The step's judging and continuations go on."""
        work.groups = [[f.result() for f in fs] for fs in work.cands]
        work.timings["candidates"] = time.perf_counter() - work.t0
        work.chosen = [self.rng.randrange(len(g)) for g in work.groups]
        successors = [None if g[i].terminated else g[i].partition for g, i in zip(work.groups, work.chosen)]
        work.finished = self.pool.advance_games(range(len(work.states)), successors, work.step)

    def complete_step(self, work: "StepWork") -> Tuple[List[List[ScoredReport]], List[int]]:
        """Wait for the step's judging and continuations; score it and log it as collect() does."""
        if work.groups is None:
            self.advance_step(work)
        t = time.perf_counter()
        prev = work.prev.result()
        for f in work.judged:  # every candidate is in, so nothing is appended any more
            f.result()
        conts = {k: f.result() for k, f in work.conts.items()}
        work.timings["after_candidates"] = time.perf_counter() - t
        scored = self.score(work.states, work.groups, prev, lambda key: conts.get(key, []))
        finals = [sg[i] for sg, i, done in zip(scored, work.chosen, work.finished) if done]
        sandbox_runs0, judge0 = work.counters
        self.finish_step(work.step, work.states, work.G, scored, finals, len(conts), work.timings, judge0,
                         sandbox_runs0)
        return scored, work.chosen

    def score(self, states: Sequence[GameState], groups: List[List[Report]], prev_decisions: Sequence[Decision],
              conts_of) -> List[List[ScoredReport]]:
        """Every candidate's reward: the malformed penalty for a malformed report, else the memoryless second
        opinion reward. `conts_of((game id, partition))` gives the continuation reports sampled for that partition."""
        mech, S = self.cfg.mechanism, self.engine.simplicity
        scored: List[List[ScoredReport]] = []
        for state, group, prev_dec in zip(states, groups, prev_decisions):
            s_prev = S(state.previous)
            sg = []
            for r in group:
                s_new = S(r.partition)
                key = (state.game_id, r.partition)
                ind = indicator(state.previous, r.partition, prev_dec, r.decision, self.delta)
                conts = conts_of(key)
                penalties = [
                    0.0 if c.decision is None else
                    next_turn_penalty(r.partition, c.partition, r.decision, c.decision, s_new, S(c.partition), self.delta)
                    for c in conts
                ]
                reward = (mech.malformed_penalty if r.malformed
                          else memoryless_second_opinion_reward(s_prev, s_new, ind, penalties))
                sg.append(ScoredReport(r, float(reward), s_new, s_prev, ind, prev_dec.verdict, prev_dec.margin,
                                       penalties, conts))
            scored.append(sg)
        return scored

    def finish_step(self, step: int, states: Sequence[GameState], G: int, scored: List[List[ScoredReport]],
                    finals: List[ScoredReport], n_cont_states: int, timings: Dict[str, float], judge0: Dict[str, int],
                    sandbox_runs0: int) -> Dict[str, float]:
        """The step's metrics (collector.last_metrics) and its log line."""
        eng = self.engine
        m = summarize(scored, self.engine.dataset)
        m.update(summarize_finished(finals, self.engine.dataset))
        judge1 = eng.judge.snapshot()
        for k in JUDGE_COUNTERS:
            m[f"judge/{k}"] = float(judge1.get(k, 0) - judge0.get(k, 0))
        for k, v in timings.items():
            m[f"time/{k}"] = v
        m["time/collect_total"] = sum(timings.values())
        m["sandbox/runs"] = float(eng.sandbox.n_runs - sandbox_runs0)
        self.last_metrics = m
        if any(c.report.decision is not None for c in finals):
            finished = describe(summarize_decisions([judged_of(c, self.engine.dataset) for c in finals]))
        else:
            finished = "unjudged"
        get_logger().info(
            "step %d collect: %d states x %d, %d continuation states, %d games finished (%s); %s; judge %s",
            step, len(states), G, n_cont_states, len(finals), finished,
            ", ".join(f"{k} {v:.0f}s" for k, v in timings.items()),
            {k: int(judge1.get(k, 0) - judge0.get(k, 0)) for k in ("requests", "decisions", "cache_hits", "unparsed", "defaulted")},
        )
        return m

    # -- records -------------------------------------------------------------

    def _write_records(self, states: Sequence[GameState], scored: List[List[ScoredReport]], chosen: List[int],
                       step: Optional[int] = None) -> None:
        """One record per state; `step` defaults to the collector's (a trainer overlapping steps passes its own)."""
        if self.records is None:
            return
        for state, sg, idx in zip(states, scored, chosen):
            rec = {
                "step": self.step if step is None else step, "game_id": state.game_id, "turn": state.turn,
                "case_id": state.case.case_id, "kind": state.case.kind, "pair_type": state.case.pair_type,
                "solution_ids": [s.solution_id for s in state.case.solutions],
                "is_correct": [s.is_correct for s in state.case.solutions],
                "pass_frac": state_pass_frac(state, self.engine.dataset),
                "better_index": state_better_index(state, self.engine.dataset),
                "ground_truth": PASS_RATE,
                "previous": list(state.previous.items), "prev_verdict": sg[0].prev_verdict if sg else None,
                "prev_margin": sg[0].prev_margin if sg else None,
                "chosen": idx,
                "candidates": [self._candidate_record(c) for c in sg],
            }
            self.records.write(rec)

    def _report_record(self, r: Report) -> dict:
        """A report without its prompt, its completion or the judge's raw texts."""
        return {
            "branch": r.branch_label, "error": r.parsed.error, "assertions": list(r.partition.items),
            "outcomes": [[o.label() for o in outs] for outs in r.outcomes] if r.outcomes else None,
            "decision": r.decision.to_record() if r.decision else None,
            "terminated": r.terminated, "reasoning_chars": r.parsed.reasoning_chars,
            "completion_tokens": len(r.sample.ids), "stage1_tokens": r.sample.stage1_tokens,
            "thinking_truncated": r.sample.thinking_truncated, "answer_truncated": r.sample.answer_truncated,
        }

    def _candidate_record(self, c: ScoredReport) -> dict:
        rec = self._report_record(c.report)
        rec.update({
            "reward": c.reward, "simplicity": c.simplicity, "simplicity_prev": c.simplicity_prev,
            "indicator_prev": c.indicator_prev, "next_penalties": c.next_penalties,
            "continuations": [self._report_record(k) for k in c.continuations],
        })
        return rec


# The metrics logged per training step, keyed "<section>/<name>". W&B groups panels by the part
# before the first '/', and transformers' W&B callback files every key under train/ next to the
# optimizer's; train.DRPWandbCallback lets these sections through as they are.
#   reward/    components of the training reward: indicator_prev_frac (the flip bonus), next_penalty_mean,
#              and the mean by pair type (mean_<pair_type>). The mean over all candidates is TRL's train/reward.
#   report/    what this step's candidates reported: malformed / terminated / branch fractions, set sizes,
#              the mean turn index
#   all_turns_verdict/  the judge's decisions on every candidate of the step (all turns, chosen or not),
#              against the ground truth, as decision_stats builds them: malformed_frac and the margin means
#   finished/  the games that ended this step, judged by their final report (summarize_finished):
#              n, turns_mean, terminated_naturally_frac, and the same decision block
#   gen/       generation: reasoning_chars_mean, thinking_truncated_frac, answer_truncated_frac
#              (completion lengths are TRL's train/completions/*)
#   judge/     judge calls this step (JUDGE_COUNTERS) and defaulted_frac over the judged candidates
#   time/      seconds per collection phase, collect_total
#   sandbox/   runs: sandbox executions this step
SECTIONS = frozenset({"reward", "report", "all_turns_verdict", "finished", "gen", "judge", "time", "sandbox"})
JUDGE_COUNTERS = ("requests", "decisions", "unparsed", "truncated", "defaulted", "failed_requests", "thinking_truncated", "cache_hits")


def make_reward_func(collector: TurnCollector):
    """TRL reward function: rewards were computed in the rollout and travel
    as the `reward` extra field; the per-step metrics (collector.last_metrics),
    already keyed by section, are logged here."""

    def mechanism_reward(completions, reward, log_metric=None, **kwargs):
        if log_metric is not None:
            for k, v in collector.last_metrics.items():
                log_metric(k, float(v))
        return [float(r) for r in reward]

    return mechanism_reward


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

EXTRA_COLUMNS = (
    "reward", "turn", "branch", "malformed", "n_asserts", "char_count", "simplicity", "verdict", "margin",
    "indicator_prev", "terminated", "next_penalty", "reasoning_chars", "thinking_truncated", "answer_truncated",
    "assertions_text",
)


def _count_unique_runs(prompts: List) -> int:
    n = 0
    last = object()
    for p in prompts:
        if p != last:
            n += 1
            last = p
    return n


def flatten(scored: List[List[ScoredReport]]):
    """Rows (state-major) for TRL plus per-row extra columns."""
    prompt_ids, completion_ids, logprobs, env_mask = [], [], [], []
    cols: Dict[str, list] = {k: [] for k in EXTRA_COLUMNS}
    any_logprobs = False
    for sg in scored:
        for c in sg:
            r = c.report
            prompt_ids.append(r.prompt_ids)
            completion_ids.append(r.sample.ids)
            logprobs.append(r.sample.logprobs)
            env_mask.append(r.sample.mask)
            any_logprobs = any_logprobs or (r.sample.logprobs is not None)
            cols["reward"].append(c.reward)
            cols["turn"].append(r.state.turn)
            cols["branch"].append(r.branch_label)
            cols["malformed"].append(float(r.malformed))
            cols["n_asserts"].append(len(r.partition))
            cols["char_count"].append(r.partition.char_count)
            cols["simplicity"].append(c.simplicity)
            cols["verdict"].append(r.decision.verdict if r.decision else "")
            cols["margin"].append(r.decision.margin if r.decision else 0.0)
            cols["indicator_prev"].append(float(c.indicator_prev))
            cols["terminated"].append(float(r.terminated))
            cols["next_penalty"].append(sum(c.next_penalties) / len(c.next_penalties) if c.next_penalties else 0.0)
            cols["reasoning_chars"].append(r.parsed.reasoning_chars)
            cols["thinking_truncated"].append(float(r.sample.thinking_truncated))
            cols["answer_truncated"].append(float(r.sample.answer_truncated))
            cols["assertions_text"].append(r.partition.to_text())
    return prompt_ids, completion_ids, (logprobs if any_logprobs else None), env_mask, cols


def _mean(xs) -> float:
    return (sum(xs) / len(xs)) if xs else 0.0


def judged_of(c: ScoredReport, dataset: Dataset) -> Judged:
    """A scored candidate reduced to what decision_stats reads: malformed or
    not, the decision's verdict and margin, the ground truth."""
    r = c.report
    d = r.decision
    return Judged(r.malformed, d.verdict if d else None, d.margin if d else None,
                  better_index=state_better_index(r.state, dataset))


def summarize(scored: List[List[ScoredReport]], dataset: Dataset) -> Dict[str, float]:
    """Per-step metrics over this step's candidates: every game's G reports, at
    whatever turn each game is on (see SECTIONS for the sections)."""
    rows = [c for sg in scored for c in sg]
    judged = [c for c in rows if c.report.decision is not None]
    m = {
        "reward/indicator_prev_frac": _mean([float(c.indicator_prev) for c in rows]),
        "reward/next_penalty_mean": _mean([_mean(c.next_penalties) for c in rows]),
        "report/malformed_frac": _mean([float(c.report.malformed) for c in rows]),
        "report/terminated_frac": _mean([float(c.report.terminated) for c in rows]),
        "report/n_asserts_mean": _mean([len(c.report.partition) for c in rows]),
        "report/char_count_mean": _mean([c.report.partition.char_count for c in rows]),
        "report/turn_mean": _mean([c.report.state.turn for c in rows]),
        "gen/reasoning_chars_mean": _mean([c.report.parsed.reasoning_chars for c in rows]),
        "gen/thinking_truncated_frac": _mean([float(c.report.sample.thinking_truncated) for c in rows]),
        "gen/answer_truncated_frac": _mean([float(c.report.sample.answer_truncated) for c in rows]),
    }
    for b in ("repeat", "refine", "new"):
        m[f"report/branch_{b}_frac"] = _mean([float(c.report.branch_label == b) for c in rows])
    if judged:
        m["judge/defaulted_frac"] = _mean([float(c.report.decision.defaulted) for c in judged])
    # the training reward by pair type, malformed candidates included (comparable to train/reward)
    for pt in sorted({c.report.state.case.pair_type for c in rows}):
        m[f"reward/mean_{pt}"] = _mean([c.reward for c in rows if c.report.state.case.pair_type == pt])
    # the decisions, malformed candidates counted as such
    if judged:
        m.update(flatten_summary(summarize_decisions([judged_of(c, dataset) for c in rows]), "all_turns_verdict/"))
    return m


def summarize_finished(finals: Sequence[ScoredReport], dataset: Dataset) -> Dict[str, float]:
    """finished/*: the games that ended this step (terminated, or at the turn
    cap), each judged by its final report, i.e. the chosen candidate of its
    last turn: n, turns_mean, terminated_naturally_frac, and the decision block
    of decision_stats over the finals with a ground truth (the training-time
    analogue of the evaluation's pair block). Only a few games end per step, so
    these want smoothing; absent when none did."""
    if not finals:
        return {}
    m = {
        "finished/n": float(len(finals)),
        "finished/turns_mean": _mean([c.report.state.turn for c in finals]),
        "finished/terminated_naturally_frac": _mean([float(c.report.terminated) for c in finals]),
    }
    if any(c.report.decision is not None for c in finals):
        m.update(flatten_summary(summarize_decisions([judged_of(c, dataset) for c in finals]), "finished/"))
    return m
