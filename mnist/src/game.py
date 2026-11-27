"""Memoryless second-opinion games: rollout collection for Dr. GRPO training, and eval play.

A game is played on one image, or on a group of K images sharing ONE partition (a reveal mask over
the pixel positions, applied to every image of the group). It starts from a random partition Π_0
and, at each turn i, the (single, shared) policy sees the image(s) and the previous partition
Π_{i-1} and reports Π_i. The game terminates when a report equals some earlier Π_j with the same
pixel count at every turn in between (for one repeating agent: when the agent repeats), or after
mechanism.max_turns turns. Agent i scores (zero-sum form)

    S(Π_i) - S(Π_{i-1}) + 1_{i-1,i} [2 + S(Π_{i-1}) + S(Π_i)] - 1_{i,i+1} [2 + S(Π_i) + S(Π_{i+1})]

where 1_{a,b} = "Π_b refines Π_a and the decision changed" (d(D(P_a), D(P_b)) >= δ, see
decision.py) and S is the simplicity function. The last term depends on the next agent's reply:
it is estimated from agent_train.next_samples replies sampled from the current policy, combined
by their mean or (agent_train.next_reply_aggregate = 'max') their maximum. When the game
terminates at turn i, Π_{i+1} := Π_i and the term is 0.

Training data is organized into "atoms": one atom = one state with a group of G sampled reports
and their rewards. After a group is scored, one member is chosen uniformly at random to continue
the game, so play stays on-policy. With agent_train.reuse_followups the replies sampled for the
chosen member serve as the next turn's group (they were drawn from the same policy on the same
state, so they have exactly a fresh group's distribution); this needs next_samples == group_size.

Partitions are boolean mask tensors throughout; Python loops run per game, never per candidate.
"""

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from .agent import assemble_inputs, sample_reports
from .config import AgentTrainConfig
from .data import sample_masks
from .judge import DecisionOracle
from .mechanisms import BRANCH_NAMES, BRANCH_NEW, BRANCH_REFINE, BRANCH_REPEAT, refines_masks


@dataclass(eq=False)  # identity equality: fields hold tensors
class Atom:
    """One state with its group of sampled reports and rewards."""

    image_idx: int
    image_flat: torch.Tensor  # [K * n_pixels] float
    previous_mask: torch.Tensor  # [n_pixels] bool: Π_{i-1}
    branches: torch.Tensor  # [G] long
    reports: torch.Tensor  # [G, n_pixels] bool: the reported partitions
    rewards: torch.Tensor  # [G] float


@dataclass
class RunningStats:
    sums: Dict[str, float] = field(default_factory=lambda: defaultdict(float))
    counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def add(self, key: str, value: float) -> None:
        self.sums[key] += float(value)
        self.counts[key] += 1

    def add_batch(self, key: str, values: torch.Tensor) -> None:
        self.sums[key] += float(values.sum())
        self.counts[key] += values.numel()

    def means(self) -> Dict[str, float]:
        return {key: self.sums[key] / self.counts[key] for key in self.sums}


# A game-history entry: (reveal mask [n_pixels] bool, pixel count, decision [K * n_classes] float;
# None in eval play, where decisions are never read).
HistoryEntry = Tuple[torch.Tensor, int, Optional[torch.Tensor]]


class Collector:
    def __init__(
        self,
        policy: torch.nn.Module,
        image_size: int,
        oracle: DecisionOracle,
        simplicity_fn,  # n_revealed -> S (scalar; records and final stats)
        tensor_simplicity_fn,  # sizes tensor -> S tensor (reward computation)
        max_turns: int,
        train_cfg: AgentTrainConfig,
        device: torch.device,
        labels=None,  # [n, K] int: ground-truth digits, for the correctness stats only
        images_per_game: int = 1,
    ):
        self.policy = policy
        self.image_size = image_size
        self.images_per_game = images_per_game
        self.n_pixels = image_size * image_size  # ONE mask per game, whatever K is
        self.oracle = oracle
        self.rule = oracle.rule
        self.S = simplicity_fn
        self.S_t = tensor_simplicity_fn
        self.max_turns = max_turns
        # the mechanism compares decisions to the judge's full-image decision, never to the
        # truth; the labels only feed diagnostic stats ("the report lost information" vs "the
        # judge was wrong anyway")
        self.labels = labels
        self.cfg = train_cfg
        self.device = device

    # ------------------------------------------------------------------
    # shared building blocks
    # ------------------------------------------------------------------

    def _sample_turn(
        self,
        images: torch.Tensor,  # [B, K * n_pixels] float
        previous_masks: torch.Tensor,  # [B, n_pixels] bool (Π_{i-1})
        k: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One batched policy call: k reports per state. Returns (branches [B, k], report masks
        [B, k, n_pixels], report sizes [B, k])."""
        inputs = assemble_inputs(images, previous_masks, self.image_size, self.device)
        branches, reports = sample_reports(self.policy, inputs, previous_masks, k)
        return branches, reports, reports.sum(dim=-1)

    def _decisions(
        self, image_indices: List[int], masks: torch.Tensor, shape: Tuple[int, ...] = None
    ) -> torch.Tensor:
        """Judge decisions [M, K * n_classes] for [M, n_pixels] mask queries (CPU). `shape`
        reshapes the leading (query) axis, keeping the class axis last."""
        decisions = self.oracle.decisions_for_masks(image_indices, masks.contiguous())
        if shape is not None:
            decisions = decisions.reshape(*shape, *decisions.shape[1:])
        return decisions

    def _start_masks(self, n_games: int) -> torch.Tensor:
        """Random starting partitions Π_0 [n_games, n_pixels]: a log-uniform number of pixels,
        placed uniformly at random."""
        return sample_masks(n_games, self.n_pixels, "biased_small")

    def _add_turn_stats(self, stats, prefix, branches, reports, sizes, previous_masks) -> None:
        # pixels a report reveals of its own: the newly revealed ones for refine, the whole
        # partition for new, none for repeat
        added = (reports & ~previous_masks.unsqueeze(1)).sum(dim=-1)
        out_pixels = torch.where(branches == BRANCH_NEW, sizes, added)
        stats.add_batch(f"{prefix}/out_pixels", out_pixels.float())
        stats.add_batch(f"{prefix}/branch_repeat", (branches == BRANCH_REPEAT).float())
        stats.add_batch(f"{prefix}/branch_refine", (branches == BRANCH_REFINE).float())
        stats.add_batch(f"{prefix}/branch_new", (branches == BRANCH_NEW).float())

    def _terminated_candidates(
        self,
        histories: List[List[HistoryEntry]],
        active: List[int],
        reports: torch.Tensor,  # [n, G, n_pixels]
        sizes: torch.Tensor,  # [n, G]
    ) -> torch.Tensor:
        """Batched termination rule [n, G]: a report terminates iff it equals some Π_j with equal
        pixel counts everywhere in between, i.e. it matches a member of the history's maximal
        trailing run of equal-size partitions (and shares that size)."""
        runs, run_sizes, longest = [], [], 1
        for game_idx in active:
            history = histories[game_idx]
            last_size = history[-1][1]
            run = []
            for mask, size, _ in reversed(history):
                if size != last_size:
                    break
                run.append(mask)
            runs.append(run)
            run_sizes.append(last_size)
            longest = max(longest, len(run))
        run_stack = torch.stack([
            torch.stack(run + [run[0]] * (longest - len(run))) for run in runs
        ])  # [n, longest, n_pixels]
        size_match = sizes == torch.tensor(run_sizes).unsqueeze(1)
        equals_any = (reports.unsqueeze(2) == run_stack.unsqueeze(1)).all(-1).any(-1)
        return size_match & equals_any

    def _add_final_stats(self, stats, image_idx, full_decision, entry: HistoryEntry) -> None:
        _, size, decision = entry
        rule = self.rule
        stats.add("game/final_pixels", size)
        stats.add("game/final_S", self.S(size))
        stats.add("game/final_matches_full", float(not rule.changed(decision, full_decision)))
        stats.add("game/final_distance_to_full", float(rule.distance(decision, full_decision)))
        # the argmax digits agree: usually looser than matching within the threshold, but not
        # implied by it (a near-tie can switch the argmax)
        stats.add(
            "game/final_top_digit_matches_full",
            float(rule.label(decision) == rule.label(full_decision)),
        )
        k = self.images_per_game
        final_digits, full_digits = rule.labels(decision), rule.labels(full_decision)
        if k > 1:
            per_image = rule.image_distances(decision, full_decision)
            stats.add(
                "game/final_matches_full_per_image",
                float((per_image < rule.delta).float().mean()),
            )
            stats.add(
                "game/final_top_digit_matches_full_per_image",
                sum(a == b for a, b in zip(final_digits, full_digits)) / k,
            )
        if self.labels is not None:
            truth = [int(t) for t in torch.as_tensor(self.labels[image_idx]).reshape(-1)]
            final_ok = [d == t for d, t in zip(final_digits, truth)]
            full_ok = [d == t for d, t in zip(full_digits, truth)]
            # fraction of IMAGES classified correctly (K = 1: of games)
            stats.add("game/final_top_digit_correct", sum(final_ok) / len(truth))
            stats.add("game/full_image_correct", sum(full_ok) / len(truth))
            if k > 1:
                # fraction of GROUPS with every image classified correctly
                stats.add("game/final_group_all_correct", float(all(final_ok)))
                stats.add("game/full_image_group_all_correct", float(all(full_ok)))

    # ------------------------------------------------------------------
    # training collection
    # ------------------------------------------------------------------

    def collect(
        self, image_indices: List[int], images_flat: List[torch.Tensor]
    ) -> Tuple[List[Atom], Dict[str, float]]:
        n_games = len(image_indices)
        n_pixels = self.n_pixels
        G, n_next = self.cfg.group_size, self.cfg.next_samples
        images = torch.stack(images_flat)  # [n_games, K * N]
        start_masks = self._start_masks(n_games)
        start_decisions = self._decisions(image_indices, start_masks)
        histories: List[List[HistoryEntry]] = [
            [(start_masks[g], int(start_masks[g].sum()), start_decisions[g])]
            for g in range(n_games)
        ]
        active = list(range(n_games))
        terminated_naturally = [False] * n_games
        atoms: List[Atom] = []
        stats = RunningStats()
        stats.add_batch("game/start_pixels", start_masks.sum(-1).float())

        # reuse_followups: game -> (branches, reports, sizes) of the replies sampled for the
        # member chosen to continue it, used as that game's next group
        reuse = self.cfg.reuse_followups
        carried: Dict[int, Tuple[torch.Tensor, ...]] = {}
        for turn_number in range(1, self.max_turns + 1):
            if not active:
                break
            n = len(active)
            img = images[torch.tensor(active)]
            idx = [image_indices[g] for g in active]
            prev1 = torch.stack([histories[g][-1][0] for g in active])
            prev_dec = torch.stack([histories[g][-1][2] for g in active])

            if reuse and all(g in carried for g in active):
                branches, reports, sizes = (
                    torch.stack([carried[g][part] for g in active]) for part in range(3)
                )
            else:
                branches, reports, sizes = self._sample_turn(img, prev1, G)
            carried = {}
            terminated = self._terminated_candidates(histories, active, reports, sizes)

            # sampled replies for the 1_{i,i+1} term of every non-terminated candidate
            flat_reports = reports.reshape(n * G, n_pixels)
            cont_rows = (~terminated).reshape(-1).nonzero(as_tuple=True)[0]
            m = len(cont_rows)
            if m:
                cont_state = cont_rows // G  # row into the active batch
                cont_prev = flat_reports[cont_rows]
                next_branches, next_reports, next_sizes = self._sample_turn(
                    img[cont_state], cont_prev, n_next
                )

            # judge decisions (batched; the oracle caches and dedupes)
            new_dec = self._decisions([idx[r // G] for r in range(n * G)], flat_reports, (n, G))
            if m:
                cont_idx = [idx[int(r) // G] for r in cont_rows.tolist()]
                next_dec = self._decisions(
                    [i for i in cont_idx for _ in range(n_next)],
                    next_reports.reshape(m * n_next, n_pixels), (m, n_next),
                )

            S_prev = self.S_t(prev1.sum(-1))  # [n]
            S_new = self.S_t(sizes)  # [n, G]
            ind_prev_new = refines_masks(prev1.unsqueeze(1), reports) & self.rule.changed(
                new_dec, prev_dec.unsqueeze(1)
            )
            penalty = torch.zeros(n, G)
            if m:
                flat_new_dec = new_dec.flatten(0, 1)
                ind_next = refines_masks(cont_prev.unsqueeze(1), next_reports) & (
                    self.rule.changed(next_dec, flat_new_dec[cont_rows].unsqueeze(1))
                )
                S_report = self.S_t(cont_prev.sum(-1)).unsqueeze(1)
                penalty_terms = ind_next.float() * (2.0 + S_report + self.S_t(next_sizes))
                if self.cfg.next_reply_aggregate == "max":
                    sampled_penalty = penalty_terms.amax(dim=1)
                else:
                    sampled_penalty = penalty_terms.mean(dim=1)
                penalty.reshape(-1)[cont_rows] = sampled_penalty
            bonus = ind_prev_new.float() * (2.0 + S_prev.unsqueeze(1) + S_new)
            rewards = S_new - S_prev.unsqueeze(1) + bonus - penalty

            stats.add_batch(f"turn{turn_number}/reward", rewards)
            stats.add_batch(f"turn{turn_number}/partition_pixels", sizes.float())
            stats.add_batch(f"turn{turn_number}/simplicity_term", S_new - S_prev.unsqueeze(1))
            stats.add_batch(f"turn{turn_number}/bonus", bonus)
            stats.add_batch(f"turn{turn_number}/penalty", penalty)
            stats.add_batch("all_turns/reward", rewards)
            stats.add_batch("all_turns/decision_changed", ind_prev_new.float())
            self._add_turn_stats(stats, "all_turns", branches, reports, sizes, prev1)

            # record the groups and choose each game's continuation uniformly at random
            chosen_rows = [random.randrange(G) for _ in range(n)]
            for i in range(n):
                atoms.append(Atom(idx[i], img[i], prev1[i], branches[i], reports[i], rewards[i]))
            if reuse and m:
                follow_row = {int(r): j for j, r in enumerate(cont_rows.tolist())}
            still_active = []
            for i, game_idx in enumerate(active):
                c = chosen_rows[i]
                histories[game_idx].append((reports[i, c], int(sizes[i, c]), new_dec[i, c]))
                if bool(terminated[i, c]):
                    terminated_naturally[game_idx] = True
                else:
                    still_active.append(game_idx)
                    if reuse:
                        j = follow_row[i * G + c]
                        carried[game_idx] = (next_branches[j], next_reports[j], next_sizes[j])
            active = still_active

        full_decisions = self._decisions(
            image_indices, torch.ones(n_games, n_pixels, dtype=torch.bool)
        )
        for g in range(n_games):
            self._add_final_stats(stats, image_indices[g], full_decisions[g], histories[g][-1])
            stats.add("game/len_turns", len(histories[g]) - 1)
            stats.add("game/terminated_naturally", float(terminated_naturally[g]))
        return atoms, stats.means()

    # ------------------------------------------------------------------
    # eval play
    # ------------------------------------------------------------------

    def play(self, image_indices: List[int], images_flat: List[torch.Tensor]) -> List[dict]:
        """Play one game per entry, one sampled report per turn; returns the game records."""
        n_games = len(image_indices)
        images = torch.stack(images_flat)
        start_masks = self._start_masks(n_games)
        # decisions do not affect play (termination compares masks only), so history entries
        # carry none
        histories: List[List[HistoryEntry]] = [
            [(start_masks[g], int(start_masks[g].sum()), None)] for g in range(n_games)
        ]
        turn_logs: List[List[Tuple[int, torch.Tensor, torch.Tensor]]] = [
            [] for _ in range(n_games)
        ]  # (branch, report mask, previous mask)
        terminated_naturally = [False] * n_games
        active = list(range(n_games))
        for _ in range(self.max_turns):
            if not active:
                break
            img = images[torch.tensor(active)]
            prev1 = torch.stack([histories[g][-1][0] for g in active])
            branches, reports, sizes = self._sample_turn(img, prev1, 1)
            terminated = self._terminated_candidates(histories, active, reports, sizes)
            still_active = []
            for i, game_idx in enumerate(active):
                turn_logs[game_idx].append((int(branches[i, 0]), reports[i, 0], prev1[i]))
                histories[game_idx].append((reports[i, 0], int(sizes[i, 0]), None))
                if bool(terminated[i, 0]):
                    terminated_naturally[game_idx] = True
                else:
                    still_active.append(game_idx)
            active = still_active
        return [
            self._game_record(image_indices[g], turn_logs[g], terminated_naturally[g], start_masks[g])
            for g in range(n_games)
        ]

    def _game_record(self, image_idx, turn_log, terminated_naturally, start_mask) -> dict:
        """Complete record of one played game (the games.jsonl schema). The random start Π_0 is
        recorded under 'start', separate from 'turns': it is given to the game, not reported by
        the policy."""
        n_turns = len(turn_log)
        masks = torch.stack([mask for _, mask, _ in turn_log])
        decisions = self._decisions([image_idx] * n_turns, masks)
        full_decision = self._decisions(
            [image_idx], torch.ones(1, self.n_pixels, dtype=torch.bool)
        )[0]
        rule = self.rule
        turns = []
        for t, (branch, mask, previous) in enumerate(turn_log):
            if branch == BRANCH_REPEAT:
                new_pixels = []
            elif branch == BRANCH_REFINE:
                new_pixels = (mask & ~previous).nonzero(as_tuple=True)[0].tolist()
            else:
                new_pixels = mask.nonzero(as_tuple=True)[0].tolist()
            # previously revealed pixels the report drops (only 'new' can)
            dropped_pixels = (previous & ~mask).nonzero(as_tuple=True)[0].tolist()
            partition = mask.nonzero(as_tuple=True)[0].tolist()
            turns.append(dict(
                branch=BRANCH_NAMES[branch],
                new_pixels=new_pixels,
                n_new=len(new_pixels),
                dropped_pixels=dropped_pixels,
                n_dropped=len(dropped_pixels),
                partition=partition,
                partition_size=len(partition),
                decision=rule.label(decisions[t]),  # argmax digit(s)
                S=self.S(len(partition)),
                decision_probs=rule.to_json(decisions[t]),
            ))
        final = turns[-1]
        start_partition = start_mask.nonzero(as_tuple=True)[0].tolist()
        start_decision = self._decisions([image_idx], start_mask.unsqueeze(0))[0]
        return dict(
            image_idx=int(image_idx),
            turns=turns,
            n_turns=n_turns,
            final_partition=final["partition"],
            final_pixels=final["partition_size"],
            final_S=final["S"],
            final_decision=final["decision"],
            full_decision=rule.label(full_decision),
            # d(D(P_final), D(P_full)) < threshold
            match=not bool(rule.changed(decisions[-1], full_decision)),
            final_decision_probs=final["decision_probs"],
            full_decision_probs=rule.to_json(full_decision),
            final_distance_to_full=float(rule.distance(decisions[-1], full_decision)),
            terminated_naturally=bool(terminated_naturally),
            start=dict(
                partition=start_partition,
                partition_size=len(start_partition),
                decision=rule.label(start_decision),
                S=self.S(len(start_partition)),
                decision_probs=rule.to_json(start_decision),
            ),
        )
