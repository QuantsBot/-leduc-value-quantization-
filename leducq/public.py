"""Public cut states and absolute, unnormalized hand CFVs.

CFV_i(c) = sum_{physical deals with own rank c and board rank S.board}
    (1/6 * 1/5 * 1/4) * r_opponent * E[net utility | deal, S].

The own reach is excluded, including when it is zero. Ranges are behavioral
reach weights, not independent posterior card probabilities.
"""
from dataclasses import dataclass, replace
from itertools import permutations
import numpy as np
from .cfr import Tree, CFR


def cut_states(tree):
    result = {}
    for s in tree.states:
        if s.player == 0 and s.round == 1 and s.history[-1] == ():
            result.setdefault(s.public_key(), s)
    return list(result.values())


@dataclass
class ContinuationRoot:
    template: object
    player: int = -1

    def chance_outcomes(self):
        board = self.template.rank(self.template.public)
        return [(replace(self.template, cards=(a, b), public=c), 1/120)
                for a, b, c in permutations(range(6), 3) if c//2 == board]


class Continuation:
    def __init__(self, template, full_tree, fixed_policy):
        self.template = template
        self.tree = Tree("leduc", ContinuationRoot(template))
        lookup = {key: i for i, key in enumerate(full_tree.keys)}
        self.fixed = np.zeros_like(self.tree.mask, dtype=float)
        for i, key in enumerate(self.tree.keys):
            n = len(self.tree.actions[i])
            self.fixed[i, :n] = fixed_policy[lookup[key], :n]

    def set_ranges(self, ranges):
        ranges = np.asarray(ranges)
        if ranges.shape != (2, 3) or np.any(ranges < 0) or not np.isfinite(ranges).all():
            raise ValueError("Expected two finite nonnegative rank reach vectors")
        self.tree.has_initial_ranges = True
        for child in self.tree.children[0, self.tree.valid[0]]:
            s = self.tree.states[child]
            self.tree.range_factors[child] = [ranges[p, s.rank(s.cards[p])] for p in (0, 1)]

    def value(self, ranges, mode="fixed", iterations=1000):
        self.set_ranges(ranges)
        if mode == "fixed":
            policy = self.fixed
        elif mode == "equilibrium":
            solver = CFR(self.tree)
            policy = solver.run(iterations)
        else:
            raise ValueError(mode)
        v = self.tree.values(policy, "cfv")
        result = np.zeros((2, 3))
        for child in self.tree.children[0, self.tree.valid[0]]:
            s = self.tree.states[child]
            for p in (0, 1):
                result[p, s.rank(s.cards[p])] += v[child, p]
        return result.ravel()

    def joint_posterior(self, ranges):
        self.set_ranges(ranges)
        joint = np.zeros((3, 3))
        for child in self.tree.children[0, self.tree.valid[0]]:
            s = self.tree.states[child]
            a, b = [s.rank(c) for c in s.cards]
            joint[a, b] += self.tree.chance[child] * ranges[0, a] * ranges[1, b]
        total = joint.sum()
        return joint / total if total > 0 else joint


def encode(template, ranges):
    """Six RAW reach weights, board one-hot, first-round padded action one-hot,
    two paid amounts / 10, player one-hot. Input dimension = 6+3+12+2+2=25.
    The 4 action slots encode the complete first-round public history.
    Raw scales are retained; no normalization needs to be reversed.
    """
    history = np.zeros((4, 3))
    for i, a in enumerate(template.history[0]):
        history[i, a] = 1
    return np.concatenate([np.asarray(ranges).ravel(), np.eye(3)[template.rank(template.public)],
        history.ravel(), np.asarray(template.paid)/10, np.eye(2)[template.player]]).astype(np.float32)


def install_cut(tree, evaluator):
    grouped = {}
    for i, s in enumerate(tree.states):
        if s.player == 0 and s.round == 1 and s.history[-1] == ():
            grouped.setdefault(s.public_key(), []).append(i)
    tree.cut_groups = []
    for ids in grouped.values():
        ids = np.array(ids)
        ranks = [np.array([tree.states[i].rank(tree.states[i].cards[p]) for i in ids]) for p in (0, 1)]
        tree.cut_groups.append((ids, *ranks))
    tree.cut_ids = np.concatenate([g[0] for g in tree.cut_groups])
    tree.leaf_evaluator = evaluator
    tree.active_infos = np.array([key[3] == 0 for key in tree.keys])


def group_ranges(tree, group, reach):
    ids, r0, r1 = group
    return np.array([[reach[ids[np.flatnonzero(ranks == rank)[0]], p]
                      for rank in range(3)] for p, ranks in enumerate((r0, r1))])


class DepthCFR(CFR):
    def __init__(self, tree, fixed):
        super().__init__(tree)
        self.fixed = fixed.copy()

    def current_policy(self):
        policy = super().current_policy()
        policy[~self.tree.active_infos] = self.fixed[~self.tree.active_infos]
        return policy

    def average_policy(self):
        policy = super().average_policy()
        policy[~self.tree.active_infos] = self.fixed[~self.tree.active_infos]
        return policy
