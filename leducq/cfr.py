"""Full-tree simultaneous vanilla CFR and exact information-set best response.

The tree is compiled once into depth batches. No strategy changes occur within
an iteration. Both scalar-EV and reach-weighted-CFV recursions are available.
"""
import numpy as np
from .games import initial_state


class Tree:
    def __init__(self, game="kuhn", root=None, reveal_ranks=False):
        self.game = game
        states, children, probs, depths, chance = [], [], [], [], []
        def visit(s, depth, cr):
            i = len(states)
            states.append(s); children.append([]); probs.append([])
            depths.append(depth); chance.append(cr)
            if s.player == -1:
                for child, prob in s.chance_outcomes():
                    children[i].append(visit(child, depth+1, cr*prob)); probs[i].append(prob)
            elif s.player >= 0:
                for a in s.legal_actions():
                    children[i].append(visit(s.child(a), depth+1, cr)); probs[i].append(1.0)
            return i
        visit(root or initial_state(game), 0, 1.0)
        self.states = states
        n, width = len(states), max(map(len, children))
        self.children = np.zeros((n, width), dtype=np.int64)
        self.valid = np.zeros((n, width), dtype=bool)
        self.probs = np.zeros((n, width))
        self.player = np.array([s.player for s in states])
        self.chance = np.array(chance)
        self.depth = np.array(depths)
        self.levels = [np.flatnonzero(self.depth == d) for d in range(max(depths)+1)]
        self.info = np.full(n, -1, dtype=np.int64)
        self.keys, self.actions, self.representative = [], [], []
        lookup = {}
        for i, s in enumerate(states):
            k = len(children[i])
            self.children[i, :k] = children[i]; self.valid[i, :k] = True
            self.probs[i, :k] = probs[i]
            if s.player >= 0:
                key = s.info_key()
                if reveal_ranks:
                    key += (s.rank(s.cards[1-s.player]),)
                if key not in lookup:
                    lookup[key] = len(self.keys)
                    self.keys.append(key); self.actions.append(s.legal_actions()); self.representative.append(i)
                self.info[i] = lookup[key]
        self.representative = np.array(self.representative)
        self.mask = np.zeros((len(self.keys), width), dtype=bool)
        for i, a in enumerate(self.actions):
            self.mask[i, :len(a)] = True
        self.terminal = np.flatnonzero(self.player == -2)
        self.utilities = np.zeros((n, 2))
        self.utilities[self.terminal] = [states[i].returns() for i in self.terminal]
        self.range_factors = np.ones((n, 2))
        self.has_initial_ranges = False
        self.leaf_evaluator = None
        self.cut_groups = []
        self.active_infos = np.ones(len(self.keys), dtype=bool)
        self.batches = []
        for level in self.levels:
            self.batches.append({p: level[self.player[level] == p] for p in (-1, 0, 1)})

    def uniform(self):
        return self.mask / self.mask.sum(axis=1, keepdims=True)

    def reach(self, policy, truncate=False, initial_ranges=True):
        reach = np.ones((len(self.states), 2))
        for batch in self.batches:
            for p in (0, 1):
                ids = batch[p]
                if truncate:
                    ids = ids[self.active_infos[self.info[ids]]]
                for a in range(3):
                    ids_a = ids[self.valid[ids, a]] if a < self.valid.shape[1] else []
                    if len(ids_a):
                        child = self.children[ids_a, a]
                        reach[child] = reach[ids_a]
                        reach[child, p] *= policy[self.info[ids_a], a]
            ids = batch[-1]
            for a in range(self.children.shape[1]):
                src = ids[self.valid[ids, a]]
                child = self.children[src, a]
                reach[child] = reach[src] * (self.range_factors[child] if initial_ranges else 1)
        return reach

    def values(self, policy, mode="ev", reach=None):
        if mode not in ("ev", "cfv"):
            raise ValueError(mode)
        reach = self.reach(policy) if reach is None else reach
        v = np.zeros_like(self.utilities)
        v[self.terminal] = self.utilities[self.terminal]
        if mode == "cfv":
            v[self.terminal] *= self.chance[self.terminal, None] * reach[self.terminal, ::-1]
        for batch in reversed(self.batches):
            if mode == "cfv" and self.leaf_evaluator is not None:
                # Leaf outputs are aggregated per public state and own rank.
                # They are distributed across equivalent physical histories so
                # their sum at every upstream information set is unchanged.
                for group in self.cut_groups:
                    ids, rank0, rank1 = group
                    if len(ids) and ids[0] in batch[0]:
                        y = self.leaf_evaluator(group, policy, reach)
                        for p, ranks in enumerate((rank0, rank1)):
                            counts = np.bincount(ranks, minlength=3)
                            v[ids, p] = y[p*3+ranks] / counts[ranks]
            ids = batch[-1]
            if len(ids):
                weight = self.valid[ids] if mode == "cfv" else self.probs[ids]
                v[ids] = (v[self.children[ids]] * weight[:, :, None]).sum(axis=1)
            for p in (0, 1):
                ids = batch[p]
                if mode == "cfv" and self.leaf_evaluator is not None:
                    ids = ids[self.active_infos[self.info[ids]]]
                if not len(ids):
                    continue
                q = v[self.children[ids]]
                pi = policy[self.info[ids]]
                v[ids, p] = (q[:, :, p] * pi).sum(axis=1)
                weights = self.valid[ids] if mode == "cfv" else pi
                v[ids, 1-p] = (q[:, :, 1-p] * weights).sum(axis=1)
        return v

    def best_response(self, policy, player):
        """Aggregate weighted values before selecting ONE action per info set."""
        reach = self.reach(policy)
        weights = self.chance * reach[:, 1-player]
        v = np.zeros(len(self.states))
        v[self.terminal] = weights[self.terminal] * self.utilities[self.terminal, player]
        selected = {}
        for batch in reversed(self.batches):
            for p in (-1, 1-player):
                ids = batch[p]
                v[ids] = (v[self.children[ids]] * self.valid[ids]).sum(axis=1)
            ids = batch[player]
            if not len(ids):
                continue
            info = self.info[ids]
            totals = np.zeros_like(self.mask, dtype=float)
            for a in range(self.mask.shape[1]):
                totals[:, a] = np.bincount(info, weights=v[self.children[ids, a]] * self.valid[ids, a], minlength=len(self.keys))
            totals[~self.mask] = -np.inf
            actions = totals.argmax(axis=1)
            v[ids] = v[self.children[ids, actions[info]]]
            selected.update({int(i): int(actions[i]) for i in np.unique(info)})
        return float(v[0]), selected

    def evaluate(self, policy):
        u = self.values(policy)[0]
        b = [self.best_response(policy, p)[0] for p in (0, 1)]
        return {"expected_value_p1": float(u[0]), "expected_value_p2": float(u[1]),
                "best_response_p1": b[0], "best_response_p2": b[1],
                "nash_conv": float(sum(b)-sum(u)), "exploitability": float((sum(b)-sum(u))/2)}


class CFR:
    def __init__(self, tree, mode="cfv"):
        self.tree, self.mode, self.iterations = tree, mode, 0
        self.regret = np.zeros_like(tree.mask, dtype=float)
        self.strategy_sum = np.zeros_like(self.regret)
        self.last_action_cfv = np.zeros_like(self.regret)
        self.last_cfv = np.zeros(len(tree.keys))
        self.last_delta = np.zeros_like(self.regret)

    def current_policy(self):
        pos = np.maximum(self.regret, 0) * self.tree.mask
        total = pos.sum(axis=1, keepdims=True)
        return np.divide(pos, total, out=self.tree.uniform(), where=total > 0)

    def average_policy(self):
        total = self.strategy_sum.sum(axis=1, keepdims=True)
        return np.divide(self.strategy_sum, total, out=self.tree.uniform(), where=total > 0)

    def step(self):
        t = self.tree
        policy = self.current_policy()  # frozen for this entire iteration
        reach = t.reach(policy, truncate=t.leaf_evaluator is not None)
        v = t.values(policy, self.mode, reach)
        action_cfv = np.zeros_like(self.regret)
        node_cfv = np.zeros_like(self.last_cfv)
        for p in (0, 1):
            ids = np.flatnonzero(t.player == p)
            ids = ids[t.active_infos[t.info[ids]]]
            info = t.info[ids]
            weight = t.chance[ids] * reach[ids, 1-p] if self.mode == "ev" else np.ones(len(ids))
            node_cfv += np.bincount(info, weights=v[ids, p]*weight, minlength=len(t.keys))
            for a in range(t.mask.shape[1]):
                action_cfv[:, a] += np.bincount(info, weights=v[t.children[ids, a], p]*weight*t.valid[ids, a], minlength=len(t.keys))
        self.last_action_cfv = action_cfv
        self.last_cfv = node_cfv
        self.last_delta = (action_cfv-node_cfv[:, None]) * t.mask
        self.last_delta[~t.active_infos] = 0
        self.regret += self.last_delta  # keep negative cumulative regret
        rep = t.representative
        # Initial subgame ranges belong to the boundary condition. Average the
        # continuation's own behavioral reach so a zero boundary reach does
        # not erase an otherwise learned counterfactual continuation policy.
        averaging_reach = t.reach(policy, initial_ranges=False) if t.has_initial_ranges else reach
        self.strategy_sum += policy * averaging_reach[rep, t.player[rep], None] * t.active_infos[:, None]
        self.iterations += 1

    def run(self, iterations):
        for _ in range(iterations):
            self.step()
        return self.average_policy()

    def save(self, path):
        np.savez_compressed(path, current_policy=self.current_policy(), average_policy=self.average_policy(),
            cumulative_regret=self.regret, strategy_sum=self.strategy_sum,
            action_cfv=self.last_action_cfv, cfv=self.last_cfv, regret_delta=self.last_delta,
            iterations=self.iterations, info_keys=np.array([repr(k) for k in self.tree.keys]),
            action_mask=self.tree.mask)
