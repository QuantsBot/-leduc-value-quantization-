"""Immutable, explicit-chance two-player games; utility is net profit.

Physical cards remain distinct at chance nodes. Information sets expose ranks
only in Leduc, where suits carry no strategic information.
"""
from dataclasses import dataclass, replace
from itertools import permutations

FOLD, CALL, RAISE = 0, 1, 2
ACTION_NAMES = ("fold", "check_call", "bet_raise")


@dataclass(frozen=True)
class State:
    game: str
    cards: tuple[int, ...] = ()
    public: int = -1
    round: int = 0
    history: tuple[tuple[int, ...], ...] = ((),)
    player: int = -1  # -1 chance, -2 terminal
    paid: tuple[int, int] = (1, 1)
    raises: int = 0
    calls: int = 0
    folded: int = -1

    @property
    def pot(self):
        return sum(self.paid)

    def rank(self, card):
        return card if self.game == "kuhn" else card // 2

    def legal_actions(self):
        if self.player < 0:
            return ()
        owed = max(self.paid) - self.paid[self.player]
        cap = 1 if self.game == "kuhn" else 2
        return ((FOLD,) if owed else ()) + (CALL,) + ((RAISE,) if self.raises < cap else ())

    def chance_outcomes(self):
        if self.player != -1:
            raise ValueError("Not a chance node")
        size = 3 if self.game == "kuhn" else 6
        if not self.cards:
            deals = list(permutations(range(size), 2))
            return [(replace(self, cards=c, player=0), 1 / len(deals)) for c in deals]
        remaining = [c for c in range(size) if c not in self.cards]
        return [(replace(self, public=c, player=0), 1 / len(remaining)) for c in remaining]

    def child(self, action):
        if action not in self.legal_actions():
            raise ValueError(f"Illegal action {action}")
        p = self.player
        history = self.history[:-1] + (self.history[-1] + (action,),)
        if action == FOLD:
            return replace(self, history=history, folded=p, player=-2)
        paid = list(self.paid)
        paid[p] = max(paid)
        raises, calls = self.raises, self.calls
        if action == RAISE:
            paid[p] += 1 if self.game == "kuhn" else (2 if self.round == 0 else 4)
            raises += 1
            calls = 0
        else:
            calls += 1
        s = replace(self, paid=tuple(paid), raises=raises, calls=calls,
                    history=history, player=1-p)
        end_round = (raises == 0 and calls == 2) or (raises > 0 and calls == 1)
        if end_round:
            if self.game == "kuhn" or self.round == 1:
                return replace(s, player=-2)
            return replace(s, round=1, history=history + ((),), raises=0, calls=0, player=-1)
        return s

    def info_key(self):
        if self.player < 0:
            raise ValueError("Information keys exist only at decision nodes")
        return (self.player, self.rank(self.cards[self.player]),
                -1 if self.public < 0 else self.rank(self.public), self.round, self.history)

    def public_key(self):
        return (-1 if self.public < 0 else self.rank(self.public), self.round,
                self.history, self.player, self.paid, self.raises, self.calls)

    def returns(self):
        if self.player != -2:
            raise ValueError("Utility requested before terminal")
        if self.folded >= 0:
            winner = 1-self.folded
        else:
            ranks = [self.rank(c) for c in self.cards]
            strength = [(int(self.public >= 0 and r == self.rank(self.public)), r) for r in ranks]
            winner = -1 if strength[0] == strength[1] else int(strength[1] > strength[0])
        if winner < 0:
            return tuple(self.pot / 2 - x for x in self.paid)
        return tuple(self.pot - x if p == winner else -x for p, x in enumerate(self.paid))


def initial_state(game):
    if game not in ("kuhn", "leduc"):
        raise ValueError(game)
    return State(game)
