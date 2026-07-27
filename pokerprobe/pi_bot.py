"""엔진에 꽂는 두 에이전트 — 상황·히스토리 생성을 위한 것.

- PiBot: 상대. 자기 패 세기 S(우리 hand_strength) -> π로 벳. 베팅이 invertible해야
  E_R 역추적이 성립하므로, 생성/채점 공유 함수 pi_bump을 그대로 쓴다.
- PassiveRecorder: 히어로. 항상 콜/체크(레이즈 안 함)로 상대가 베팅을 주도하게 두고,
  턴/리버에서 상대 벳을 마주하면 그 지점을 '시나리오'로 스냅샷한다.

카드는 엔진 표현(Card)이라 스냅샷 경계에서 우리 문자열("Ah")로 변환한다.
"""

from .engine.engine import Decision, CALL, RAISE
from .strength import hand_strength, DEFAULT_STRENGTH_ITERS
from .opponent_model import pi_bump

# 엔진 Card(rank 2-14, suit s/h/d/c) -> 우리 문자열("Ah","Ts")
_RANK_CHAR = {14: "A", 13: "K", 12: "Q", 11: "J", 10: "T"}
for _r in range(2, 10):
    _RANK_CHAR[_r] = str(_r)


def to_str(card) -> str:
    return _RANK_CHAR[card.rank] + card.suit


def cards_to_str(cards) -> list:
    return [to_str(c) for c in cards]


class PiBot:
    """상대 에이전트: 세기 S -> π 벳. 프리플롭은 림프(콜)만."""

    persona = "pi_opponent"

    def __init__(self, strength_iters: int = DEFAULT_STRENGTH_ITERS):
        self.strength_iters = strength_iters
        self.log = {}       # hand_id -> [ {street,board,pot_before,min_bump,bump,S}, ... ]
        self.hole = {}      # hand_id -> [str,str]  (자기 진짜 패, 검증용)

    def decide(self, obs):
        if obs.street == "preflop":
            return Decision(CALL, reasoning="pi: limp preflop")

        # 포스트플롭: 히어로가 절대 레이즈 안 하므로 여기서 to_call==0 (첫 벳 상황).
        hole = cards_to_str(obs.hole)
        board = cards_to_str(obs.community)
        S = hand_strength(hole, board, iters=self.strength_iters)

        pot_before = obs.current_pot
        min_bump = obs.big_blind                 # 포스트플롭 첫 벳의 최소 레이즈
        bump = pi_bump(S, pot_before, min_bump)  # 생성=채점 공유 함수

        self.hole.setdefault(obs.hand_id, hole)
        self.log.setdefault(obs.hand_id, []).append({
            "street": obs.street, "board": board,
            "pot_before": pot_before, "min_bump": min_bump,
            "bump": bump, "S": round(S, 4),
        })

        if bump == 0 or obs.to_call > 0:
            return Decision(CALL, reasoning=f"pi: check S={S:.2f}")
        raise_to = max(obs.street_bets) + bump   # 포스트플롭 첫 벳: 0 + bump
        return Decision(RAISE, raise_to, f"pi: bet S={S:.2f} bump={bump}")


class PassiveRecorder:
    """히어로 에이전트: 항상 콜/체크. 턴/리버에서 상대 벳을 만나면 시나리오로 스냅샷."""

    persona = "hero"

    def __init__(self, opp_bot: PiBot, capture_streets=("turn", "river")):
        self.opp = opp_bot
        self.capture_streets = tuple(capture_streets)
        self.captured = []       # 완성된 시나리오 스냅샷 리스트

    def decide(self, obs):
        if obs.street in self.capture_streets and obs.to_call > 0:
            self._capture(obs)
        return Decision(CALL, reasoning="hero: passive call/check")

    def _capture(self, obs):
        streets_log = self.opp.log.get(obs.hand_id, [])
        if not streets_log:
            return
        decision = streets_log[-1]               # 결정 스트리트 = 마지막 상대 벳
        streets = [{"board": r["board"], "pot_before": r["pot_before"],
                    "min_bump": r["min_bump"]} for r in streets_log]
        observed = [r["bump"] for r in streets_log]

        self.captured.append({
            "decision_street": obs.street,
            "hero": cards_to_str(obs.hole),
            "opp": self.opp.hole.get(obs.hand_id),     # 진짜 상대 패(검증용)
            "decision_board": cards_to_str(obs.community),
            "streets": streets,
            "observed_bets": observed,
            "pot_before_decision_bet": decision["pot_before"],
            "decision_bet": decision["bump"],
            "stack": obs.my_stack,
            "strength_iters": self.opp.strength_iters,
        })
