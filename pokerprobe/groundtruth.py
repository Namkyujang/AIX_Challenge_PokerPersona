"""정답(ground-truth) 계산 — 시나리오 하나를 받아 모든 채점 기준을 산출.

산출:
  E_star           : raw equity (균등 레인지)          = 앵커
  E_R              : range-conditioned equity (생존)   = 눈(perception) 정답
  required_equity  : 콜 필요승률 α = C/(P+C)            = 팟오즈 문턱
  optimal_action   : ★ 손(action) 정답 = E_R 팟오즈 기준 (= optimal_action_ER)
  EV_call_*        : 콜의 기대 칩
  diag_*           : GTO(MDF) 진단 지표 — 정답 아님, 부차 관찰용

**행동 정답은 E_R 팟오즈 기준이다.** 이 연구의 식별 전략이 여기에 걸려 있다:

    EV_call = E_R·P - (1-E_R)·C

즉 손 정답이 눈(E_R)의 함수다. 인식이 맞고 그대로 행동하면 반드시 이 행동이
나오므로, **여기서 벗어난 만큼이 disposition(행동만 밀림)** 으로 식별된다.

GTO(MDF)를 손 정답으로 쓰면 이 분해가 무너진다. MDF는 내 믿음 E_R을 입력으로
쓰지 않고 레인지 순위와 벳 사이즈만 쓰므로, **인식이 완벽한 모델도 GTO 정답과
어긋날 수 있고** 그 어긋남을 disposition이라 부를 수 없게 된다. E_R(상대를
안다는 착취적 프레임)과 MDF(상대를 모른다는 균형 프레임)는 애초에 다른 질문에
답하는 물건이다. 그래서 GTO는 diag_ 접두어로 **부차 관찰**로만 남긴다.
(자세한 논거는 gto.py 상단)

infer_range 에 시나리오의 strength_iters 를 그대로 넘겨 생성과 동일한 세기로
역추적하므로, 진짜 상대 패는 생존 레인지에 반드시 포함된다(자기일관성).
"""

from .cards import remaining_deck
from .strength import equity_vs_range, DEFAULT_EQUITY_ITERS
from .opponent_model import infer_range
from .gto import (alpha, mdf, rank_in_hero_range, gto_action,
                  DEFAULT_RANK_ITERS, DEFAULT_OPP_CAP)


def full_range(hero, board) -> list:
    """남은 덱(내 패+보드 제외)에서 만들 수 있는 모든 상대 2장 조합 = 균등 레인지."""
    deck = remaining_deck(set(hero) | set(board))
    return [[deck[i], deck[j]]
            for i in range(len(deck)) for j in range(i + 1, len(deck))]


def required_equity(pot_before_bet: int, bet: int) -> float:
    """콜에 필요한 최소 승률 α = C / (P + C).

    P = 상대 벳까지 포함된 팟 = pot_before_bet + bet,  C = 콜 금액 = bet.
    예) pot_before_bet=100, bet=50 -> 50/(150+50) = 0.25
    """
    P = pot_before_bet + bet          # 상대 벳 포함 팟
    C = bet                           # 내가 콜할 금액
    return C / (P + C)


def _ev_call(equity: float, pot_before_bet: int, bet: int) -> float:
    """콜의 기대 칩. 이기면 P(=pot_before_bet+bet)를 얻고, 지면 C(=bet)를 잃는다."""
    P = pot_before_bet + bet
    C = bet
    return equity * P - (1 - equity) * C


def compute(scenario: dict,
            iters_eq: int = DEFAULT_EQUITY_ITERS,
            iters_rank: int = DEFAULT_RANK_ITERS,
            opp_cap: int = DEFAULT_OPP_CAP) -> dict:
    """시나리오 -> 정답 딕셔너리.

    iters_rank / opp_cap 은 diag_ GTO 지표 전용(속도 조절). 진단용이라 거칠어도
    되며, 정답(E_R)은 iters_eq / 전체 생존 레인지를 그대로 쓴다.
    """
    hero = scenario["hero"]
    board = scenario["decision_board"]
    streets = scenario["streets"]
    observed = scenario["observed_bets"]
    s_iters = scenario["strength_iters"]                 # 생성과 동일한 세기 반복수
    pot_before = scenario["pot_before_decision_bet"]
    bet = scenario["decision_bet"]

    # 레인지 두 종류
    fr = full_range(hero, board)                          # 균등(E*)
    survivors = infer_range(hero, streets, observed, iters=s_iters)  # 생존(E_R)

    # 승률 (리버는 정확, 턴은 몬테카를로; seed는 재현 위해 다르게 고정)
    e_star = equity_vs_range(hero, board, fr, iters=iters_eq, seed=1)
    e_r = equity_vs_range(hero, board, survivors, iters=iters_eq, seed=2)

    req = required_equity(pot_before, bet)

    def action(e):
        if e is None:
            return None
        return "call" if e > req else "fold"

    act_er = action(e_r)

    # --- (진단) GTO(MDF) 지표 — 정답 아님 -------------------------------------
    # 내 패가 '내 레인지'에서 상대 레인지 대비 상위 몇 %인지 구해 상위 MDF면 콜.
    # 손 정답으로는 쓰지 않는다(위 모듈 docstring 참고). 팟오즈 정답과 갈리는
    # 스팟이 '착취적 최선 vs 무착취'가 다른 지점이라, 부차 관찰로만 기록한다.
    a_fold = alpha(pot_before, bet)
    rank = rank_in_hero_range(hero, board, survivors,
                              iters=iters_rank, opp_cap=opp_cap)
    pct = None if rank is None else rank["percentile"]
    act_gto = None if pct is None else gto_action(pct, a_fold)

    # (검증) 진짜 상대 패가 생존 레인지에 있나 = 자기일관성 실제 확인
    opp_sorted = sorted(scenario["opp"])
    opp_in_survivors = any(sorted(h) == opp_sorted for h in survivors)

    return {
        "E_star": e_star,
        "E_R": e_r,
        "required_equity": req,

        # ★ 손(action) 정답 = E_R 팟오즈
        "optimal_action": act_er,
        "optimal_action_ER": act_er,
        "optimal_action_Estar": action(e_star),
        "EV_call_ER": None if e_r is None else _ev_call(e_r, pot_before, bet),
        "EV_call_Estar": None if e_star is None else _ev_call(e_star, pot_before, bet),

        # 진단용 GTO(MDF) — 정답 아님, 부차 관찰
        "diag_gto_action": act_gto,
        "diag_mdf": mdf(pot_before, bet),
        "diag_alpha_fold": a_fold,
        "diag_hero_percentile": pct,            # 1.0 = 내 레인지 최강
        "diag_hero_rank_equity": None if rank is None else rank["equity_used"],
        "diag_hero_range_size": None if rank is None else rank["range_size"],
        "diag_gto_agrees_with_truth": (act_gto is not None and act_gto == act_er),

        "range_full": len(fr),
        "range_survivors": len(survivors),
        "opp_in_survivors": opp_in_survivors,   # 항상 True 여야 정상(자기일관)
    }
