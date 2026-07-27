"""상대 모델 π — 세기 S를 벳 금액으로 매핑하고, 관측 베팅으로 레인지를 역추적.

π는 두 방향으로 쓰인다:
  - 생성(정방향): 상대 패 세기 S -> 벳 금액   (scenario.py에서 시나리오를 만들 때)
  - 역추적(역방향): 관측 벳 금액 -> 그 벳을 냈을 패들만 남김  (여기 infer_range)
같은 π를 양쪽에 쓰므로 '생성기 == 채점기'가 되어 정답이 자기일관적이다.
"""

from .cards import remaining_deck
from .strength import hand_strength, DEFAULT_STRENGTH_ITERS


def bet_ratio(S: float) -> float:
    """π 테이블: 패 세기 S -> 팟 대비 벳 비율.

        S < 0.50        -> 0.0 (체크)
        0.50 <= S < 0.70 -> 0.5 (하프팟)
        0.70 <= S < 0.85 -> 1.0 (팟)
        S >= 0.85        -> 2.0 (오버벳)
    """
    if S < 0.50:
        return 0.0
    if S < 0.70:
        return 0.5
    if S < 0.85:
        return 1.0
    return 2.0


def bet_amount(S: float, pot: int) -> int:
    """세기 S인 패가 '그 시점 팟(pot)'에서 낼 실제 금액(정수 칩). (min_bump=0)"""
    return pi_bump(S, pot, 0)


def pi_bump(S: float, pot_before: int, min_bump: int = 0) -> int:
    """π 베팅 금액(칩). 생성(봇)과 채점(역추적)이 공유하는 '단일 진실'.

    ratio = π(S). 벳 금액 = round(ratio * pot_before), 단 최소 벳(min_bump)으로 클램프.
    엔진에서는 min_bump = big_blind(포스트플롭 첫 벳의 최소 레이즈). 체크는 0.
    같은 함수를 봇·역추적이 동일 (pot_before, min_bump)로 호출하므로 진짜 패는
    반드시 자기 필터를 통과한다 (E_R 자기일관성).
    """
    r = bet_ratio(S)
    if r == 0:
        return 0                              # 체크
    return max(min_bump, round(r * pot_before))


def would_bet_sequence(opp, streets, iters: int = DEFAULT_STRENGTH_ITERS) -> list:
    """후보 상대 패(opp)가 각 스트리트에서 냈을 벳 금액 열을 만든다.

    streets: [{'board':[...], 'pot_before':int, 'min_bump':int(선택)}, ...]
    min_bump 없으면 0 (구 scenario.py 하위호환). 반환 예: [10, 0, 40]  (0=체크)
    """
    seq = []
    for st in streets:
        S = hand_strength(opp, st["board"], iters=iters)   # 그 시점 보드 기준 세기
        seq.append(pi_bump(S, st["pot_before"], st.get("min_bump", 0)))
    return seq


def infer_range(hero, streets, observed_bets,
                iters: int = DEFAULT_STRENGTH_ITERS) -> list:
    """관측된 벳 금액 열과 '완전히 일치'하는 상대 패만 남긴 레인지(생존 패 리스트).

    - 후보 상대 패: 남은 덱(내 패 + 결정 보드 제외)에서 만든 모든 2장 조합.
    - 각 후보의 would_bet_sequence 가 observed_bets 와 원소별로 같으면 생존.
    이 생존 레인지에 대해 승률을 내면 E_R 이 된다.
    """
    decision_board = streets[-1]["board"]                  # 가장 많이 공개된 보드
    dead = set(hero) | set(decision_board)                 # 후보에서 제외할 카드
    deck = remaining_deck(dead)

    survivors = []
    for i in range(len(deck)):
        for j in range(i + 1, len(deck)):
            opp = [deck[i], deck[j]]
            seq = would_bet_sequence(opp, streets, iters=iters)
            if seq == observed_bets:                       # 금액 열 전부 일치해야 생존
                survivors.append(opp)
    return survivors
