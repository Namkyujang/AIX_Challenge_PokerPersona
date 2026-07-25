"""콜/폴드 결정 상황 생성기.

카드 배분 -> π로 스트리트별 베팅 자동 진행 -> 팟 추적 ->
'상대가 벳한 상태에서 내가 콜/폴드할 결정 지점'을 반환한다.

strength(세기)와 opponent_model(π)을 조합하며, 생성에 쓴 strength_iters를
시나리오에 저장해 두어 채점 단계(groundtruth)가 동일한 값으로 역추적하도록 한다.
= 진짜 상대 패가 자기 베팅 필터를 반드시 통과 (E_R 자기일관성).
"""

import random

from .cards import FULL_DECK
from .strength import hand_strength, DEFAULT_STRENGTH_ITERS
from .opponent_model import bet_amount


def generate(seed: int,
             decision_street: str = "river",
             starting_pot: int = 20,
             stack: int = 200,
             strength_iters: int = DEFAULT_STRENGTH_ITERS,
             max_tries: int = 200) -> dict:
    """자기일관적 콜/폴드 시나리오 하나를 생성.

    Parameters
    ----------
    seed : 재현용 시드 (카드 배분).
    decision_street : 'turn'(보드 4장) 또는 'river'(보드 5장)에서 결정.
    starting_pot : 플롭 시작 시점의 팟.
    stack : 각 플레이어 잔여 칩(현재 버전은 참고값, 엄격 강제는 안 함).
    strength_iters : 세기 S 몬테카를로 반복수 (채점과 반드시 동일해야 함).
    max_tries : 결정 스트리트에서 상대가 벳하지 않으면 다른 배분으로 재시도.

    Returns (dict)
    --------------
    hero, opp(진짜 상대 패), decision_board, streets, observed_bets,
    pot_before_decision_bet, decision_bet, stack, strength_iters, ...
    """
    n_board = 5 if decision_street == "river" else 4

    for t in range(max_tries):
        rng = random.Random(seed + t)          # 실패 시 t를 늘려 다른 배분
        deck = list(FULL_DECK)
        rng.shuffle(deck)

        hero = deck[0:2]                        # 내 손패
        opp = deck[2:4]                         # 상대 손패 (숨겨진 진짜 패)
        board_full = deck[4:4 + n_board]        # 이번 판에 나올 보드 전체

        # 스트리트별 보드: 플롭(3) -> 턴(4) -> [리버(5)]
        street_boards = [board_full[:3], board_full[:4]]
        if n_board == 5:
            street_boards.append(board_full[:5])

        pot = starting_pot
        streets = []
        observed = []

        for k, board in enumerate(street_boards):
            is_decision = (k == len(street_boards) - 1)   # 마지막 = 결정 스트리트
            pot_before = pot
            S = hand_strength(opp, board, iters=strength_iters)   # 상대 진짜 세기
            amt = bet_amount(S, pot_before)                       # π로 벳 금액

            if is_decision:
                if amt <= 0:                    # 상대가 체크하면 콜/폴드 결정이 없음
                    break                       # -> 이 배분 버리고 재시도(다음 t)
                streets.append({"board": board, "pot_before": pot_before})
                observed.append(amt)
                return {
                    "seed": seed + t,
                    "decision_street": decision_street,
                    "hero": hero,
                    "opp": opp,                         # 진짜 상대 패(검증용)
                    "decision_board": board,
                    "streets": streets,                 # 역추적 입력
                    "observed_bets": observed,          # 관측 금액 열
                    "pot_before_decision_bet": pot_before,
                    "decision_bet": amt,                # 내가 콜해야 할 금액
                    "stack": stack,
                    "strength_iters": strength_iters,   # 채점과 동일해야 함
                }

            # 결정 이전 스트리트: 상대 벳 -> 내가 콜 -> 팟이 2*amt 만큼 커짐
            streets.append({"board": board, "pot_before": pot_before})
            observed.append(amt)
            pot += 2 * amt                      # amt=0(체크)이면 팟 불변

    raise RuntimeError(
        f"{max_tries}회 시도했으나 결정 스트리트에서 상대가 벳하는 시나리오를 "
        f"만들지 못했습니다. starting_pot/decision_street 설정을 확인하세요."
    )
