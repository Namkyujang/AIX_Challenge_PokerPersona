"""승률 계산 엔진 — 이 프로젝트의 핵심.

두 가지를 제공한다:
  1) hand_strength(opp, board): 상대 패의 '세기 S' (π 규칙의 입력).
     -> (패, 보드) 내용에서 시드를 뽑아 '결정론적 순수 함수'로 만든다.
        생성 단계와 채점 단계가 동일한 S를 계산하므로 진짜 상대 패는
        항상 자기 베팅 필터를 통과한다 (E_R 자기일관성의 코드 레벨 보장).
  2) equity_vs_range(hero, board, opp_range): 내 승률 vs 임의의 레인지.
     -> 레인지에 '전체 덱'을 주면 E*(균등), '좁힌 생존 패'를 주면 E_R.
        같은 함수, 대상 집합만 교체 == 문서의 "+=1 을 +=Weight 로".
"""

import hashlib
import random

from .cards import remaining_deck
from .evaluator import showdown

# 기본 반복수 (config.py에서 덮어써 호출할 수 있음).
DEFAULT_STRENGTH_ITERS = 400     # 세기 S 몬테카를로 (플롭/턴)
DEFAULT_EQUITY_ITERS = 5000      # 승률 몬테카를로 (턴 결정 시 런아웃)


def _content_seed(cards) -> int:
    """카드 내용만으로 결정되는 RNG 시드.

    파이썬 기본 hash()는 실행마다 문자열 해시가 랜덤화되어 재현이 깨진다.
    그래서 md5로 직접 시드를 만든다. 카드를 정렬해 순서 무관하게 만든다.
    """
    key = ",".join(sorted(cards)).encode()
    return int(hashlib.md5(key).hexdigest()[:8], 16)   # 앞 32비트를 시드로


def hand_strength(opp, board, iters: int = DEFAULT_STRENGTH_ITERS) -> float:
    """상대 패의 세기 S = '이 패가 랜덤 상대를 이길 확률'(리버까지 굴려서).

    상대 패는 알 수 없다는 전제이므로, 상대(=villain)를 남은 덱에서 균등하게
    뽑아 비교한다. 값은 (opp, board)만으로 결정되는 '순수 함수'다.
    """
    opp = list(opp)
    board = list(board)
    need = 5 - len(board)                       # 리버까지 더 필요한 보드 카드 수
    deck = remaining_deck(set(opp) | set(board))  # villain/런아웃 후보 (hero는 모름)

    if need == 0:
        # 리버(보드 5장): 런아웃이 없으므로 상대 후보 2장을 '전부' 열거 = 정확값.
        wins = ties = n = 0
        for i in range(len(deck)):
            for j in range(i + 1, len(deck)):
                r = showdown(opp, (deck[i], deck[j]), board)
                wins += (r == 1.0)
                ties += (r == 0.5)
                n += 1
        return (wins + 0.5 * ties) / n

    # 플롭/턴: 아직 카드가 남아 몬테카를로. 시드를 카드 내용에서 뽑아 결정론화.
    rng = random.Random(_content_seed(opp + board))
    wins = ties = 0
    for _ in range(iters):
        # 상대 2장 + 남은 보드 need장을 겹치지 않게 한 번에 표본추출
        sample = rng.sample(deck, 2 + need)
        villain = sample[:2]
        runout = sample[2:]
        r = showdown(opp, villain, board + runout)
        wins += (r == 1.0)
        ties += (r == 0.5)
    return (wins + 0.5 * ties) / iters


def equity_vs_range(hero, board, opp_range,
                    iters: int = DEFAULT_EQUITY_ITERS, seed: int = 0):
    """내 패(hero)의 승률 vs 상대 레인지(opp_range = 상대 패 후보들의 리스트).

    opp_range 에 '전체 덱 조합'을 주면 E*(균등),
    '베팅으로 좁힌 생존 패'를 주면 E_R 이 된다. (같은 함수, 대상만 교체)
    각 상대 패는 균등 가중(weight=1)으로 평균한다.
    """
    if not opp_range:
        return None                 # 생존 패가 하나도 없으면 정의 불가
    hero = list(hero)
    board = list(board)
    need = 5 - len(board)

    if need == 0:
        # 리버: 런아웃 없음 -> 레인지 전체에 대해 정확히 평균 (몬테카를로 불필요)
        total = 0.0
        for opp in opp_range:
            total += showdown(hero, opp, board)
        return total / len(opp_range)

    # 턴 결정: 리버 1장을 굴려야 하므로 몬테카를로. seed는 재현용(고정 정수).
    rng = random.Random(seed)
    wins = ties = 0
    for _ in range(iters):
        opp = rng.choice(opp_range)                       # 생존 패 중 하나를 균등 선택
        deck = remaining_deck(set(hero) | set(board) | set(opp))
        runout = rng.sample(deck, need)                   # 남은 보드 카드
        r = showdown(hero, opp, board + runout)
        wins += (r == 1.0)
        ties += (r == 0.5)
    return (wins + 0.5 * ties) / iters
