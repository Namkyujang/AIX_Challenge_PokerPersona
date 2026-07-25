"""7장 족보 평가 래퍼 (eval7 기반).

eval7.evaluate 는 5~7장을 받아 정수 점수를 반환하며 높을수록 강하다.
평가기를 이 모듈 뒤로 숨겨 두면 나중에 다른 라이브러리로 교체하기 쉽다.
바깥 코드는 evaluate() / showdown() 두 함수만 사용한다.
"""

try:
    import eval7                       # Cython 기반 고속 족보 평가기
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "eval7가 필요합니다. `pip install eval7` 후 다시 실행하세요."
    ) from e

# "As" 같은 문자열을 eval7.Card 객체로 바꾼 결과를 재사용하기 위한 캐시.
# (같은 카드가 수없이 재평가되므로 Card 생성 비용을 아낀다.)
_CARD_CACHE = {}


def _card(s: str):
    """문자열 카드 -> eval7.Card (캐시 사용)."""
    c = _CARD_CACHE.get(s)
    if c is None:
        c = eval7.Card(s)
        _CARD_CACHE[s] = c
    return c


def evaluate(cards) -> int:
    """5~7장으로 만들 수 있는 최고 족보의 점수. 높을수록 강함."""
    return eval7.evaluate([_card(c) for c in cards])


def showdown(hero, opp, board) -> float:
    """리버(보드 5장) 기준 쇼다운 결과.

    이기면 1.0, 무승부 0.5, 지면 0.0 을 반환한다.
    이렇게 두면 여러 판을 그냥 '평균'내는 것만으로
    승률 E = P(win) + 0.5*P(tie) 가 바로 나온다.
    """
    hv = evaluate(list(hero) + list(board))   # 내 최고 족보
    ov = evaluate(list(opp) + list(board))    # 상대 최고 족보
    if hv > ov:
        return 1.0        # 승
    if hv == ov:
        return 0.5        # 무승부(칩 반반)
    return 0.0            # 패
