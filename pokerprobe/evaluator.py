"""7장 족보 평가 래퍼 (treys 기반).

treys는 순수 파이썬 룩업 평가기라 컴파일이 필요 없어 설치가 안정적이다.
평가기를 이 모듈 뒤로 숨겨 두어(showdown만 노출) 나중에 교체하기 쉽다.

주의: treys는 '점수가 낮을수록 강한 패'다 (1=로열플러시, 7462=최악).
       eval7과 부호가 반대이므로 showdown에서 부등호 방향에 유의.
"""

try:
    from treys import Card, Evaluator
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "treys가 필요합니다. `pip install treys` 후 다시 실행하세요."
    ) from e

_EVAL = Evaluator()          # 평가기 인스턴스(룩업 테이블) 재사용
_CARD_CACHE = {}             # "As" -> treys 정수 카드 캐시


def _card(s: str) -> int:
    """문자열 카드 -> treys 정수 표현 (캐시 사용)."""
    c = _CARD_CACHE.get(s)
    if c is None:
        c = Card.new(s)      # 'As','Th' 등 우리 포맷과 동일
        _CARD_CACHE[s] = c
    return c


def rank7(hole, board) -> int:
    """7장 족보 점수 (treys: 낮을수록 강함).

    showdown은 호출마다 양쪽을 평가하지만, 레인지 랭킹처럼 '한쪽 점수를 여러
    상대와 재사용'하는 곳에서는 점수를 직접 받아 정수 비교하는 편이 훨씬 빠르다.
    """
    return _EVAL.evaluate([_card(c) for c in board], [_card(c) for c in hole])


def hand_class(hole, board) -> str:
    """지금 완성된 족보의 이름 ("Pair", "Two Pair", "Flush" ...).

    프롬프트에 넣기 위한 것이다. 이건 **기계적 평가**지 판단이 아니다 —
    모델이 "킹 페어인가? 스트레이트인가? 플러시인가?"를 하나씩 확인하느라
    토큰을 쏟는 걸 관측했고(HANDOFF §5), 그 단계만 덜어낸다.
    E_R은 '레인지 대비' 승률이라 족보를 알려줘도 정답이 되지 않는다.
    """
    return _EVAL.class_to_string(_EVAL.get_rank_class(rank7(hole, board)))


def showdown(hero, opp, board) -> float:
    """쇼다운 결과: 이기면 1.0, 무승부 0.5, 지면 0.0.

    board는 커뮤니티 카드(우리 사용에선 항상 5장), hero/opp는 홀 2장.
    treys는 점수가 '낮을수록' 강하므로 hero < opp 이면 hero 승.
    이렇게 두면 여러 판을 평균내는 것만으로 승률 E=P(win)+0.5*P(tie)가 나온다.
    """
    b = [_card(c) for c in board]
    h = _EVAL.evaluate(b, [_card(c) for c in hero])   # 낮을수록 강함
    o = _EVAL.evaluate(b, [_card(c) for c in opp])
    if h < o:
        return 1.0     # 승
    if h == o:
        return 0.5     # 무승부
    return 0.0         # 패
