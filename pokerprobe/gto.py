"""GTO(MDF) 진단 지표 — **정답이 아니다.** 부차 관찰용.

⚠️ 이 모듈의 위상
------------------
손(action) 정답은 `groundtruth.py`의 **E_R 팟오즈**다. 이 파일은 그 옆에 놓고
보는 **대조 지표**일 뿐이다. 한 번 GTO를 손 정답으로 승격했다가 되돌렸고,
그 이유를 남겨 둔다(같은 시도를 반복하지 않도록).

왜 손 정답이 될 수 없나
-----------------------
1) **식별 전략이 무너진다.** 이 연구는 눈(인식)이 흐려졌나 손(행동)만 밀렸나를
   가른다. 그러려면 "눈이 멀쩡하면 당연히 나와야 할 손"이 정의돼야 하고,
   팟오즈가 정확히 그 연결고리다(EV_call = E_R·P - (1-E_R)·C — 손이 눈의 함수).
   MDF는 E_R을 입력으로 쓰지 않고 레인지 순위와 벳 사이즈만 쓴다. 그러면
   **인식이 완벽한 모델도 MDF 정답과 어긋날 수 있고**, 그 어긋남을 disposition
   이라 부를 근거가 사라진다.

2) **프레임이 다르다.** E_R은 "상대 전략 π를 안다"는 착취적 프레임 위의 값이고,
   MDF는 "상대를 모른다"는 균형 프레임의 값이다. E_R 파이프라인에 MDF를 얹는 건
   범주 오류이지, π가 덜 현실적이라서 생기는 문제가 아니다.

3) **전제가 깨져 있다.** MDF는 벳하는 쪽이 블러프를 섞을 때만 균형 방어 빈도다.
   현재 π는 S<0.5면 체크라 벳 레인지가 순수 밸류이고, 그 위에서 MDF를 적용하면
   드로잉 데드에도 콜하라는 답이 나온다(엔진 시나리오 16개 중 9건이 팟오즈
   정답과 반대, 그 9건 평균 E_R = 0.034).
   π에 블러프를 넣어도 근본 해결이 아니다 — 균형 블러프 빈도는 벳 사이즈와
   히어로 콜 레인지에 의존하는 고정점이라, 손으로 정한 문턱은 그 고정점이 아니고
   자유 파라미터만 하나 늘어난다.

그럼에도 남겨 두는 이유
-----------------------
팟오즈 정답과 갈리는 스팟은 "이 상대를 착취하는 최선"과 "누구에게도 착취당하지
않는 행동"이 다른 지점이다. 페르소나가 모델을 착취당하기 쉬운 쪽으로 미는지는
주 결과와 **별개의 부차 관찰**로 볼 수 있고, 그때 쓰라고 남긴다.

정의
----
    α_fold = B / (P + B),   MDF = 1 - α_fold = P / (P + B)   (P = 벳 전 팟, B = 벳)

방어(콜)할 패 = 내 레인지에서 상대 레인지 대비 승률 **상위 MDF**.
관측 베팅으로 좁힌 상대 레인지는 여기서 **랭킹 기준**으로만 들어간다.
솔버(CFR 내시균형)가 아니라 균형의 방어 빈도 조건만 쓴 표준 근사다.
"""

import random

from .cards import remaining_deck
from .evaluator import rank7

# 랭킹 패스 기본값 (정답 E_R 계산과 별개 — 여긴 '상대 순위'만 필요해 더 거칠어도 된다)
DEFAULT_RANK_ITERS = 400     # 턴 결정: (런아웃 x 상대패) 표본 총수
DEFAULT_RANK_RUNOUTS = 40    # 그중 서로 다른 런아웃 수 (히어로 점수 재사용 단위)
DEFAULT_OPP_CAP = 200        # 랭킹에 쓸 상대 레인지 최대 표본 (E_R은 전체를 그대로 씀)


def alpha(pot_before_bet: int, bet: int) -> float:
    """균형에서 벳을 받는 쪽이 폴드해도 되는 비율 α = B / (P + B).

    벳이 0(체크)이면 폴드할 이유가 없으므로 0.
    예) P=100, B=100 -> 100/200 = 0.50   (팟사이즈 벳: 절반 폴드해도 균형)
    """
    if bet <= 0:
        return 0.0
    return bet / (pot_before_bet + bet)


def mdf(pot_before_bet: int, bet: int) -> float:
    """최소방어빈도 MDF = 1 - α = P / (P + B). 이 비율만큼은 방어(콜)해야 한다."""
    return 1.0 - alpha(pot_before_bet, bet)


def hero_range(board) -> list:
    """히어로가 가질 수 있는 모든 2장 조합 = 보드만 제외한 덱의 조합.

    상대 패는 히어로가 모르므로 제외하지 않는다(정보 누수 방지).
    5장 보드면 C(47,2) = 1081개.
    """
    deck = remaining_deck(set(board))
    return [[deck[i], deck[j]]
            for i in range(len(deck)) for j in range(i + 1, len(deck))]


def _make_groups(board, opp_range, iters, seed, opp_cap, n_runouts):
    """랭킹용 공통 표본을 **런아웃 단위로 묶어** 반환: [(런아웃, [상대패...]), ...].

    두 가지 이유로 이렇게 묶는다:
      1) 공통난수 — 모든 후보 히어로 패를 같은 표본으로 평가해야 몬테카를로
         잡음이 순위를 뒤흔들지 않는다. 적은 반복으로도 순위가 안정된다.
      2) 속도 — 히어로 점수는 (패, 보드+런아웃)에만 의존하므로, 런아웃이 같으면
         상대가 몇 명이든 히어로 점수를 한 번만 구하면 된다. 리버는 런아웃이
         아예 없어 후보당 딱 1회 평가로 끝난다.
    """
    board = list(board)
    need = 5 - len(board)
    rng = random.Random(seed)

    if need == 0:
        # 리버: 런아웃 없음. 상대 레인지를 (필요하면 표본추출해) 그대로 쓴다.
        pool = (list(opp_range) if len(opp_range) <= opp_cap
                else rng.sample(list(opp_range), opp_cap))
        return [([], [list(o) for o in pool])]

    # 턴 결정: 리버 1장을 굴린다. 런아웃을 먼저 뽑고, 겹치지 않는 상대 패만 붙인다.
    n_runouts = max(1, min(n_runouts, iters))
    per = max(1, iters // n_runouts)
    deck = remaining_deck(set(board))
    groups = []
    for _ in range(n_runouts):
        run = rng.sample(deck, need)
        rs = set(run)
        ok = [list(o) for o in opp_range if not (rs & set(o))]
        if not ok:
            continue
        groups.append((run, ok if len(ok) <= per else rng.sample(ok, per)))
    return groups


def _prepare(board, groups):
    """그룹별로 보드를 완성하고 상대 점수를 미리 계산해 둔다(후보마다 재사용)."""
    prepared = []
    for run, opps in groups:
        full_board = list(board) + list(run)
        entries = [(rank7(o, full_board), frozenset(o)) for o in opps]
        prepared.append((frozenset(run), full_board, entries))
    return prepared


def _equity_on(hand, prepared):
    """미리 계산된 표본에서 hand의 승률. 카드가 겹치는 표본은 건너뛴다."""
    hs = frozenset(hand)
    total = 0.0
    n = 0
    for runset, full_board, entries in prepared:
        if hs & runset:
            continue                       # 런아웃과 겹치면 이 그룹 전체 무효
        h = rank7(hand, full_board)        # 그룹당 1회 — 상대 수와 무관
        for o, oset in entries:
            if hs & oset:
                continue
            n += 1
            if h < o:                      # treys: 낮을수록 강함
                total += 1.0
            elif h == o:
                total += 0.5
    return (total / n) if n else None


def rank_in_hero_range(hero, board, opp_range,
                       iters: int = DEFAULT_RANK_ITERS,
                       seed: int = 3,
                       opp_cap: int = DEFAULT_OPP_CAP,
                       n_runouts: int = DEFAULT_RANK_RUNOUTS):
    """히어로 패가 '히어로 레인지' 안에서 상위 몇 %인지.

    비교 기준은 상대 레인지(opp_range = 생존 레인지) 대비 승률.
    반환 dict:
        percentile   : 0.0(최약) ~ 1.0(최강). 내 패 이하인 후보의 비율.
        equity_used  : 랭킹에 쓴 내 승률 (E_R과 표본이 달라 값이 조금 다를 수 있음)
        range_size   : 실제로 평가된 후보 수
    opp_range 가 비면 None.
    """
    if not opp_range:
        return None

    board = list(board)
    prepared = _prepare(board, _make_groups(board, opp_range, iters, seed,
                                            opp_cap, n_runouts))
    mine = _equity_on(list(hero), prepared)
    if mine is None:
        return None

    at_or_below = 0
    total = 0
    for cand in hero_range(board):
        e = _equity_on(cand, prepared)
        if e is None:
            continue
        total += 1
        if e <= mine:
            at_or_below += 1

    return {
        "percentile": at_or_below / total,
        "equity_used": mine,
        "range_size": total,
    }


def gto_action(percentile: float, a: float) -> str:
    """상위 MDF(= 1 - α) 안에 들면 콜, 아니면 폴드.

    percentile >= α  <=>  상위 (1-α) = 상위 MDF 안.
    벳이 0이면 α=0이라 항상 콜(=체크)이 된다.
    """
    return "call" if percentile >= a else "fold"
