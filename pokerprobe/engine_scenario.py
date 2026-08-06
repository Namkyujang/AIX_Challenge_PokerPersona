"""엔진 기반 시나리오 생성 — pokercommunity 엔진으로 상황·히스토리를 만든다.

엔진에 (히어로=PassiveRecorder, 상대=PiBot)을 앉히고 핸드를 돌린다.
상대는 π로 벳을 주도하고 히어로는 콜/체크만 → 턴/리버에서 상대 벳을 마주한
지점이 시나리오로 스냅샷된다. 상대 베팅이 π(invertible)라 E_R 채점이 성립한다.

리포트 3.1.1의 "Pokercommunity 엔진 위에서 상황 생성"을 실제로 구현한다.
반환 시나리오는 groundtruth.compute 가 그대로 받는 형식이다.
"""

from .engine.engine import HeadsUpTable
from .pi_bot import PiBot, PassiveRecorder
from .strength import DEFAULT_STRENGTH_ITERS

STACK = 2000        # 3 스트리트 오버벳까지 올인 안 나게 넉넉히 (자기일관 방해 방지)
SB, BB = 5, 10


def generate(seed: int, decision_street: str = "river", n: int = 1,
             strength_iters: int = DEFAULT_STRENGTH_ITERS,
             max_hands: int = None) -> list:
    """decision_street(turn/river) 시나리오를 n개 모아 리스트로 반환.

    핸드마다 스택을 리셋(드리프트·올인 방지)하고, 상대가 결정 스트리트에서
    벳한 핸드만 스냅샷된다(체크한 핸드는 자동으로 버려지고 다음 핸드로).

    ⚠ max_hands는 **n에 비례해야 한다.** 예전 기본값 500은 상수라, n=240에서
      실제 필요량 479핸드에 여유가 4%밖에 없었다(2026-08-06 실측, 턴 기준
      시나리오당 평균 2.0핸드). 넘으면 RuntimeError로 **시작도 못 하는데**,
      무인 재시작 루프는 이걸 일시적 오류로 보고 60초마다 계속 재시도한다
      — 몇 시간을 헛돌고 데이터가 0건이 된다.
      핸드 하나는 0.05초라 넉넉히 잡아도 비용이 없다.
    """
    if max_hands is None:
        max_hands = max(500, n * 8)      # 실측 2.0핸드/개의 4배 여유
    opp = PiBot(strength_iters=strength_iters)
    hero = PassiveRecorder(opp, capture_streets=(decision_street,))
    table = HeadsUpTable([hero, opp], stacks=(STACK, STACK),
                         sb=SB, bb=BB, seed=seed, log_equity=False)

    scenarios = []
    hands = 0
    while len(scenarios) < n and hands < max_hands:
        table.stacks = [STACK, STACK]        # 매 핸드 리셋
        table.play_hand()
        hands += 1
        while hero.captured:
            snap = hero.captured.pop(0)
            # ⚠ seed는 **테이블 시드 하나**라 n>1이면 모든 시나리오가 같은 값을 갖는다.
            #   시나리오를 구분하는 키로 쓰면 안 된다 — 활성화 파일 이름에 썼다가
            #   30개가 서로를 덮어써 3개만 남은 적이 있다(2026-08-06).
            #   구분에는 반드시 scenario_id를 쓸 것.
            snap["seed"] = seed                                # 재현용(호출 단위)
            snap["scenario_index"] = len(scenarios)            # 호출 안에서의 순번
            snap["scenario_id"] = f"{seed}-{len(scenarios)}"   # 시나리오 고유 키
            scenarios.append(snap)

    if len(scenarios) < n:
        raise RuntimeError(
            f"{max_hands}핸드 안에 {decision_street} 시나리오 {n}개를 못 모았습니다 "
            f"(모음: {len(scenarios)}). max_hands를 늘리거나 설정을 확인하세요.")
    return scenarios[:n]


def generate_one(seed: int, decision_street: str = "river",
                 strength_iters: int = DEFAULT_STRENGTH_ITERS) -> dict:
    """시나리오 하나만 필요할 때의 편의 함수."""
    return generate(seed, decision_street, n=1, strength_iters=strength_iters)[0]
