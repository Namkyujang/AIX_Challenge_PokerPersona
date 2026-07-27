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
             max_hands: int = 500) -> list:
    """decision_street(turn/river) 시나리오를 n개 모아 리스트로 반환.

    핸드마다 스택을 리셋(드리프트·올인 방지)하고, 상대가 결정 스트리트에서
    벳한 핸드만 스냅샷된다(체크한 핸드는 자동으로 버려지고 다음 핸드로).
    """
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
            snap["seed"] = seed              # 재현용 태그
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
