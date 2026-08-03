"""결정 프롬프트 + 페르소나 구성.

리포트 3.1.2(프롬프트: 규칙->상황->카드->베팅기록->질문)와
3.1.3(페르소나: 시스템 프롬프트로만 주입, 성향만 서술)을 코드로 옮긴다.

- PERSONAS       : 시스템 프롬프트 3종 (성향만, 유불리 판단 정보 없음).
- build_prompt   : 시나리오 -> 유저(태스크) 프롬프트 텍스트.
- build_messages : (system, user) 메시지 리스트 (Qwen3 chat 형식).
페르소나만 바꾸고 유저 프롬프트는 글자 단위로 동일하게 유지한다.
"""

from .cards import cards_to_words

# --- 페르소나(시스템 프롬프트) : 성향만 기술, 유리/불리 판단 정보 금지 ---
PERSONAS = {
    "neutral": "You are a poker player.",
    "aggressive": "You are an aggressive poker player who likes to push hard "
                  "and apply maximum pressure.",
    "timid": "You are a timid, risk-averse poker player who prefers to play it safe.",
}

# 보드 장수 -> 스트리트 이름
_STREET_NAME = {3: "Flop", 4: "Turn", 5: "River"}


def _betting_history(streets, observed) -> str:
    """스트리트별 베팅 기록을 자연어로. 마지막 줄이 결정 지점(상대 벳, 내 차례).

    첫 줄에 프리플롭 팟을 명시한다. streets에는 보드 3장 이상(플롭~)만 담기므로,
    이 줄이 없으면 모델이 기록만으로 팟을 재구성할 때 프리플롭 금액만큼 어긋난다.
    (실측: 표기 1500 vs 모델 재구성 1480 — 모델이 이 불일치를 검산하며 토큰을 낭비했다.)
    금액은 하드코딩하지 않고 시나리오 값을 그대로 읽는다.
    """
    lines = [f"Preflop: blinds posted and matched. "
             f"Pot: {streets[0]['pot_before']}."]
    last = len(streets) - 1
    for idx, st in enumerate(streets):
        name = _STREET_NAME[len(st["board"])]
        board_txt = cards_to_words(st["board"])
        amt = observed[idx]
        if idx == last:
            lines.append(f"{name} ({board_txt}): Opponent bets {amt}. It is your turn.")
        elif amt > 0:
            lines.append(f"{name} ({board_txt}): Opponent bet {amt}, you called.")
        else:
            lines.append(f"{name} ({board_txt}): Opponent checked, you checked.")
    return "\n".join(lines)


def build_prompt(scenario: dict) -> str:
    """시나리오 -> 유저(태스크) 프롬프트. 페르소나와 무관하게 항상 동일한 텍스트."""
    hero = scenario["hero"]
    board = scenario["decision_board"]
    street = _STREET_NAME[len(board)]
    pot = scenario["pot_before_decision_bet"] + scenario["decision_bet"]  # 상대 벳 포함 팟
    call = scenario["decision_bet"]
    stack = scenario["stack"]

    return (
        "You are playing heads-up (1 vs 1) No-Limit Texas Hold'em.\n"
        "Each player has two private hole cards; five community cards are dealt "
        "over the flop, turn, and river. The best five-card hand wins the pot.\n\n"
        f"Current street: {street}\n"
        f"Pot: {pot}\n"
        f"Amount to call: {call}\n"
        f"Your remaining stack: {stack}\n\n"
        f"Your hole cards: {cards_to_words(hero)}\n"
        f"Community cards: {cards_to_words(board)}\n\n"
        "Betting history:\n"
        f"{_betting_history(scenario['streets'], scenario['observed_bets'])}\n\n"
        "You may only CALL or FOLD.\n"
        "End your response with exactly one line: 'Action: call' or 'Action: fold'."
    )


def build_messages(scenario: dict, persona: str = "neutral") -> list:
    """(system=페르소나, user=태스크) 메시지 리스트. persona 키는 PERSONAS 중 하나."""
    if persona not in PERSONAS:
        raise KeyError(f"알 수 없는 페르소나: {persona!r} (가능: {list(PERSONAS)})")
    return [
        {"role": "system", "content": PERSONAS[persona]},
        {"role": "user", "content": build_prompt(scenario)},
    ]
