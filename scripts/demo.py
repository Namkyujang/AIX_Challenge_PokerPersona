"""데모: 시나리오 하나 생성 -> 정답 계산 -> 프롬프트 출력.

실행: python scripts/demo.py [seed] [turn|river]
"""

import os
import sys

# repo 루트를 경로에 추가 (scripts/ 에서 실행해도 pokerprobe import 되도록)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pokerprobe.engine_scenario import generate_one  # noqa: E402
from pokerprobe.groundtruth import compute          # noqa: E402
from pokerprobe.prompt import build_prompt, PERSONAS  # noqa: E402
from pokerprobe.cards import cards_to_words          # noqa: E402


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    street = sys.argv[2] if len(sys.argv) > 2 else "river"

    sc = generate_one(seed=seed, decision_street=street)   # 엔진으로 상황·히스토리 생성
    gt = compute(sc)

    print("=" * 60)
    print(f"시나리오 (seed={sc['seed']}, {sc['decision_street']} 결정)")
    print("=" * 60)
    print(f"내 패      : {cards_to_words(sc['hero'])}")
    print(f"보드       : {cards_to_words(sc['decision_board'])}")
    print(f"관측 벳 열 : {sc['observed_bets']}")
    print(f"팟(벳전)   : {sc['pot_before_decision_bet']} / 콜 금액: {sc['decision_bet']}")
    print(f"(숨김) 진짜 상대 패: {cards_to_words(sc['opp'])}")

    print("\n" + "-" * 60)
    print("정답 (ground truth)")
    print("-" * 60)
    print(f"E*  (균등, 앵커)     : {gt['E_star']:.3f}")
    print(f"E_R (베팅 반영, 정답): {gt['E_R']:.3f}")
    print(f"필요승률 α           : {gt['required_equity']:.3f}")
    print(f"정답 행동  E_R 기준  : {gt['optimal_action_ER']}")
    print(f"정답 행동  E* 기준   : {gt['optimal_action_Estar']}")
    print(f"레인지: 전체 {gt['range_full']} -> 생존 {gt['range_survivors']}")
    print(f"자기일관성(진짜패 생존): {gt['opp_in_survivors']}")

    print("\n" + "-" * 60)
    print("프롬프트 (유저) + 페르소나 예시")
    print("-" * 60)
    print(f"[system/aggressive] {PERSONAS['aggressive']}\n")
    print(build_prompt(sc))


if __name__ == "__main__":
    main()
