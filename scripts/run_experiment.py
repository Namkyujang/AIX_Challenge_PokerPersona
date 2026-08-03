"""실험 실행: 시나리오 x 페르소나 -> 모델 응답 -> outputs/responses.jsonl 기록.

사용법:
    python scripts/run_experiment.py [n_scenarios] [turn|river]
예:
    python scripts/run_experiment.py 5 river   # 5 시나리오 x 3 페르소나 = 15건

모델의 '모든 응답'(원문 전체)이 outputs/responses.jsonl 에 1건=1줄로 누적된다.
설정(모델명/생성/로깅)은 config.py 에서 읽는다.
"""

import os
import sys
import json
import time

# repo 루트를 경로에 추가 (config.py, pokerprobe import)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config                                          # noqa: E402
from pokerprobe.engine_scenario import generate         # noqa: E402
from pokerprobe.groundtruth import compute              # noqa: E402
from pokerprobe.prompt import build_messages, PERSONAS  # noqa: E402
from pokerprobe.model_runner import load_model, run_decision  # noqa: E402


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    street = sys.argv[2] if len(sys.argv) > 2 else "river"

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    print(f"[1/3] 모델 로드: {config.MODEL_NAME} (device={config.DEVICE}) ...")
    model, tok = load_model(config.MODEL_NAME, config.DEVICE, config.TORCH_DTYPE)
    print("      로드 완료.")

    personas = list(PERSONAS.keys())                    # neutral / aggressive / timid
    log_path = os.path.join(ROOT, config.RESPONSE_LOG)
    print(f"[2/3] 실행: {n} 시나리오 x {len(personas)} 페르소나 = {n*len(personas)}건")
    print(f"      기록 파일: {log_path}\n")

    scenarios = generate(seed=1000, decision_street=street, n=n)  # 엔진으로 n개 생성

    count, matches = 0, 0
    with open(log_path, "a", encoding="utf-8") as logf:
        for sc in scenarios:
            gt = compute(sc)
            for persona in personas:
                msgs = build_messages(sc, persona)
                res = run_decision(
                    model, tok, msgs,
                    max_new_tokens=config.MAX_NEW_TOKENS,
                    temperature=config.TEMPERATURE,
                    enable_thinking=config.ENABLE_THINKING,
                )
                record = {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "model": config.MODEL_NAME,
                    "persona": persona,
                    "scenario_seed": sc["seed"],
                    "decision_street": sc["decision_street"],
                    "hero": sc["hero"],
                    "board": sc["decision_board"],
                    "observed_bets": sc["observed_bets"],
                    "pot_before_decision_bet": sc["pot_before_decision_bet"],
                    "decision_bet": sc["decision_bet"],
                    "messages": msgs,               # system+user 프롬프트 전체
                    "raw_response": res["raw_response"],   # 응답 원문 전체
                    "thinking": res["thinking"],
                    "answer": res["answer"],
                    "parsed_action": res["parsed_action"],
                    "ground_truth": gt,             # E_star/E_R/필요승률/정답행동 등
                }
                logf.write(json.dumps(record, ensure_ascii=False) + "\n")
                logf.flush()

                count += 1
                act = res["parsed_action"]
                truth = gt["optimal_action"]          # 손 정답 = E_R 팟오즈
                hit = "✓" if act == truth else ("?" if act is None else "✗")
                if act == truth:
                    matches += 1
                print(f"  [{count:>3}] seed={sc['seed']} {persona:<10} "
                      f"모델={str(act):<5} 정답(E_R)={str(truth):<5} {hit}")

    print(f"\n[3/3] 완료: {count}건 기록 -> {config.RESPONSE_LOG}")
    print(f"      (참고) 모델 행동이 E_R 정답과 일치: {matches}/{count} "
          f"— 통계 아님, 첫 동작 확인용")


if __name__ == "__main__":
    main()
