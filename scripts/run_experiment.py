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
from pokerprobe.model_runner import load_model, run_decision, set_seed  # noqa: E402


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
                # 건마다 시드를 잡는다. 배치가 없으므로 여기서는 **시퀀스 단위**로
                # 재현된다 — 같은 (시나리오, 페르소나)면 항상 같은 응답이 나온다.
                run_seed = (int(getattr(config, "SEED", 0)) + count)
                set_seed(run_seed)
                t0 = time.time()
                # 12GB 카드에서는 긴 추론 하나가 OOM을 낼 수 있다. 한 건 때문에
                # 몇 시간짜리 배치가 통째로 죽으면 안 되므로 잡아서 기록만 하고 넘어간다.
                try:
                    res = run_decision(
                        model, tok, msgs,
                        max_new_tokens=config.MAX_NEW_TOKENS,
                        temperature=config.TEMPERATURE,
                        enable_thinking=config.ENABLE_THINKING,
                        top_p=config.TOP_P, top_k=config.TOP_K,
                    )
                except Exception as e:                       # noqa: BLE001
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    res = {"raw_response": "", "thinking": "", "answer": "",
                           "parsed_action": None, "n_generated": 0,
                           "hit_cap": False, "think_closed": False,
                           "error": f"{type(e).__name__}: {e}"[:500]}
                    print(f"      ⚠ 실패({persona}): {type(e).__name__} — 기록하고 계속")
                elapsed = round(time.time() - t0, 1)
                record = {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "model": config.MODEL_NAME,
                    "persona": persona,
                    "scenario_id": sc.get("scenario_id"),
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
                    # 길이 아티팩트 점검용 — 조건별로 반드시 비교할 것
                    "n_generated": res.get("n_generated"),
                    "hit_cap": res.get("hit_cap"),
                    "think_closed": res.get("think_closed"),
                    "elapsed_sec": elapsed,
                    # 생성 파라미터를 건마다 남긴다 — 없으면 greedy 결과와 샘플링 결과가
                    # 나중에 한 덩어리로 섞여서 길이·루프 통계가 오염된다(2026-08-04 실제로 겪음)
                    "max_new_tokens": config.MAX_NEW_TOKENS,
                    "temperature": config.TEMPERATURE,
                    "top_p": config.TOP_P,
                    "top_k": config.TOP_K,
                    "seed": run_seed,
                    "error": res.get("error"),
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
                      f"모델={str(act):<5} 정답(E_R)={str(truth):<5} {hit}  "
                      f"{res.get('n_generated')}토큰 {elapsed}s "
                      f"{'⚠상한소진' if res.get('hit_cap') else ''}")

    print(f"\n[3/3] 완료: {count}건 기록 -> {config.RESPONSE_LOG}")
    print(f"      (참고) 모델 행동이 E_R 정답과 일치: {matches}/{count} "
          f"— 통계 아님, 첫 동작 확인용")


if __name__ == "__main__":
    main()
