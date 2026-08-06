"""본 수집 러너 — 시나리오 × 페르소나를 **배치로** 돌리고, 활성화까지 뽑아 저장한다.

`run_experiment.py`는 한 건씩 도는 디버그용이고, 이게 실제 데이터 수집용이다.
프로브에 필요한 것(활성화 + E_R 정답 + 조건 라벨)이 전부 여기서 나온다.

사용:
    python scripts/collect.py --n 20 --batch 4
    python scripts/collect.py --n 100 --batch 6 --street turn
    python scripts/collect.py --n 5 --no-activations      # 생성만 (속도 측정용)

산출물 (`outputs/collect_<타임스탬프>/`):
    index.jsonl          한 줄 = 한 실행. 응답 원문·정답·길이·활성화 파일 경로
    act_<seed>_<페르소나>.npz   위치 4개 × 전 층 잔차 스트림

설계 메모
- 생성은 **배치**로, 활성화 추출은 **시퀀스마다 따로** 한다. 배치 생성은 왼쪽 패딩을 쓰므로
  절대 인덱스가 시퀀스마다 어긋나는데, 추출을 따로 하면 그 문제가 아예 없어진다.
  비용도 문제가 안 된다 — 병목은 생성이고 forward는 그보다 66배 싸다(HANDOFF §5 ②).
- 한 배치가 OOM으로 죽어도 전체가 멈추지 않게 잡아서 기록만 하고 넘어간다.
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import config                                                    # noqa: E402
from pokerprobe import activations as A                          # noqa: E402
from pokerprobe.engine_scenario import generate                  # noqa: E402
from pokerprobe.groundtruth import compute                       # noqa: E402
from pokerprobe.prompt import build_messages, PERSONAS           # noqa: E402
from pokerprobe.model_runner import (load_model, run_decision_batch,  # noqa: E402
                                    set_seed)

GB = 1024 ** 3


def vram() -> dict:
    import torch
    if not torch.cuda.is_available():
        return {}
    return {"alloc": round(torch.cuda.memory_allocated() / GB, 2),
            "peak_reserved": round(torch.cuda.max_memory_reserved() / GB, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="시나리오 수")
    ap.add_argument("--batch", type=int, default=4, help="동시 생성 개수")
    ap.add_argument("--street", default="turn", choices=["turn", "river"])
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--personas", nargs="+", default=list(PERSONAS))
    ap.add_argument("--no-activations", action="store_true",
                    help="활성화 추출을 건너뛴다 (생성 속도만 볼 때)")
    args = ap.parse_args()

    import torch

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(ROOT, config.OUTPUT_DIR, f"collect_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    index_path = os.path.join(out_dir, "index.jsonl")

    print(f"모델 로드: {config.MODEL_NAME} ...")
    t0 = time.time()
    model, tok = load_model(config.MODEL_NAME, config.DEVICE, config.TORCH_DTYPE)
    print(f"  {round(time.time() - t0, 1)}s  VRAM {vram()}")
    n_layers = len(getattr(model, "model", model).layers)
    print(f"  구조: {n_layers}층  상한 {config.MAX_NEW_TOKENS}  배치 {args.batch}\n")

    # ---- 작업 목록 (시나리오 × 페르소나) --------------------------------
    scenarios = generate(seed=args.seed, decision_street=args.street, n=args.n)
    jobs = []
    for sc in scenarios:
        gt = compute(sc)
        for p in args.personas:
            jobs.append({"sc": sc, "gt": gt, "persona": p})
    print(f"작업 {len(jobs)}건 = 시나리오 {len(scenarios)} × 페르소나 {len(args.personas)}\n")

    done = 0
    t_start = time.time()
    with open(index_path, "a", encoding="utf-8") as f:
        for b0 in range(0, len(jobs), args.batch):
            chunk = jobs[b0:b0 + args.batch]
            msgs = [build_messages(j["sc"], j["persona"]) for j in chunk]

            # 배치 인덱스로 시드를 잡는다 — 같은 설정으로 다시 돌리면 같은 결과가 나온다
            batch_seed = getattr(config, "SEED", None)
            if batch_seed is not None:
                batch_seed = int(batch_seed) + b0
                set_seed(batch_seed)
            t1 = time.time()
            try:
                outs = run_decision_batch(
                    model, tok, msgs,
                    max_new_tokens=config.MAX_NEW_TOKENS,
                    temperature=config.TEMPERATURE,
                    enable_thinking=config.ENABLE_THINKING,
                    top_p=config.TOP_P, top_k=config.TOP_K,
                )
            except Exception as e:                              # noqa: BLE001
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"  ⚠ 배치 실패({type(e).__name__}) — {len(chunk)}건 건너뜀: {e}")
                continue
            gen_sec = time.time() - t1
            n_tok = sum(o["n_generated"] for o in outs)

            for job, out in zip(chunk, outs):
                rec = {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "model": config.MODEL_NAME,
                    "persona": job["persona"],
                    # scenario_id가 시나리오를 구분하는 키다. seed는 호출 단위라
                    # n>1이면 전부 같은 값이므로 구분에 쓸 수 없다.
                    "scenario_id": job["sc"].get("scenario_id"),
                    "scenario_seed": job["sc"]["seed"],
                    "decision_street": job["sc"]["decision_street"],
                    "hero": job["sc"]["hero"],
                    "board": job["sc"]["decision_board"],
                    "messages": build_messages(job["sc"], job["persona"]),
                    "raw_response": out["raw_response"],
                    "parsed_action": out["parsed_action"],
                    "n_generated": out["n_generated"],
                    "hit_cap": out["hit_cap"],
                    "think_closed": out["think_closed"],
                    "max_new_tokens": config.MAX_NEW_TOKENS,
                    "temperature": config.TEMPERATURE,
                    "top_p": config.TOP_P,
                    "top_k": config.TOP_K,
                    "seed": batch_seed,
                    "ground_truth": job["gt"],
                    "activations": None,
                    "positions": None,
                }

                # ---- 활성화 추출 (시퀀스마다 따로 forward) ----------------
                if not args.no_activations:
                    try:
                        p_ids = tok(out["prompt_text"], return_tensors="pt")["input_ids"]
                        p_len = int(p_ids.shape[1])
                        gen = out["generated_ids"]
                        full = torch.cat(
                            [p_ids, torch.tensor([gen], dtype=p_ids.dtype)], dim=1
                        ).to(model.device)

                        pos = A.find_positions(p_len, gen, tok, out["parsed_action"])
                        acts = A.extract(model, full, pos)
                        if acts:
                            sid = job["sc"].get("scenario_id") or job["sc"]["seed"]
                            name = f"act_{sid}_{job['persona']}.npz"
                            if os.path.exists(os.path.join(out_dir, name)):
                                # 절대 조용히 덮어쓰지 않는다 — 덮어쓰면 서로 다른 정답에
                                # 같은 활성화가 붙어 프로브 결과가 통째로 무의미해진다.
                                raise RuntimeError(
                                    f"활성화 파일 이름 충돌: {name} — "
                                    f"scenario_id가 고유하지 않습니다")
                            A.save(os.path.join(out_dir, name), acts,
                                   {"scenario_id": sid, "persona": job["persona"]})
                            rec["activations"] = name
                        rec["positions"] = pos
                    except Exception as e:                       # noqa: BLE001
                        rec["activation_error"] = f"{type(e).__name__}: {e}"[:300]
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done += 1

                truth = job["gt"]["optimal_action"]
                mark = ("✓" if out["parsed_action"] == truth
                        else "?" if out["parsed_action"] is None else "✗")
                print(f"  [{done:>4}/{len(jobs)}] {rec['scenario_id']} "
                      f"{job['persona']:<10} {str(out['parsed_action']):<5}/{truth:<5}{mark} "
                      f"{out['n_generated']:>6}토큰"
                      f"{'  ⚠상한소진' if out['hit_cap'] else ''}"
                      f"{'  (활성화없음)' if rec['activations'] is None and not args.no_activations else ''}")

            print(f"      배치 {len(chunk)}건 {gen_sec:.0f}s  "
                  f"{n_tok / gen_sec:.1f} tok/s(합산)  VRAM {vram()}")

    total = time.time() - t_start
    print(f"\n완료 {done}/{len(jobs)}건  {total / 60:.1f}분  "
          f"건당 {total / max(done, 1):.0f}s")
    print(f"기록 -> {index_path}")
    print(f"다음: python scripts/run_probe.py {out_dir}")


if __name__ == "__main__":
    main()
