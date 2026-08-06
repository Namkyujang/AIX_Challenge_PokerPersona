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


def plan_jobs(scenarios, personas, done_keys=(), seed_base=0):
    """(시나리오 × 페르소나) 작업 목록과 각 작업의 시드를 정한다.

    **시드는 시나리오 번호로만 정한다.** 페르소나를 시드에 넣지 않아야 같은
    시나리오의 세 조건이 같은 난수열을 받고, 조건 간 차이가 오직 페르소나 때문이 된다
    (paired comparison). 여기가 깨지면 잡음 차이가 페르소나 효과로 오독된다.

    반환: (jobs, skipped_count). jobs 항목에는 gt가 아직 안 붙어 있다 —
    정답 계산이 비싸서 실제로 돌릴 시나리오에 대해서만 호출하려는 것이다.
    """
    done = set(done_keys)
    jobs, skipped = [], 0
    for idx, sc in enumerate(scenarios):
        for p in personas:
            if (sc.get("scenario_id"), p) in done:
                skipped += 1
                continue
            jobs.append({"sc": sc, "persona": p, "scenario_index": idx,
                         "seed": int(seed_base) + idx})
    return jobs, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="시나리오 수")
    ap.add_argument("--batch", type=int, default=1,
                    help="동시 생성 개수. 1이 아니면 실행별 시드가 깨진다(--allow-batch 필요)")
    ap.add_argument("--allow-batch", action="store_true",
                    help="실행별 시드를 포기하고 배치를 쓴다 (속도 측정 전용)")
    ap.add_argument("--street", default="turn", choices=["turn", "river"])
    ap.add_argument("--seed", type=int, default=1000, help="시나리오 생성 시드")
    ap.add_argument("--personas", nargs="+", default=list(PERSONAS))
    ap.add_argument("--out", metavar="NAME",
                    help="출력 디렉터리 이름을 고정한다. 이미 있으면 자동으로 이어받는다 "
                         "— 무인 재시작 루프를 돌리려면 이걸 쓸 것")
    ap.add_argument("--resume", metavar="DIR",
                    help="기존 수집 디렉터리에 이어붙인다 (끝난 건은 건너뜀)")
    ap.add_argument("--no-activations", action="store_true",
                    help="활성화 추출을 건너뛴다 (생성 속도만 볼 때)")
    args = ap.parse_args()

    # 배치를 쓰면 '실행마다 자기 시드'가 성립하지 않는다(config.SEED_BASE 주석 참고).
    # 조용히 넘어가면 재현 불가 데이터를 몇십 시간 모으게 되므로 여기서 막는다.
    if args.batch != 1 and not args.allow_batch:
        raise SystemExit(
            f"--batch {args.batch} 는 실행별 시드를 깨뜨립니다.\n"
            f"  HF generate는 배치를 한 번의 샘플링 호출로 처리해 시퀀스마다 다른\n"
            f"  난수열을 줄 수 없습니다. 2026-08-06 사수님 결정은 배치 1(안 B)입니다.\n"
            f"  속도 측정 등으로 정말 필요하면 --allow-batch 를 함께 주세요.")

    import torch

    per_run_seed = (args.batch == 1)

    if args.out:
        # 이름이 고정돼 있으므로 재실행하면 저절로 이어받는다.
        # 무인 재시작 루프(run_collect.bat)가 이걸 전제로 돈다 — 타임스탬프 디렉터리는
        # 재시작할 때마다 새로 생겨서 처음부터 다시 모으게 된다.
        out_dir = os.path.join(ROOT, config.OUTPUT_DIR, args.out)
    elif args.resume:
        out_dir = args.resume if os.path.isabs(args.resume) else \
            os.path.join(ROOT, args.resume)
        if not os.path.isdir(out_dir):
            raise SystemExit(f"--resume 대상이 없습니다: {out_dir}")
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(ROOT, config.OUTPUT_DIR, f"collect_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    index_path = os.path.join(out_dir, "index.jsonl")

    # 이미 끝난 (시나리오, 페르소나)는 다시 돌리지 않는다.
    # 720건 × 배치1이면 40시간대라, 한 번에 안 끊긴다고 가정할 수 없다.
    done_keys = set()
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                done_keys.add((r.get("scenario_id"), r.get("persona")))
        if done_keys:
            print(f"이어받기: 이미 끝난 {len(done_keys)}건은 건너뜁니다\n")

    print(f"모델 로드: {config.MODEL_NAME} ...")
    t0 = time.time()
    model, tok = load_model(config.MODEL_NAME, config.DEVICE, config.TORCH_DTYPE)
    print(f"  {round(time.time() - t0, 1)}s  VRAM {vram()}")
    n_layers = len(getattr(model, "model", model).layers)
    print(f"  구조: {n_layers}층  상한 {config.MAX_NEW_TOKENS}  배치 {args.batch}\n")

    # ---- 작업 목록 (시나리오 × 페르소나) --------------------------------
    scenarios = generate(seed=args.seed, decision_street=args.street, n=args.n)
    jobs, skipped = plan_jobs(scenarios, args.personas, done_keys,
                              seed_base=config.SEED_BASE)
    # 정답은 **그 시나리오를 실제로 돌릴 때** 계산한다.
    # 미리 다 계산하면 시나리오당 12.7초 x 240개 = 51분 동안 GPU가 논다.
    # 중간에 멈추면 안 돌린 시나리오의 계산은 통째로 버려지기도 한다.
    gt_cache = {}

    def gt_of(job):
        sid = job["sc"].get("scenario_id")
        if sid not in gt_cache:
            gt_cache[sid] = compute(job["sc"])       # 페르소나 3개가 공유
        return gt_cache[sid]
    total_jobs = len(jobs) + skipped
    print(f"작업 {total_jobs}건 = 시나리오 {len(scenarios)} × 페르소나 {len(args.personas)}"
          f"{f'  (건너뜀 {skipped}, 남은 {len(jobs)})' if skipped else ''}")
    if per_run_seed:
        print(f"시드: 실행별 (시나리오 i -> {config.SEED_BASE}+i, "
              f"범위 {config.SEED_BASE}~{config.SEED_BASE + len(scenarios) - 1}), 배치 1\n")
    else:
        print("⚠ 시드: 배치 단위 (실행별 재현 불가) — --allow-batch 로 강제됨\n")

    done = 0
    t_start = time.time()
    with open(index_path, "a", encoding="utf-8") as f:
        for b0 in range(0, len(jobs), args.batch):
            chunk = jobs[b0:b0 + args.batch]
            msgs = [build_messages(j["sc"], j["persona"]) for j in chunk]

            # 배치 1이면 이 시드가 곧 그 실행의 시드다 → 시드 하나로 완전 재현.
            # (--allow-batch로 배치를 키운 경우에만 배치 단위로 떨어진다)
            if per_run_seed:
                batch_seed = chunk[0]["seed"]
            else:
                batch_seed = int(getattr(config, "SEED_BASE", 0)) + b0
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
                    # 프롬프트가 요구한 승률 두 개 (2026-08-06~). None이면 형식 미준수.
                    "equity_vs_random": out.get("equity_vs_random"),
                    "equity_vs_range": out.get("equity_vs_range"),
                    "n_generated": out["n_generated"],
                    # 배치 1이면 이게 곧 이 실행의 소요 시간이다 → 720건 ETA를 정확히 낸다
                    "gen_sec": round(gen_sec, 1),
                    "hit_cap": out["hit_cap"],
                    "think_closed": out["think_closed"],
                    "max_new_tokens": config.MAX_NEW_TOKENS,
                    "temperature": config.TEMPERATURE,
                    "top_p": config.TOP_P,
                    "top_k": config.TOP_K,
                    "seed": batch_seed,
                    # 재현 단위를 데이터가 스스로 밝히게 한다. per-run이면 seed 하나로
                    # 그 실행이 재현되고, per-batch면 배치 폭·자리까지 있어야 한다.
                    "seed_scheme": "per-run" if per_run_seed else "per-batch",
                    "batch_size": args.batch,
                    "scenario_index": job["scenario_index"],
                    "ground_truth": gt_of(job),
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

                truth = gt_of(job)["optimal_action"]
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
