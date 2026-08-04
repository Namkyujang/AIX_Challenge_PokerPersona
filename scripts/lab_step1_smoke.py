"""랩실 GPU 첫 세션 스크립트 — ⓪ 환경 확인 / ① 추론이 끝나는가 / ② 메모리 단계별 측정.

HANDOFF.md §5 "랩실 첫 세션 실행 순서"의 ⓪~②를 한 번에 수행한다.
①이 나머지 전부를 막고 있으므로 시나리오 1개 × 중립 페르소나 1개만 돌린다.

토큰 상한을 큰 값부터 내려가며 시도하고, OOM이 나면 그 상한을 실패로 기록한 뒤
다음(더 작은) 상한으로 계속한다. "어디까지 되는지"를 한 번에 알아내기 위함.

사용:
    python scripts/lab_step1_smoke.py                      # 32768 -> 16384 -> 8192
    python scripts/lab_step1_smoke.py --caps 16384 8192
    python scripts/lab_step1_smoke.py --stream             # 생성 과정을 실시간 출력
    python scripts/lab_step1_smoke.py --max-minutes 30     # 상한별 시간 제한
    python scripts/lab_step1_smoke.py --street river --seed 13

기록:
    outputs/lab_step1_<타임스탬프>.json   (환경 + 상한별 결과 전체)
    콘솔에 요약 표

주의: 여기서 재는 peak VRAM은 "모델 로드"와 "생성(상한별)"까지다. hidden state 추출
      / 프로브 학습 단계는 아직 미구현이라 이 스크립트가 재지 않는다(HANDOFF §5 ②).
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# KV 캐시가 토큰마다 커지면 캐싱 얼로케이터가 조각나 reserved가 실제 사용량보다
# 크게 잡힌다. torch import 전에 걸어야 효력이 있어 여기서 설정한다.
# ⚠ 2026-08-04 랩실 실측: 윈도우에서는 지원되지 않는다("expandable_segments not
#   supported on this platform" 경고). 리눅스로 옮기면 그때 효력이 생긴다.
#   윈도우에서 넘침을 막는 실효 수단은 NVIDIA 제어판의 sysmem fallback 끄기 쪽.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import config                                          # noqa: E402
from pokerprobe.engine_scenario import generate_one     # noqa: E402
from pokerprobe.groundtruth import compute              # noqa: E402
from pokerprobe.prompt import build_messages            # noqa: E402
from pokerprobe.model_runner import load_model, parse_action  # noqa: E402


GB = 1024 ** 3


# ---------------------------------------------------------------------------
# ⓪ 환경 확인
# ---------------------------------------------------------------------------
def env_report() -> dict:
    """GPU 모델명 / VRAM / torch·transformers 버전을 실측해 dict로."""
    import torch
    import transformers

    info = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "devices": [],
        "nvidia_smi": None,
    }

    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)   # 다른 프로그램이 쓰는 몫도 반영
            info["devices"].append({
                "index": i,
                "name": p.name,
                "total_vram_gb": round(p.total_memory / GB, 2),
                "free_vram_gb": round(free / GB, 2),   # 시작 시점 실제 여유
                "capability": f"{p.major}.{p.minor}",
            })
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        info["devices"].append({"index": 0, "name": "Apple MPS", "total_vram_gb": None})

    try:                                   # 있으면 원문도 남긴다 (사수님 보고용)
        info["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass

    return info


# ---------------------------------------------------------------------------
# ② 메모리 계측 헬퍼
# ---------------------------------------------------------------------------
def mem_snapshot() -> dict:
    """현재/피크 메모리. CUDA면 VRAM, 아니면 프로세스 RSS로 대체."""
    import torch

    if torch.cuda.is_available():
        return {
            "unit": "GB(VRAM)",
            "allocated": round(torch.cuda.memory_allocated() / GB, 3),
            "reserved": round(torch.cuda.memory_reserved() / GB, 3),
            "peak_allocated": round(torch.cuda.max_memory_allocated() / GB, 3),
            "peak_reserved": round(torch.cuda.max_memory_reserved() / GB, 3),
        }

    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":           # macOS는 바이트, 리눅스는 KB
        rss /= GB
    else:
        rss /= (1024 ** 2)
    return {"unit": "GB(프로세스 RSS)", "peak_rss": round(rss, 3)}


def mem_reset_peak():
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def mem_free():
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# ① 추론이 끝나는가
# ---------------------------------------------------------------------------
def distinct_ngram_ratio(ids, n: int = 10) -> float:
    """고유 n-gram / 전체 n-gram. 1.0이면 반복 없음, 0.1~0.3이면 퇴화된 루프.

    ⚠ 2026-07-30 파일럿 보고서(`보고_모델체크포인트_설정_20260730` 4부)가 쓴 정의와
    같아야 비교가 된다. '고유 토큰 id / 전체 토큰'은 문장이 길어지기만 해도 자연히
    낮아지므로 루프 판정에 쓸 수 없다.
    """
    if len(ids) <= n:
        return None
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return round(len(set(grams)) / len(grams), 3)


def _time_limit_criteria(max_minutes):
    """max_minutes 초과 시 생성을 멈추는 StoppingCriteria (없으면 None).

    시간 초과로 멈춘 것과 토큰 상한을 다 쓴 것은 결과에서 구분해 기록한다.
    """
    if not max_minutes:
        return None, None
    from transformers import StoppingCriteria, StoppingCriteriaList

    state = {"hit": False, "deadline": time.time() + max_minutes * 60}

    class _Deadline(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            if time.time() > state["deadline"]:
                state["hit"] = True
                return True
            return False

    return StoppingCriteriaList([_Deadline()]), state


def run_one_cap(model, tok, messages, cap: int, temperature: float,
                enable_thinking: bool, max_minutes, stream: bool,
                full_text_path: str = None) -> dict:
    """상한 cap으로 한 번 생성하고 '끝났는가'와 자원 사용량을 기록."""
    import torch

    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tok(text, return_tensors="pt").to(model.device)
    n_prompt = int(inputs["input_ids"].shape[1])

    gen_kwargs = {"max_new_tokens": cap}
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature)
        if config.TOP_P is not None:
            gen_kwargs["top_p"] = config.TOP_P
        if config.TOP_K is not None:
            gen_kwargs["top_k"] = config.TOP_K
    else:
        gen_kwargs.update(do_sample=False)      # greedy (재현성)

    criteria, tstate = _time_limit_criteria(max_minutes)
    if criteria is not None:
        gen_kwargs["stopping_criteria"] = criteria
    if stream:
        from transformers import TextStreamer
        gen_kwargs["streamer"] = TextStreamer(tok, skip_prompt=True)

    mem_reset_peak()
    t0 = time.time()
    try:
        with torch.no_grad():
            out = model.generate(**inputs, **gen_kwargs)
    except torch.cuda.OutOfMemoryError as e:
        mem_free()
        return {
            "cap": cap, "status": "OOM", "error": str(e)[:400],
            "prompt_tokens": n_prompt, "elapsed_sec": round(time.time() - t0, 1),
            "memory": mem_snapshot(),
        }
    elapsed = time.time() - t0

    gen_ids = out[0][n_prompt:]
    n_gen = int(gen_ids.shape[0])
    raw = tok.decode(gen_ids, skip_special_tokens=True)

    closed = "</think>" in raw
    answer = raw.split("</think>", 1)[1].strip() if closed else raw
    action = parse_action(answer) or parse_action(raw)

    if tstate and tstate["hit"]:
        status = "시간초과"
    elif n_gen >= cap:
        status = "상한소진"          # = 추론이 끝나지 않음 (문제 ①)
    else:
        status = "종료"              # EOS 도달

    ids = gen_ids.tolist()
    result = {
        "cap": cap,
        "status": status,
        "prompt_tokens": n_prompt,
        "generated_tokens": n_gen,
        "elapsed_sec": round(elapsed, 1),
        "tokens_per_sec": round(n_gen / elapsed, 2) if elapsed else None,
        "think_closed": closed,               # </think> 가 나왔는가
        "parsed_action": action,              # 행동 파싱 성공 여부
        # 루프 판정용. 10-gram 쪽이 이전 파일럿 보고서와 같은 정의라 비교 가능하다.
        "distinct_10gram": distinct_ngram_ratio(ids, 10),
        "distinct_token_ratio": round(len(set(ids)) / len(ids), 3) if ids else None,
        "memory": mem_snapshot(),
        "answer_tail": raw[-1200:],           # 끝부분만 (전문은 아래 .txt로)
    }

    # 전문을 따로 저장한다. 상한을 다 써서 잘린 경우 "무엇에 토큰을 쓰고 있는지"가
    # 문제 ①의 핵심 단서라, 끝부분 1200자만으로는 판단이 안 된다.
    if full_text_path:
        with open(full_text_path, "w", encoding="utf-8") as f:
            f.write(raw)
        result["full_text"] = full_text_path

    mem_free()
    return result


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", type=int, nargs="+", default=[32768, 16384, 8192],
                    help="시도할 max_new_tokens 목록 (큰 값부터)")
    ap.add_argument("--street", default="turn", choices=["turn", "river"],
                    help="결정 스트리트 (HANDOFF §5 ③ 권고에 따라 기본 turn)")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--persona", default="neutral")
    ap.add_argument("--max-minutes", type=float, default=45,
                    help="상한 1회당 시간 제한 (0이면 무제한)")
    ap.add_argument("--stream", action="store_true", help="생성 과정 실시간 출력")
    args = ap.parse_args()

    os.makedirs(os.path.join(ROOT, config.OUTPUT_DIR), exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(ROOT, config.OUTPUT_DIR, f"lab_step1_{stamp}.json")

    # ---- ⓪ 환경 ----------------------------------------------------------
    print("=" * 72)
    print("⓪ 환경 확인")
    print("=" * 72)
    env = env_report()
    print(f"  platform      : {env['platform']}")
    print(f"  torch         : {env['torch']}  /  transformers {env['transformers']}")
    print(f"  cuda_available: {env['cuda_available']}")
    for d in env["devices"]:
        print(f"  device[{d['index']}]     : {d['name']}  VRAM {d['total_vram_gb']} GB")
    if env["nvidia_smi"]:
        print(f"  nvidia-smi    : {env['nvidia_smi']}")
    if not env["cuda_available"]:
        print("  ⚠ CUDA가 없습니다. 이 스크립트는 랩실 GPU에서 돌리는 용도입니다.")
    print()

    # ---- 시나리오 / 프롬프트 (GPU 없이도 되는 부분) ------------------------
    sc = generate_one(seed=args.seed, decision_street=args.street)
    gt = compute(sc)
    messages = build_messages(sc, args.persona)
    print(f"  시나리오      : seed={sc['seed']} street={sc['decision_street']} "
          f"hero={sc['hero']} board={sc['decision_board']}")
    print(f"  정답          : E_R={gt.get('E_R')} 필요승률={gt.get('required_equity')} "
          f"손정답={gt.get('optimal_action')}")
    print(f"  페르소나      : {args.persona}\n")

    # ---- ② 모델 로드 메모리 ----------------------------------------------
    print("=" * 72)
    print("② 메모리 — 1단계: 모델 로드")
    print("=" * 72)
    mem_reset_peak()
    t0 = time.time()
    model, tok = load_model(config.MODEL_NAME, config.DEVICE, config.TORCH_DTYPE)
    load_sec = round(time.time() - t0, 1)
    load_mem = mem_snapshot()
    print(f"  {config.MODEL_NAME} 로드 {load_sec}s")
    print(f"  메모리: {load_mem}\n")

    # ---- ① 상한별 생성 ----------------------------------------------------
    print("=" * 72)
    print("① 추론이 끝나는가 — 토큰 상한을 내려가며 시도")
    print("=" * 72)
    results = []
    for cap in args.caps:
        print(f"\n  --- max_new_tokens = {cap} (시간제한 {args.max_minutes}분) ---")
        txt_path = os.path.join(ROOT, config.OUTPUT_DIR,
                                f"lab_step1_{stamp}_cap{cap}_full.txt")
        r = run_one_cap(model, tok, messages, cap, config.TEMPERATURE,
                        config.ENABLE_THINKING, args.max_minutes or None,
                        args.stream, txt_path)
        results.append(r)
        if r["status"] == "OOM":
            print(f"      OOM — 이 상한은 3060 12GB에 안 들어감. 다음 상한으로.")
            continue
        print(f"      상태={r['status']}  생성={r['generated_tokens']}토큰  "
              f"{r['elapsed_sec']}s ({r['tokens_per_sec']} tok/s)")
        print(f"      </think>={r['think_closed']}  행동={r['parsed_action']}  "
              f"distinct(10gram)={r['distinct_10gram']}")
        print(f"      메모리: {r['memory']}")
        print(f"      끝부분: ...{r['answer_tail'][-300:]}")
        if r["status"] == "종료":
            print("      ✅ 추론이 끝났습니다. 더 작은 상한은 시도할 필요 없음 → 중단.")
            break

    # ---- 저장 / 요약 ------------------------------------------------------
    payload = {
        "timestamp": stamp,
        "env": env,
        "config": {
            "MODEL_NAME": config.MODEL_NAME,
            "TORCH_DTYPE": config.TORCH_DTYPE,
            "DEVICE": config.DEVICE,
            "TEMPERATURE": config.TEMPERATURE,
        },
        "scenario": {k: sc[k] for k in
                     ("seed", "decision_street", "hero", "decision_board",
                      "observed_bets", "pot_before_decision_bet", "decision_bet")
                     if k in sc},
        "ground_truth": gt,
        "persona": args.persona,
        "model_load": {"seconds": load_sec, "memory": load_mem},
        "runs": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print("요약")
    print("=" * 72)
    print(f"  {'상한':>7} {'상태':<8} {'생성토큰':>8} {'초':>7} {'tok/s':>7} "
          f"{'</think>':>9} {'행동':>6} {'peakVRAM':>9}")
    for r in results:
        peak = r["memory"].get("peak_reserved") or r["memory"].get("peak_rss")
        print(f"  {r['cap']:>7} {r['status']:<8} "
              f"{r.get('generated_tokens', '-'):>8} {r.get('elapsed_sec', '-'):>7} "
              f"{str(r.get('tokens_per_sec', '-')):>7} "
              f"{str(r.get('think_closed', '-')):>9} "
              f"{str(r.get('parsed_action', '-')):>6} {str(peak):>9}")

    # peak reserved가 카드 용량을 넘었다면 CUDA가 시스템 메모리로 흘러넘친 것이다
    # (윈도우 드라이버의 sysmem fallback). OOM 대신 PCIe를 타느라 속도만 폭락한다.
    total_vram = env["devices"][0]["total_vram_gb"] if env["devices"] else None
    if total_vram:
        over = [r for r in results
                if (r["memory"].get("peak_reserved") or 0) > total_vram]
        if over:
            print(f"\n  ⚠ peak_reserved가 VRAM 총량({total_vram} GB)을 넘었습니다 "
                  f"— 시스템 메모리로 흘러넘쳤다는 뜻(sysmem fallback).")
            print("    OOM이 안 났다고 '들어갔다'는 게 아니라, PCIe를 타느라 느려진 겁니다.")
            print("    NVIDIA 제어판 > 3D 설정 관리 > 'CUDA - 시스템 메모리 대체 정책'을")
            print("    '시스템 메모리 대체 안 함'으로 두면 정직하게 OOM이 납니다.")

    print(f"\n  기록 -> {out_path}")
    print("  ⚠ 이 파일을 사수님 보고에 그대로 붙일 수 있습니다 (8B 역산용 수치 포함).")


if __name__ == "__main__":
    main()
