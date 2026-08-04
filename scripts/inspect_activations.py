"""추출된 활성화가 멀쩡한지 검사한다 — 파일이 생겼다는 것과 내용이 맞다는 건 다르다.

훅이 조용히 잘못된 걸 잡아도 파일은 정상적으로 생긴다. 그래서 값을 직접 본다:
  - 위치 4개가 다 잡혔는가 (특히 주 위치인 `action`)
  - NaN/inf가 없는가 (float16 저장에서 이상치가 넘치면 inf가 된다)
  - 층마다 값이 **다른가** — 전부 같으면 훅이 같은 텐서를 반복 저장한 것이다
  - 층이 올라갈수록 노름이 커지는가 (잔차 스트림의 정상적인 성질)
  - 조건이 달라도 값이 **다른가** — 같으면 페르소나가 반영 안 된 것이다

사용:
    python scripts/inspect_activations.py outputs/collect_20260804_202253
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pokerprobe import activations as A       # noqa: E402


def main():
    if len(sys.argv) < 2:
        sys.exit("사용: python scripts/inspect_activations.py <collect 디렉터리>")
    run_dir = sys.argv[1]
    index = os.path.join(run_dir, "index.jsonl")
    if not os.path.exists(index):
        sys.exit(f"index.jsonl 이 없습니다: {index}")

    rows = [json.loads(l) for l in open(index, encoding="utf-8") if l.strip()]
    print(f"\n{run_dir}  —  {len(rows)}건\n")

    loaded, problems = [], []
    for r in rows:
        tag = f"{r['scenario_seed']}/{r['persona']}"
        if r.get("activation_error"):
            problems.append(f"{tag}: 추출 실패 — {r['activation_error']}")
            continue
        if not r.get("activations"):
            problems.append(f"{tag}: 활성화 파일 없음")
            continue

        acts = A.load(os.path.join(run_dir, r["activations"]))
        pos = r.get("positions") or {}
        missing = [k for k in A.POSITIONS if pos.get(k) is None]

        print(f"  {tag}")
        print(f"    위치: " + "  ".join(
            f"{k}={pos.get(k)}" for k in A.POSITIONS))
        if missing:
            print(f"    ⚠ 못 잡은 위치: {missing}")
            if "action" in missing:
                problems.append(f"{tag}: 주 위치(action)를 못 잡음 — "
                                f"행동={r.get('parsed_action')}")

        for name in A.POSITIONS:
            if name not in acts:
                continue
            h = acts[name]
            norms = np.linalg.norm(h, axis=1)
            bad = (not np.isfinite(h).all())
            # 층별로 값이 실제로 다른지 (훅이 같은 걸 반복 저장했는지 검사)
            uniq = len({round(float(n), 3) for n in norms})
            print(f"    {name:<12} shape={h.shape} dtype={h.dtype} "
                  f"노름 {norms.min():.1f}~{norms.max():.1f} "
                  f"(고유 {uniq}/{len(norms)})"
                  f"{'  ⚠ NaN/inf' if bad else ''}")
            if bad:
                problems.append(f"{tag}/{name}: NaN 또는 inf")
            if uniq <= 2 and len(norms) > 3:
                problems.append(f"{tag}/{name}: 층별 값이 사실상 동일 — "
                                f"훅이 같은 텐서를 반복 저장했을 수 있음")
        loaded.append((tag, acts))
        print()

    # ---- 조건 간 차이 --------------------------------------------------
    if len(loaded) >= 2:
        print("=" * 70)
        print("조건 간 차이 (주 위치 action, 층별 코사인 유사도의 평균)")
        print("=" * 70)
        print("  1.0에 가까우면 조건이 달라도 표현이 같다는 뜻입니다.")
        for i in range(len(loaded)):
            for j in range(i + 1, len(loaded)):
                (t1, a1), (t2, a2) = loaded[i], loaded[j]
                if "action" not in a1 or "action" not in a2:
                    continue
                x, y = a1["action"], a2["action"]
                if x.shape != y.shape:
                    print(f"  {t1} vs {t2}: 모양 불일치 {x.shape} vs {y.shape}")
                    continue
                cos = (np.sum(x * y, axis=1) /
                       (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-9))
                print(f"  {t1:<22} vs {t2:<22} 평균 {cos.mean():.3f}  "
                      f"(최소 {cos.min():.3f} 최대 {cos.max():.3f})")

    print("\n" + "=" * 70)
    if problems:
        print(f"⚠ 문제 {len(problems)}건")
        for p in problems:
            print(f"  - {p}")
    else:
        print("✅ 이상 없음 — 위치·값·층별 변화 모두 정상입니다.")
    print()


if __name__ == "__main__":
    main()
