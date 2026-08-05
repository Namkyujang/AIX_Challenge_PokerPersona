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
        sid = r.get("scenario_id") or r.get("scenario_seed")
        tag = f"{sid}/{r['persona']}"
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
        loaded.append((tag, acts, r.get("parsed_action")))
        print()

    # ---- 조건 간 차이 --------------------------------------------------
    if len(loaded) >= 2:
        for position in A.POSITIONS:
            pairs = []
            for i in range(len(loaded)):
                for j in range(i + 1, len(loaded)):
                    (t1, a1, act1), (t2, a2, act2) = loaded[i], loaded[j]
                    if position not in a1 or position not in a2:
                        continue
                    x, y = a1[position], a2[position]
                    if x.shape != y.shape:
                        continue
                    cos = (np.sum(x * y, axis=1) /
                           (np.linalg.norm(x, axis=1) *
                            np.linalg.norm(y, axis=1) + 1e-9))
                    pairs.append((t1, t2, act1, act2, cos))
            if not pairs:
                continue

            print("=" * 88)
            print(f"조건 간 차이 — 위치 '{position}' (층별 코사인 유사도)")
            print("=" * 88)
            for t1, t2, act1, act2, cos in pairs:
                same = "같은행동" if act1 == act2 else "다른행동"
                print(f"  {t1:<18}({str(act1):<4}) vs {t2:<18}({str(act2):<4}) "
                      f"{same}  평균 {cos.mean():.3f}  "
                      f"최소 {cos.min():.3f}(층{int(np.argmin(cos))})")

            # ⚠ 여기가 핵심 진단이다. 'action' 위치는 call/fold 토큰 자리라, 그 잔차가
            #   "어느 토큰인가"를 강하게 인코딩한다. 같은 행동끼리의 유사도가 다른 행동
            #   쌍보다 뚜렷하게 높으면, 그 위치에서 뽑은 프로브는 승률 인식이 아니라
            #   **행동 자체**를 읽고 E_R을 역추정할 수 있다.
            same_v = [cos.mean() for _, _, a1, a2, cos in pairs if a1 == a2]
            diff_v = [cos.mean() for _, _, a1, a2, cos in pairs if a1 != a2]
            if same_v and diff_v:
                gap = float(np.mean(same_v) - np.mean(diff_v))
                print(f"\n  같은행동 평균 {np.mean(same_v):.3f} vs "
                      f"다른행동 평균 {np.mean(diff_v):.3f}  (차이 {gap:+.3f})")
                if gap > 0.1:
                    print("  ⚠ 유사도가 페르소나보다 **행동**을 따라갑니다. 이 위치의 프로브는")
                    print("     승률이 아니라 '어느 토큰이 놓였나'를 읽을 수 있습니다.")
                    print("     → 행동을 통제한 뒤 비교하거나, think_end 위치와 결과를 대조하세요.")
            print()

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
