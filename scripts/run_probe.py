"""⑤ linear probe 실행 — collect.py가 모은 활성화로 층 스윕을 돌리고 표를 낸다.

보고서 3.2.2~3.2.3:
  조건마다 따로 / 전 층에서 h→승률 선형회귀 / 학습·검증·평가 분리 /
  평가 MSE 최저 층 = 그 조건의 최적 층.
여기에 **중립 프로브 교차적용**을 더해, 표현 자체가 옮겨 갔는지 본다(§advisor flags).

사용:
    python scripts/run_probe.py outputs/collect_20260804_190000
    python scripts/run_probe.py <dir> --position action --target E_R
    python scripts/run_probe.py <dir> --position think_end

읽는 법 (여기가 중요하다):
- **test_r2 가 0 이하면 프로브가 아무것도 못 읽은 것이다.** MSE가 작아도 마찬가지다 —
  타깃이 좁은 범위에 몰려 있으면 평균만 맞혀도 MSE는 작게 나온다.
- `⚠ 타깃 축퇴` 가 뜨면 E_R이 사실상 상수라 회귀 자체가 성립하지 않는다.
  리버 결정 지점에서 이게 뜬다(HANDOFF §5 ③). 그때는 스트리트를 턴으로 바꾼다.
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pokerprobe import activations as A       # noqa: E402
from pokerprobe import probe                  # noqa: E402


def load_rows(run_dir: str, position: str, target: str):
    """index.jsonl + npz를 읽어 조건별로 (H, y, seeds)를 만든다."""
    index = os.path.join(run_dir, "index.jsonl")
    if not os.path.exists(index):
        sys.exit(f"index.jsonl 이 없습니다: {index}")

    by_persona, skipped = {}, {"활성화없음": 0, "위치없음": 0, "정답없음": 0}
    with open(index, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("activations"):
                skipped["활성화없음"] += 1
                continue
            acts = A.load(os.path.join(run_dir, r["activations"]))
            if position not in acts:
                skipped["위치없음"] += 1
                continue
            y = r.get("ground_truth", {}).get(target)
            if y is None:
                skipped["정답없음"] += 1
                continue
            d = by_persona.setdefault(r["persona"], {"H": [], "y": [], "seed": []})
            d["H"].append(acts[position])
            d["y"].append(float(y))
            # 시나리오 구분은 scenario_id로 (seed는 호출 단위라 중복된다)
            d["seed"].append(r.get("scenario_id") or r.get("scenario_seed"))

    for p, d in by_persona.items():
        d["H"] = np.stack(d["H"])            # (n, n_layers+1, hidden)
        d["y"] = np.asarray(d["y"])
        d["seed"] = np.asarray(d["seed"])
    return by_persona, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--position", default="action", choices=list(A.POSITIONS),
                    help="어느 토큰 위치의 잔차를 읽을지 (기본 action = 주 위치)")
    ap.add_argument("--target", default="E_R",
                    help="회귀 타깃. E_R=눈(인식), E_star=앵커")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--baseline", default="neutral", help="교차적용의 출처 조건")
    ap.add_argument("--shuffle-runs", type=int, default=5,
                    help="라벨 섞기 대조 횟수 (0이면 생략). 이게 무너지지 않으면 "
                         "진짜 R²도 신호가 아니라 과적합이다")
    args = ap.parse_args()

    data, skipped = load_rows(args.run_dir, args.position, args.target)
    if not data:
        sys.exit(f"쓸 수 있는 표본이 없습니다. 건너뜀 내역: {skipped}")

    print(f"\n위치 = {args.position}   타깃 = {args.target}")
    if any(skipped.values()):
        print(f"건너뜀: {skipped}")

    # ---- 조건별 층 스윕 --------------------------------------------------
    fitted = {}
    print("\n" + "=" * 78)
    print("조건별 층 스윕 — 평가 MSE 최저 층")
    print("=" * 78)
    print(f"  {'조건':<12} {'n':>4} {'타깃σ':>7} {'최적층':>6} {'α':>8} "
          f"{'평가MSE':>9} {'평가R²':>8}")

    for persona in sorted(data):
        H, y = data[persona]["H"], data[persona]["y"]
        n = len(y)
        if n < 10:
            print(f"  {persona:<12} {n:>4}   — 표본이 너무 적어 건너뜁니다(최소 10)")
            continue
        splits = probe.make_splits(n, seed=args.split_seed)
        res = probe.layer_sweep(H, y, splits)
        res["_splits"] = splits
        fitted[persona] = res
        b = res["best"]
        print(f"  {persona:<12} {n:>4} {res['target_std']:>7.3f} "
              f"{res['best_layer']:>6} {b['alpha']:>8.0e} "
              f"{b['test_mse']:>9.4f} {b['test_r2']:>8.3f}")
        if res["degenerate_target"]:
            print(f"     ⚠ 타깃 축퇴(σ={res['target_std']:.3f}) — "
                  f"회귀가 성립하지 않습니다. 결정 스트리트를 확인하세요")
        w = probe.warn_underpowered(b["n_train"], H.shape[2])
        if w:
            print(f"     {w}")

    # ---- 라벨 섞기 대조 (여기가 결과를 믿을 근거다) ----------------------
    #
    # h와 E_R의 관계를 끊고 같은 절차를 그대로 돌린다. 신호를 읽은 것이라면 R²가
    # 0 근처로 무너져야 한다. 안 무너지면 그건 "차원(2048)이 표본보다 커서 뭐든
    # 맞출 수 있는" 상태이고, 진짜 R²도 신호가 아니다.
    if args.shuffle_runs and fitted:
        print("\n" + "=" * 78)
        print(f"라벨 섞기 대조 ({args.shuffle_runs}회) — 진짜 R²와 비교")
        print("=" * 78)
        print(f"  {'조건':<12} {'진짜 R²':>9} {'섞은 R²(평균)':>14} {'최대':>8}  판정")
        for persona in sorted(fitted):
            H, y = data[persona]["H"], data[persona]["y"]
            splits = fitted[persona]["_splits"]
            L = fitted[persona]["best_layer"]
            real = fitted[persona]["best"]["test_r2"]

            # ⚠ 대조군은 **절차 전체**를 다시 밟아야 한다. 층을 고정해두고 섞으면
            #   진짜 쪽만 '전 층 중 최선 고르기'의 이득을 누려 비교가 불공정해진다.
            #   (층 고정 대조로는 신호 없는 데이터가 "신호"로 판정됐다 — 2026-08-04)
            shuffled = []
            for k in range(args.shuffle_runs):
                rng = np.random.default_rng(1000 + k)
                r = probe.layer_sweep(H, rng.permutation(y), splits)
                shuffled.append(r["best"]["test_r2"])
            mean_s, max_s = float(np.mean(shuffled)), float(np.max(shuffled))

            # 진짜가 섞은 것의 최대치보다 뚜렷하게 높아야 신호라고 부를 수 있다
            verdict = ("신호" if real > max_s + 0.05 else
                       "⚠ 구분 안 됨 — 과적합 의심")
            print(f"  {persona:<12} {real:>9.3f} {mean_s:>14.3f} {max_s:>8.3f}  {verdict}")
        print("\n  섞은 R²가 0 근처가 아니면 표본이 차원에 비해 너무 적다는 뜻입니다.")

    # ---- 중립 프로브 교차적용 -------------------------------------------
    base = args.baseline
    if base in fitted and len(fitted) > 1:
        print("\n" + "=" * 78)
        print(f"교차적용 — '{base}'에서 배운 프로브를 다른 조건에 그대로 적용")
        print("=" * 78)
        print("  자기 조건 프로브보다 크게 나빠지면, 표현 자체가 옮겨 갔다는 신호입니다.")
        bl = fitted[base]["best"]
        L = fitted[base]["best_layer"]
        print(f"\n  {'조건':<12} {'자기 R²':>9} {'중립 R²':>9} {'차이':>8}")
        for persona in sorted(fitted):
            H, y = data[persona]["H"], data[persona]["y"]
            # ⚠ 반드시 **평가 분할에서만** 잰다. 전체 표본에 적용하면 학습에 쓴 행이
            #   섞여 들어가 교차적용 성능이 부풀려지고, 자기 조건 프로브(평가 분할)와의
            #   비교가 성립하지 않는다. 기준 조건 자신은 두 값이 같아야 정상이다.
            te = fitted[persona]["_splits"][2]
            cross = probe.cross_apply(bl, H[te, L, :], y[te])
            own = fitted[persona]["best"]["test_r2"]
            print(f"  {persona:<12} {own:>9.3f} {cross['r2']:>9.3f} "
                  f"{own - cross['r2']:>8.3f}")
        print(f"\n  ('{base}' 최적층 {L}번 프로브를 각 조건의 평가 분할에 적용)")
        print(f"  '{base}' 행은 두 값이 같아야 합니다 — 다르면 코드 문제입니다.")

    print("\n※ R² ≤ 0 이면 프로브가 아무것도 못 읽은 것입니다. MSE만 보고 판단하지 마세요.\n")


if __name__ == "__main__":
    main()
