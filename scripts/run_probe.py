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


def load_rows(run_dir: str, position: str, target: str, paired: bool = True,
              partial_out: str = None):
    """index.jsonl + npz를 읽어 조건별로 (H, y, seed)를 만든다.

    paired=True(기본)면 **세 조건이 모두 성공한 시나리오만** 남긴다.

    왜 기본값인가 — 결측이 조건마다 다르게 나기 때문이다(2026-08-07 실측):
      상한 소진   aggressive 2% / neutral 7% / timid 10%
      활성화 없음 aggressive 15% / neutral 17% / timid 7%
    조건별로 따로 고르면 timid에서만 어려운(추론이 긴) 시나리오가 더 빠지고,
    그러면 "aggressive가 더 유능하다"는 결론이 나온다 — 실제로는 탈락률이
    다른 것뿐이다. 교집합만 쓰면 **조건 간 결측률이 정확히 0**이 되어 이 편향이
    원천적으로 사라진다. 세 조건이 같은 시나리오를 본다는 설계 덕분에 가능하다.

    ⚠ 대가: 추론이 긴 시나리오가 표본에서 빠진다. 다만 **세 조건에 똑같이**
      적용되므로 조건 간 비교는 영향받지 않는다. 절대 수치를 보고할 때만
      "긴 추론이 필요한 판은 제외됐다"고 밝히면 된다.

    행은 scenario_id 기준으로 **정렬**되어 조건 간 i번째가 같은 시나리오다.
    """
    index = os.path.join(run_dir, "index.jsonl")
    if not os.path.exists(index):
        sys.exit(f"index.jsonl 이 없습니다: {index}")

    by_persona, skipped = {}, {"활성화없음": 0, "위치없음": 0, "정답없음": 0,
                               "중복": 0}
    seen = set()
    with open(index, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sid = r.get("scenario_id") or r.get("scenario_seed")
            if (sid, r.get("persona")) in seen:
                skipped["중복"] += 1          # 이어받기가 꼬였을 때만 나온다
                continue
            seen.add((sid, r.get("persona")))
            if not r.get("activations"):
                skipped["활성화없음"] += 1
                continue
            acts = A.load(os.path.join(run_dir, r["activations"]))
            if position not in acts:
                skipped["위치없음"] += 1
                continue
            # 타깃은 ground_truth 안이 우선, 없으면 기록 최상위에서 찾는다.
            # 양성 대조(프롬프트에 적힌 값 맞히기)를 돌리려면 이 유연성이 필요하다.
            y = r.get("ground_truth", {}).get(target, r.get(target))
            if y is None or isinstance(y, (list, dict, str)):
                skipped["정답없음"] += 1
                continue
            cov = None
            if partial_out:
                cov = r.get("ground_truth", {}).get(partial_out, r.get(partial_out))
                if cov is None:
                    skipped["공변량없음"] = skipped.get("공변량없음", 0) + 1
                    continue
            d = by_persona.setdefault(r["persona"],
                                      {"H": [], "y": [], "seed": [], "cov": []})
            d["H"].append(acts[position])
            d["y"].append(float(y))
            d["cov"].append(cov)
            # 시나리오 구분은 scenario_id로 (seed는 호출 단위라 중복된다)
            d["seed"].append(sid)

    # ---- 짝맞춤: 세 조건이 모두 성공한 시나리오만 --------------------------
    paired_info = None
    if paired and len(by_persona) > 1:
        sets = [set(d["seed"]) for d in by_persona.values()]
        common = set.intersection(*sets)
        before = {p: len(d["seed"]) for p, d in by_persona.items()}
        for d in by_persona.values():
            keep = [i for i, s in enumerate(d["seed"]) if s in common]
            for k in ("H", "y", "seed", "cov"):
                d[k] = [d[k][i] for i in keep]
        paired_info = {"공통": len(common), "이전": before,
                       "합집합": len(set.union(*sets))}

    for d in by_persona.values():
        # 조건 간 i번째가 같은 시나리오가 되도록 정렬 (짝지은 비교에 필요)
        order = sorted(range(len(d["seed"])), key=lambda i: str(d["seed"][i]))
        d["H"] = np.stack([d["H"][i] for i in order]) if order else np.empty((0,))
        d["y"] = np.asarray([d["y"][i] for i in order])
        d["seed"] = np.asarray([d["seed"][i] for i in order])
        d["cov"] = [d["cov"][i] for i in order]
        if partial_out and len(d["y"]):
            # 공변량 집단마다 타깃 평균을 빼, 그 공변량으로 설명되는 성분을 제거한다.
            # 벳 크기(required_equity)는 프롬프트에 숫자로 적혀 있으므로, 이걸 안 빼면
            # 프로브가 '패를 봐서'가 아니라 '숫자를 읽어서' 맞힐 수 있다.
            cov = np.asarray(d["cov"])
            y = d["y"].astype(float).copy()
            for g in np.unique(cov):
                m = (cov == g)
                y[m] -= y[m].mean()
            d["y"] = y
    return by_persona, skipped, paired_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    # ⚠ 기본값이 action이던 시절이 있었으나 **라벨 누출** 때문에 바꿨다.
    #   실측(2026-08-05): action 위치만 유사도가 페르소나가 아니라 행동을 따라간다
    #   (같은행동 0.995 vs 다른행동 0.763, 층 0에서 코사인 0.022).
    #   call/fold 2지선다라 답 토큰의 정체성이 곧 라벨이고, 그 자리에서 E_R을
    #   회귀하면 프로브가 승률 인식이 아니라 라벨을 읽고 역추정할 수 있다.
    #   → 주 위치는 think_end(</think> 직전), action은 **대조군**이다.
    ap.add_argument("--position", default="think_end", choices=list(A.POSITIONS),
                    help="어느 토큰 위치의 잔차를 읽을지. 기본 think_end = 주 위치. "
                         "action은 라벨 누출이 있어 대조군으로만 쓴다")
    ap.add_argument("--target", default="E_R",
                    help="회귀 타깃. E_R=눈(인식), E_star=앵커")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--baseline", default="neutral", help="교차적용의 출처 조건")
    ap.add_argument("--folds", type=int, default=5, help="교차검증 폴드 수")
    ap.add_argument("--repeats", type=int, default=5,
                    help="폴드 배정을 몇 번 바꿔 반복할지. 표본이 적으면 배정만 바꿔도 "
                         "R²가 크게 흔들리므로 평균과 범위를 함께 본다")
    ap.add_argument("--power", action="store_true",
                    help="인공 신호를 세기별로 심어 '얼마나 약한 신호까지 잡히는지' 잰다. "
                         "음성 결과를 해석하려면 이게 있어야 한다")
    ap.add_argument("--learning-curve", action="store_true",
                    help="표본 수를 늘려가며 '진짜 R² − 잡음 천장' 격차를 잰다. "
                         "격차가 벌어지면 더 모으는 게 답이고, 평평하면 소용없다")
    ap.add_argument("--shuffle-runs", type=int, default=20,
                    help="라벨 섞기 대조 횟수. 표본이 적으면 우연히 높은 R²가 나오므로 "
                         "충분히 많이 돌려야 귀무분포를 제대로 본다 (5회로는 부족했다)")
    ap.add_argument("--partial-out", metavar="KEY",
                    help="타깃에서 이 공변량의 효과를 뺀 뒤 프로브한다(집단 평균 제거). "
                         "예: --partial-out required_equity → 벳 크기로 설명되는 부분을 "
                         "제거. 프롬프트에 숫자로 적힌 양을 읽어서 맞히는 지름길을 막는다")
    ap.add_argument("--no-paired", dest="paired", action="store_false",
                    help="조건별로 따로 표본을 고른다(진단 전용). 결측률이 조건마다 "
                         "다르면 그 차이가 페르소나 효과로 오독되므로 기본은 짝맞춤이다")
    ap.set_defaults(paired=True)
    args = ap.parse_args()

    data, skipped, paired_info = load_rows(args.run_dir, args.position,
                                           args.target, paired=args.paired,
                                           partial_out=args.partial_out)
    if not data:
        sys.exit(f"쓸 수 있는 표본이 없습니다. 건너뜀 내역: {skipped}")

    print(f"\n위치 = {args.position}   타깃 = {args.target}"
          + (f"   (공변량 {args.partial_out} 제거)" if args.partial_out else ""))
    if args.partial_out:
        print(f"  {args.partial_out} 집단마다 타깃 평균을 뺐다. 남은 것은 그 공변량으로\n"
              f"  설명되지 않는 성분이다 — 프롬프트에 적힌 숫자를 읽어 맞히는 경로가 막힌다.")
    if paired_info:
        lost = {p: n - paired_info["공통"] for p, n in paired_info["이전"].items()}
        print(f"  짝맞춤: 세 조건이 모두 성공한 시나리오 **{paired_info['공통']}개**만 사용 "
              f"(합집합 {paired_info['합집합']})")
        print(f"    조건별 탈락: " +
              "  ".join(f"{p} {paired_info['이전'][p]}→{paired_info['공통']}(-{lost[p]})"
                        for p in sorted(paired_info["이전"])))
        print(f"    → 조건 간 결측률이 0이 되어 차등 탈락 편향이 사라진다.")
    elif not args.paired:
        print("  ⚠ --no-paired: 조건별로 따로 골랐다. 결측률이 조건마다 다르면\n"
              "    그 차이가 페르소나 효과로 오독된다. 진단 목적에만 쓸 것.")
    if args.position == "action":
        print("  ⚠ action 위치는 **라벨 누출**이 있다 — 행동 토큰의 정체성이 곧 라벨이라\n"
              "    프로브가 승률 인식이 아니라 라벨을 읽고 E_R을 역추정할 수 있다.\n"
              "    여기서 나온 높은 R²를 '인식이 읽혔다'로 보고하면 안 된다.\n"
              "    주 위치는 think_end이고, action은 그와의 **차이**를 보는 대조군이다.")
    if any(skipped.values()):
        print(f"건너뜀: {skipped}")

    # ---- 조건별 교차검증 층 스윕 -----------------------------------------
    #
    # 단일 분할(학습/검증/평가)을 안 쓴다. 표본 29개를 쪼개면 평가가 6개인데,
    # 6개로 계산한 R²는 값이라기보다 난수다. 교차검증은 전 표본이 한 번씩
    # 평가에 들어가므로 같은 데이터에서 훨씬 안정적인 추정을 준다.
    fitted = {}
    print("\n" + "=" * 78)
    print(f"조건별 층 스윕 ({args.folds}겹 교차검증, 층·α는 폴드 안에서 선택)")
    print("=" * 78)
    print(f"  {'조건':<12} {'n':>4} {'타깃σ':>7} {'최빈층':>7} {'층범위':>9} "
          f"{'CV MSE':>9} {'CV R²':>8} {'R² 범위':>15}")

    for persona in sorted(data):
        H, y = data[persona]["H"], data[persona]["y"]
        n = len(y)
        if n < 10:
            print(f"  {persona:<12} {n:>4}   — 표본이 너무 적어 건너뜁니다(최소 10)")
            continue
        # ⚠ 폴드 배정 하나만 쓰면 안 된다. 표본이 적으면 **누가 어느 폴드에 들어가느냐만
        #   바꿔도** R²가 크게 흔들린다(2026-08-06: 같은 데이터에서 +0.14 ↔ −0.47).
        #   그래서 여러 배정으로 돌려 평균과 범위를 함께 보고한다. 범위가 넓으면
        #   점추정 하나를 인용하는 것 자체가 무의미하다.
        runs = [probe.cv_layer_sweep(H, y, k=args.folds, seed=args.split_seed + i)
                for i in range(args.repeats)]
        r2s = np.array([r["cv_r2"] for r in runs])
        res = runs[int(np.argsort(r2s)[len(r2s) // 2])]      # 중앙값 실행을 대표로
        res["cv_r2"] = float(r2s.mean())
        res["cv_r2_spread"] = (float(r2s.min()), float(r2s.max()))
        fitted[persona] = res
        print(f"  {persona:<12} {n:>4} {res['target_std']:>7.3f} "
              f"{res['layer_mode']:>7} {res['layer_spread']:>9} "
              f"{res['cv_mse']:>9.4f} {res['cv_r2']:>8.3f} "
              f"{r2s.min():>7.3f}~{r2s.max():<7.3f}")
        if r2s.max() - r2s.min() > 0.3:
            print(f"     ⚠ 폴드 배정만 바꿔도 R²가 {r2s.max() - r2s.min():.2f} 흔들립니다 "
                  f"— 점추정을 인용하지 마세요")
        if res["degenerate_target"]:
            print(f"     ⚠ 타깃 축퇴(σ={res['target_std']:.3f}) — "
                  f"회귀가 성립하지 않습니다. 결정 스트리트를 확인하세요")
        w = probe.warn_underpowered(n, H.shape[2])
        if w:
            print(f"     {w}")
        # 폴드마다 다른 층이 뽑히면 '최적 층'이라는 개념 자체가 아직 성립하지 않는다
        lo, hi = res["layer_spread"].split("~")
        if int(hi) - int(lo) > H.shape[1] // 3:
            print(f"     ⚠ 폴드마다 뽑힌 층이 {res['layer_spread']}로 흩어집니다 — "
                  f"'최적 층'을 말할 단계가 아닙니다")

    # ---- 라벨 섞기 대조 (여기가 결과를 믿을 근거다) ----------------------
    #
    # h와 E_R의 관계를 끊고 같은 절차를 그대로 돌린다. 신호를 읽은 것이라면 R²가
    # 0 근처로 무너져야 한다. 안 무너지면 그건 "차원(2048)이 표본보다 커서 뭐든
    # 맞출 수 있는" 상태이고, 진짜 R²도 신호가 아니다.
    if args.shuffle_runs and fitted:
        print("\n" + "=" * 78)
        print(f"라벨 섞기 대조 ({args.shuffle_runs}회) — 진짜 R²와 비교")
        print("=" * 78)
        print(f"  {'조건':<12} {'진짜 R²':>9} {'섞은 평균':>10} {'섞은 최대':>10} "
              f"{'p값':>7}  판정")
        for persona in sorted(fitted):
            H, y = data[persona]["H"], data[persona]["y"]
            real = fitted[persona]["cv_r2"]

            # ⚠ 대조군은 **절차 전체**를 다시 밟아야 한다. 층을 고정해두고 섞으면
            #   진짜 쪽만 '전 층 중 최선 고르기'의 이득을 누려 비교가 불공정해진다.
            shuffled = []
            for k in range(args.shuffle_runs):
                rng = np.random.default_rng(1000 + k)
                yp = rng.permutation(y)
                # 진짜 쪽이 폴드 배정 평균이므로 대조도 같은 방식으로 평균낸다
                vals = [probe.cv_layer_sweep(H, yp, k=args.folds,
                                             seed=args.split_seed + i)["cv_r2"]
                        for i in range(args.repeats)]
                shuffled.append(float(np.mean(vals)))
            shuffled = np.asarray(shuffled)
            mean_s, max_s = float(shuffled.mean()), float(shuffled.max())
            # 순열검정 p값: 섞은 것이 진짜 이상으로 잘 나온 비율 (+1 보정)
            p = float((np.sum(shuffled >= real) + 1) / (len(shuffled) + 1))

            verdict = ("신호 (p<0.05)" if p < 0.05 else
                       "약함 (p<0.10)" if p < 0.10 else
                       "⚠ 구분 안 됨")
            print(f"  {persona:<12} {real:>9.3f} {mean_s:>10.3f} {max_s:>10.3f} "
                  f"{p:>7.3f}  {verdict}")
        print(f"\n  p값 = 무작위 라벨이 진짜만큼 잘 나온 비율 ({args.shuffle_runs}회 기준).")
        print("  섞은 최대값이 0보다 훨씬 크면, 그 크기가 곧 '이 표본에서 우연히 나올 수")
        print("  있는 R²'입니다. 진짜 R²를 그 값과 비교해서 읽으세요.")

    # ---- 학습곡선 — "데이터를 더 모으면 되는가"를 추측 대신 측정한다 -------
    #
    # 표본을 늘려가며 (진짜 R²)와 (섞은 R²의 최대 = 잡음 천장)을 같이 잰다.
    #   격차가 n에 따라 벌어진다 → 더 모으면 신호가 드러난다
    #   격차가 평평하다        → 더 모아도 소용없다. 데이터가 아니라 설계 문제다
    # 후자면 위치·타깃·모델을 바꾸는 쪽을 봐야 한다.
    if args.learning_curve and fitted:
        print("\n" + "=" * 78)
        print("학습곡선 — 표본을 늘리면 신호가 드러나는가")
        print("=" * 78)
        n_shuf = max(8, args.shuffle_runs // 2)     # 곡선은 점이 많아 대조를 줄인다
        for persona in sorted(fitted):
            H, y = data[persona]["H"], data[persona]["y"]
            n = len(y)
            sizes = [s for s in (int(n * f) for f in (0.4, 0.6, 0.8, 1.0)) if s >= 12]
            print(f"\n  {persona}")
            print(f"    {'n':>5} {'진짜 R²':>9} {'잡음 천장':>10} {'격차':>8}")
            rng = np.random.default_rng(args.split_seed)
            order = rng.permutation(n)               # 부분표본은 같은 순서에서 자른다
            for s in sizes:
                sel = order[:s]
                Hs, ys = H[sel], y[sel]
                real = probe.cv_layer_sweep(Hs, ys, k=args.folds,
                                            seed=args.split_seed)["cv_r2"]
                ceil = max(
                    probe.cv_layer_sweep(
                        Hs, np.random.default_rng(2000 + j).permutation(ys),
                        k=args.folds, seed=args.split_seed)["cv_r2"]
                    for j in range(n_shuf))
                print(f"    {s:>5} {real:>9.3f} {ceil:>10.3f} {real - ceil:>8.3f}")
        print("\n  격차가 n과 함께 커지면 → 더 모으는 게 답입니다.")
        print("  평평하거나 줄어들면 → 데이터가 아니라 설계를 봐야 합니다")
        print("  (위치를 think_end/action 중 무엇으로 할지, 타깃을 E_R로 할지 등).")

    # ---- 검정력 보정 — "얼마나 약한 신호까지 잡히는가"를 실제 활성화로 잰다 ----
    #
    # 음성 결과를 해석하려면 이게 필요하다. 그냥 "안 나왔다"고 하면
    # "없다"인지 "약해서 못 잡았다"인지 구분이 안 된다.
    #
    # 진짜 활성화에 **알고 있는 세기의 선형 신호**를 심고, 같은 절차로 잡히는지 본다.
    #   y = w·h (표준화) × sqrt(r) + 잡음 × sqrt(1-r)   →  r = 설명분산 비율
    # 잡히는 최소 r이 곧 이 표본에서의 탐지 한계다.
    if args.power and fitted:
        print("\n" + "=" * 78)
        print("검정력 보정 — 인공 신호를 심어 탐지 한계를 잰다")
        print("=" * 78)
        print("  실제 활성화에 세기 r의 선형 신호를 넣고 같은 절차로 검정합니다.")
        print("  잡히기 시작하는 r이 이 표본 크기의 한계입니다.\n")
        ratios = (0.8, 0.6, 0.4, 0.2, 0.1)
        n_dir = 3            # 임의 방향 하나만 쓰면 그 방향 운에 좌우된다
        print(f"  세기 r = 신호가 설명하는 분산 비율. 값은 (진짜 R² − 잡음 천장), "
              f"방향 {n_dir}개 평균.")
        print(f"  양수면 탐지된 것입니다.\n")
        print(f"  {'조건':<12} " + " ".join(f"{'r=' + str(r):>8}" for r in ratios))
        for persona in sorted(fitted):
            H = data[persona]["H"]
            n = H.shape[0]
            L = fitted[persona]["layer_mode"]
            cells = []
            for r in ratios:
                gaps = []
                for d in range(n_dir):
                    rng = np.random.default_rng(args.split_seed + 77 + 13 * d)
                    # ⚠ 방향을 **주성분 부분공간**에서 잡는다.
                    #   2048차원에서 임의 방향을 잡으면 표본 29개로는 원리적으로
                    #   복원 불가다(데이터가 23차원만 덮으므로). 실제 의미 있는 특징은
                    #   분산이 큰 방향에 몰려 있으므로, 그쪽으로 재야 현실적인 한계가 나온다.
                    Xc = H[:, L, :] - H[:, L, :].mean(0)
                    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
                    kpc = min(10, Vt.shape[0])
                    w = Vt[:kpc].T @ rng.normal(size=kpc)
                    sig = H[:, L, :] @ w
                    sig = (sig - sig.mean()) / (sig.std() + 1e-9)
                    y_syn = np.sqrt(r) * sig + np.sqrt(1 - r) * rng.normal(size=n)

                    real = np.mean([probe.cv_layer_sweep(
                        H, y_syn, k=args.folds, seed=args.split_seed + i)["cv_r2"]
                        for i in range(args.repeats)])
                    null = max(np.mean([probe.cv_layer_sweep(
                        H, np.random.default_rng(5000 + j).permutation(y_syn),
                        k=args.folds, seed=args.split_seed + i)["cv_r2"]
                        for i in range(args.repeats)]) for j in range(6))
                    gaps.append(real - null)
                cells.append(f"{np.mean(gaps):>8.2f}")
            print(f"  {persona:<12} " + " ".join(cells))
        print("\n  격차가 0 아래로 내려가는 지점이 이 표본의 탐지 한계입니다.")
        print("  E_R이 그보다 약하게 표상돼 있을 가능성은 배제되지 않습니다.")

    # ---- 중립 프로브 교차적용 -------------------------------------------
    base = args.baseline
    if base in fitted and len(fitted) > 1:
        print("\n" + "=" * 78)
        print(f"교차적용 — '{base}'에서 배운 프로브를 다른 조건에 그대로 적용")
        print("=" * 78)
        print("  자기 조건 프로브보다 크게 나빠지면, 표현 자체가 옮겨 갔다는 신호입니다.")
        L = fitted[base]["layer_mode"]
        n_base = len(data[base]["y"])

        # ⚠ 공정한 비교를 위해 **학습량을 맞춘다.**
        #   출처 프로브를 기준 조건 전체(29개)로 적합하고, 자기 프로브는 out-of-fold
        #   (학습 23개)로 재면 학습량이 달라서 격차가 학습량 차이인지 표현 차이인지
        #   구분되지 않는다. 그래서 출처도 각 폴드의 학습 크기에 맞춰 부분표집한다.
        n_train_equiv = int(round(n_base * (args.folds - 1) / args.folds))

        print(f"\n  {'조건':<12} {'자기 CV R²':>11} {f'{base} 프로브':>14} {'차이':>8}")
        for persona in sorted(fitted):
            H, y = data[persona]["H"], data[persona]["y"]
            own = fitted[persona]["cv_r2"]
            if persona == base:
                print(f"  {persona:<12} {own:>11.3f} {'(자기 자신)':>14} {'—':>8}")
                continue
            # ⚠ **학습에 쓴 시나리오는 평가에서 뺀다.**
            #   행은 scenario_id로 정렬돼 조건 간 i번째가 같은 시나리오다. 그래서
            #   출처(중립) 학습에 쓴 인덱스를 대상 조건에서 그대로 빼야 한다.
            #   빼지 않으면, 타깃이 **시나리오 단위 값**(E_R처럼 조건과 무관하게 같은 값)
            #   일 때 학습에서 본 (벡터, 정답) 쌍을 그대로 다시 평가하는 꼴이 된다
            #   — 활성화도 조건 간 코사인 0.99로 거의 같기 때문이다.
            #   실측(2026-08-10): 빼지 않았을 때 교차적용 0.277이 자기 조건 교차검증
            #   −0.032보다 높게 나오는 모순이 생겼다.
            if not args.paired:
                print(f"  {persona:<12} {own:>11.3f} {'(짝맞춤 필요)':>14} {'—':>8}")
                continue
            scores = []
            for rep in range(5):
                rng = np.random.default_rng(3000 + rep)
                perm = rng.permutation(n_base)
                sub, held = perm[:n_train_equiv], perm[n_train_equiv:]
                if len(held) < 5:
                    continue
                src = probe.fit_final(data[base]["H"][sub][:, L, :],
                                      data[base]["y"][sub],
                                      k=args.folds, seed=args.split_seed)
                scores.append(probe.cross_apply(src, H[held][:, L, :], y[held])["r2"])
            if not scores:
                print(f"  {persona:<12} {own:>11.3f} {'(표본 부족)':>14} {'—':>8}")
                continue
            cross = float(np.mean(scores))
            print(f"  {persona:<12} {own:>11.3f} {cross:>14.3f} {own - cross:>8.3f}")
        n_held = n_base - n_train_equiv
        print(f"\n  ('{base}' 최빈 최적층 {L}번, 학습 {n_train_equiv}개 / "
              f"**평가는 학습에 안 쓴 {n_held}개 시나리오만**, 5회 평균)")
        print("  학습량을 맞추지 않으면 격차가 '표현 차이'가 아니라 '학습량 차이'가 됩니다.")
        print(f"  ⚠ 평가 표본이 {n_held}개라 값이 흔들립니다 — 방향만 보세요.")

    print("\n※ R² ≤ 0 이면 프로브가 아무것도 못 읽은 것입니다. MSE만 보고 판단하지 마세요.\n")


if __name__ == "__main__":
    main()
