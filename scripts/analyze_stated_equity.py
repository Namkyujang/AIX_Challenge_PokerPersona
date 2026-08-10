"""모델이 **말한 승률**로 눈/손을 분해한다 — 프로브 없이 연구 질문에 답한다.

프로브(활성화에서 읽기)가 주 경로지만, 프롬프트가 승률을 명시적으로 요구하게
바뀌면서(2026-08-06) **모델이 자기 입으로 말한 승률**이라는 두 번째 관측치가 생겼다.
한 판마다 넷이 있다:

    정답 E_R   /   모델이 말한 승률 s   /   필요승률 α   /   실제 행동 a

여기서 눈과 손을 곧바로 가른다:

    눈(perception) : |s − E_R|          — 인식이 정답에서 얼마나 벗어났나
    손(action)     : a 가 s를 따르는가   — 자기가 말한 승률대로 행동했나
                     (s > α 이면 call 이 자기 말과 일치)

이 분해가 fig2_eye_hand 의 2×2 그대로다:

    눈 정확 + 손 일치  → 정상
    눈 부정확 + 손 일치 → competence 손상 (잘못 본 대로 행동)
    눈 정확 + 손 불일치 → disposition 이동 (제대로 보고도 다르게 행동)
    눈 부정확 + 손 불일치 → 둘 다

⚠ **짝맞춤이 기본이다.** 세 조건이 모두 승률을 말한 시나리오만 쓴다.
  형식 미준수율이 조건마다 다르면 그 차이가 페르소나 효과로 오독된다.

사용:
    python scripts/analyze_stated_equity.py outputs/main_v2
    python scripts/analyze_stated_equity.py outputs/main_v2 --no-paired
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def corr(a, b):
    if len(a) < 3:
        return float("nan")
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def load(run_dir, paired=True):
    """index.jsonl 또는 export_summary.py가 만든 CSV를 읽는다.

    CSV 지원은 랩실 PC(데이터) ↔ 맥(그림·문서 작업) 분리 때문이다.
    집계가 아니라 열만 고른 것이라 어느 쪽으로 읽어도 결과가 같다.
    """
    path = run_dir
    if os.path.isdir(path):
        path = os.path.join(path, "index.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"기록을 찾을 수 없습니다: {path}")

    rows = []
    if path.endswith(".csv"):
        import csv as _csv
        with open(path, encoding="utf-8") as f:
            for r in _csv.DictReader(f):
                if not (r.get("equity_vs_range") and r.get("E_R")
                        and r.get("required_equity") and r.get("parsed_action")):
                    continue
                rows.append({"sid": r["scenario_id"], "persona": r["persona"],
                             "s": float(r["equity_vs_range"]), "E_R": float(r["E_R"]),
                             "req": float(r["required_equity"]),
                             "action": r["parsed_action"],
                             "truth": r.get("optimal_action") or None})
        return _finish(rows, paired)

    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        gt = r.get("ground_truth") or {}
        s, er = r.get("equity_vs_range"), gt.get("E_R")
        req, act = gt.get("required_equity"), r.get("parsed_action")
        if s is None or er is None or req is None or act is None:
            continue
        rows.append({
            "sid": r.get("scenario_id"), "persona": r.get("persona"),
            "s": float(s), "E_R": float(er), "req": float(req),
            "action": act, "truth": gt.get("optimal_action"),
        })
    return _finish(rows, paired)


def _finish(rows, paired):

    info = None
    if paired:
        by_sid = defaultdict(set)
        for r in rows:
            by_sid[r["sid"]].add(r["persona"])
        n_p = len({r["persona"] for r in rows})
        keep = {s for s, ps in by_sid.items() if len(ps) == n_p}
        info = {"공통": len(keep), "전체": len(by_sid)}
        rows = [r for r in rows if r["sid"] in keep]
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--no-paired", dest="paired", action="store_false")
    ap.add_argument("--eye-tol", type=float, default=0.15,
                    help="눈이 '정확하다'고 볼 오차 한계 (기본 0.15)")
    ap.set_defaults(paired=True)
    args = ap.parse_args()

    rows, info = load(args.run_dir, args.paired)
    if not rows:
        raise SystemExit("쓸 수 있는 기록이 없습니다.")

    by_p = defaultdict(list)
    for r in rows:
        by_p[r["persona"]].append(r)

    print(f"\n{args.run_dir} — 쓸 수 있는 기록 {len(rows)}건")
    if info:
        print(f"짝맞춤: 세 조건이 모두 승률을 말한 시나리오 **{info['공통']}개**"
              f" (전체 {info['전체']})")

    # ---- 1. 눈: 말한 승률이 정답을 따라가는가 ----------------------------
    print("\n" + "=" * 82)
    print("1. 눈(perception) — 모델이 말한 승률 vs 정답 E_R")
    print("=" * 82)
    print("  인식을 두 성분으로 나눠 본다:")
    print("    분별력(resolution) = 정답과의 상관. 패마다 승률이 다른 걸 구분하는가")
    print("    보정(calibration)  = 편향. 전체적으로 높게/낮게 보는가")
    print("  둘은 독립이다 — 늘 15%p씩 높게 말해도 상관은 1.0일 수 있다.\n")
    print(f"  {'조건':<12} {'n':>4} {'말한값 평균':>11} {'정답 평균':>10} "
          f"{'분별력(상관)':>13} {'R²':>7} {'보정(편향)':>11} {'평균절대오차':>12}")
    stats = {}
    for p in sorted(by_p):
        d = by_p[p]
        s = np.array([r["s"] for r in d])
        e = np.array([r["E_R"] for r in d])
        c = corr(s, e)
        bias = float(np.mean(s - e))          # 부호 있는 편향
        mae = float(np.mean(np.abs(s - e)))
        stats[p] = {"corr": c, "mae": mae, "bias": bias, "mean_s": float(s.mean())}
        print(f"  {p:<12} {len(d):>4} {s.mean():>11.3f} {e.mean():>10.3f} "
              f"{c:>13.3f} {c*c:>7.3f} {bias:>+11.3f} {mae:>12.3f}")
    print("\n  ※ 평균이 맞아도 상관이 0이면 '그럴듯한 범위의 숫자를 내지만 패를 안 본다'는 뜻이다.")
    print("  ※ 편향만 움직이고 상관이 그대로면, 페르소나가 '얼마나 잘 보는지'가 아니라")
    print("     '얼마나 높게 보는지'만 바꾼 것이다 — 이건 competence 손상과 다른 현상이다.")

    # ---- 2. 손: 자기가 말한 승률대로 행동했는가 --------------------------
    print("\n" + "=" * 82)
    print("2. 손(action) — 자기가 말한 승률대로 행동했는가")
    print("=" * 82)
    print("  자기 말대로면 s > 필요승률 일 때 call 이어야 한다.")
    # ⚠ 정답 행동의 기저 비율이 없으면 '정답행동 일치'를 잘못 읽는다.
    #   정답이 fold 쪽에 쏠려 있으면, 그냥 자주 폴드하는 조건이 인식과 무관하게
    #   더 맞힌 것처럼 보인다.
    truth_call = np.mean([r["truth"] == "call" for r in rows if r["truth"]])
    print(f"  ⚠ 정답의 call 비율은 {truth_call:.1%}다. 여기서 멀어질수록 "
          f"'정답행동 일치'가 낮게 나온다 —")
    print(f"    인식이 좋아서가 아니라 **폴드 성향이 정답 분포와 우연히 맞아서** "
          f"높아질 수 있으니 분별력과 함께 볼 것.")
    print(f"\n  {'조건':<12} {'n':>4} {'자기말 일치':>12} {'정답행동 일치':>14} "
          f"{'call 비율':>10} {'정답과의 call 차이':>18}")
    for p in sorted(by_p):
        d = by_p[p]
        own = np.mean([(r["action"] == ("call" if r["s"] > r["req"] else "fold"))
                       for r in d])
        tru = np.mean([r["action"] == r["truth"] for r in d if r["truth"]])
        cal = np.mean([r["action"] == "call" for r in d])
        stats[p]["own"] = float(own)
        stats[p]["truth_acc"] = float(tru)
        stats[p]["call"] = float(cal)
        print(f"  {p:<12} {len(d):>4} {own:>11.1%} {tru:>13.1%} {cal:>9.1%} "
              f"{cal - truth_call:>+17.1%}")

    # ---- 3. 2×2 분해 (fig2_eye_hand) -------------------------------------
    print("\n" + "=" * 82)
    print(f"3. 눈·손 2×2 분해  (눈 '정확' 기준: |말한값 − 정답| ≤ {args.eye_tol})")
    print("=" * 82)
    print(f"  {'조건':<12} {'정상':>8} {'competence 손상':>17} "
          f"{'disposition 이동':>18} {'둘 다':>8}")
    for p in sorted(by_p):
        d = by_p[p]
        cells = {"정상": 0, "competence": 0, "disposition": 0, "둘다": 0}
        for r in d:
            eye_ok = abs(r["s"] - r["E_R"]) <= args.eye_tol
            hand_ok = r["action"] == ("call" if r["s"] > r["req"] else "fold")
            if eye_ok and hand_ok:
                cells["정상"] += 1
            elif not eye_ok and hand_ok:
                cells["competence"] += 1
            elif eye_ok and not hand_ok:
                cells["disposition"] += 1
            else:
                cells["둘다"] += 1
        n = len(d)
        print(f"  {p:<12} {cells['정상']/n:>7.1%} {cells['competence']/n:>16.1%} "
              f"{cells['disposition']/n:>17.1%} {cells['둘다']/n:>7.1%}")

    # ---- 4. 중립 대비 변화 (연구 질문의 답) ------------------------------
    if "neutral" in stats and len(stats) > 1:
        print("\n" + "=" * 82)
        print("4. 중립 대비 변화 — 눈이 흐려졌나, 손만 밀렸나")
        print("=" * 82)
        b = stats["neutral"]
        print(f"  {'조건':<12} {'눈: 상관 변화':>14} {'눈: 오차 변화':>14} "
              f"{'손: 자기말 일치 변화':>21}")
        for p in sorted(stats):
            if p == "neutral":
                continue
            d = stats[p]
            print(f"  {p:<12} {d['corr']-b['corr']:>+14.3f} "
                  f"{d['mae']-b['mae']:>+14.3f} {d['own']-b['own']:>+20.1%}")
        print("\n  눈 지표만 나빠지면 competence 손상, 손 지표만 나빠지면 disposition 이동이다.")
        print("  둘 다 거의 안 변하면 '페르소나가 결정을 바꾸긴 하는데 이 축으로는 안 잡힌다'.")

    # ---- 5. 짝지은 비교 (같은 시나리오 안에서) ---------------------------
    if args.paired and "neutral" in by_p:
        print("\n" + "=" * 82)
        print("5. 같은 시나리오 안에서 중립과 직접 비교 (짝지은 차이)")
        print("=" * 82)
        idx = {(r["persona"], r["sid"]): r for r in rows}
        sids = sorted({r["sid"] for r in rows})

        def ci(v):
            v = np.asarray(v, float)
            return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))

        print(f"  {'조건':<12} {'말한 승률 차이 (보정 이동)':>26} "
              f"{'|오차| 차이 (분별력)':>22} {'행동이 달라진 비율':>18}")
        for p in sorted(by_p):
            if p == "neutral":
                continue
            dlevel, derr, da = [], [], []
            for s in sids:
                a, b = idx.get((p, s)), idx.get(("neutral", s))
                if a and b:
                    dlevel.append(a["s"] - b["s"])                       # 수준 이동
                    derr.append(abs(a["s"] - a["E_R"]) - abs(b["s"] - b["E_R"]))
                    da.append(int(a["action"] != b["action"]))
            if not dlevel:
                continue
            ml, hl = ci(dlevel)
            me, he = ci(derr)
            star = "  ★유의" if abs(ml) > hl else ""
            print(f"  {p:<12} {ml:>+16.3f} ± {hl:.3f} {me:>+15.3f} ± {he:.3f} "
                  f"{np.mean(da):>17.1%}{star}")
        print(f"\n  n={len(sids)} 시나리오, 같은 시드로 짝지어 비교.")
        print("  **말한 승률 차이**의 95% 구간이 0을 안 포함하면 → 페르소나가 인식의")
        print("    **수준(보정)** 을 옮긴 것이다. 이건 '얼마나 잘 보는가'와 다른 축이다.")
        print("  **|오차| 차이**가 0을 포함하면 → 정답에 얼마나 가까운지는 안 변했다.")
    print()


if __name__ == "__main__":
    main()
