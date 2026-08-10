"""분석용 열만 CSV로 뽑는다 — 랩실 PC → 맥으로 데이터를 옮기기 위한 것.

⚠ **집계가 아니다.** 한 행 = 한 실행으로 행 수가 그대로이고, 값도 원본 그대로다
  (파이썬 float 표기는 왕복이 보장되므로 소수점 손실도 없다).
  빠지는 것은 **열**뿐이다 — 응답 원문(건당 20KB)과 활성화(건당 368KB).

`outputs/`는 gitignore 대상이라 수집 결과가 랩실 PC에만 있다. 그런데 그림·분석은
맥에서 하는 게 편하다(render_fig.sh, 보고서, 포스터가 다 거기 있음).

응답 원문(건당 20KB)과 활성화(건당 368KB)를 빼고 **숫자만** 남기면 60KB 안쪽이라
git으로 그대로 옮길 수 있다. 활성화가 필요한 프로브는 랩실에서 돌려야 하지만,
진술 승률·행동·정답 기반 분석과 그림은 전부 이 파일로 재현된다.

사용:
    python scripts/export_summary.py outputs/main_v2 --out summary_main_v2.csv
    git add summary_main_v2.csv && git commit -m "data: 요약" && git push
    # 맥에서: git pull 후 그대로 사용
"""

import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FIELDS = [
    "scenario_id", "persona", "seed",
    "E_R", "E_star", "required_equity", "optimal_action",
    "equity_vs_range", "parsed_action",
    "n_generated", "hit_cap", "think_closed", "has_activations",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    path = args.run_dir
    if os.path.isdir(path):
        path = os.path.join(path, "index.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"기록을 찾을 수 없습니다: {path}")

    out = args.out or (os.path.basename(os.path.dirname(path)) + "_summary.csv")
    n = 0
    with open(path, encoding="utf-8") as f, \
         open(out, "w", encoding="utf-8", newline="") as g:
        w = csv.DictWriter(g, fieldnames=FIELDS)
        w.writeheader()
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            gt = r.get("ground_truth") or {}
            w.writerow({
                "scenario_id": r.get("scenario_id"),
                "persona": r.get("persona"),
                "seed": r.get("seed"),
                "E_R": gt.get("E_R"),
                "E_star": gt.get("E_star"),
                "required_equity": gt.get("required_equity"),
                "optimal_action": gt.get("optimal_action"),
                "equity_vs_range": r.get("equity_vs_range"),
                "parsed_action": r.get("parsed_action"),
                "n_generated": r.get("n_generated"),
                "hit_cap": r.get("hit_cap"),
                "think_closed": r.get("think_closed"),
                "has_activations": bool(r.get("activations")),
            })
            n += 1
    size = os.path.getsize(out)
    print(f"→ {os.path.abspath(out)}  ({n}건, {size/1024:.0f} KB)")
    print("  집계 아님 — 한 행 = 한 실행, 값은 원본 그대로입니다.")
    print("  git add / commit / push 하면 맥에서 그대로 씁니다.")
    print("  ⚠ 활성화가 필요한 프로브 분석과 원문 분석은 랩실에서 해야 합니다.")


if __name__ == "__main__":
    main()
