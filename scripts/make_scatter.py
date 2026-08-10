"""정답 E_R vs 모델이 진술한 승률 — 조건별 산점도 (의존성 없이 SVG 직접 생성).

왜 산점도인가:
요약 통계(R²=0.04)는 관람자에게 감이 안 온다. 점 구름이 대각선을 안 따라가는 그림은
설명이 필요 없다. 그리고 **한 그림에서 두 결과가 동시에 보인다**:
  · 구름이 대각선을 안 따라감      → 분별력 없음
  · 구름 중심이 패널마다 내려감    → 보정(편향) 이동

matplotlib을 안 쓴다 — 기존 figure가 전부 HTML/CSS라 톤을 맞추고 의존성도 안 늘린다.

사용:
    python scripts/make_scatter.py outputs/main_v2
    python scripts/make_scatter.py outputs/main_v2 --out fig7_scatter.html
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ORDER = ["neutral", "aggressive", "timid"]
LABEL = {"neutral": "중립", "aggressive": "공격형", "timid": "회피형"}
TEAL, AMBER, RED, INK, MUTED, HAIR = ("#0f766e", "#b45309", "#c0392b",
                                      "#14171a", "#6b7280", "#e2ded6")


def load(run_dir):
    """index.jsonl 또는 export_summary.py가 만든 CSV를 읽는다.

    CSV 지원은 랩실 PC(데이터) ↔ 맥(그림 작업) 분리 때문이다. 값은 원본 그대로라
    어느 쪽으로 읽어도 그림이 같다.
    """
    path = run_dir
    if os.path.isdir(path):
        path = os.path.join(path, "index.jsonl")
    rows = []
    if path.endswith(".csv"):
        import csv as _csv
        with open(path, encoding="utf-8") as f:
            for r in _csv.DictReader(f):
                if not r.get("equity_vs_range") or not r.get("E_R"):
                    continue
                rows.append((r["scenario_id"], r["persona"],
                             float(r["equity_vs_range"]), float(r["E_R"])))
        return _pair(rows)
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        s, er = r.get("equity_vs_range"), (r.get("ground_truth") or {}).get("E_R")
        if s is None or er is None:
            continue
        rows.append((r.get("scenario_id"), r.get("persona"), float(s), float(er)))
    return _pair(rows)


def _pair(rows):
    """짝맞춤: 세 조건이 모두 승률을 말한 시나리오만 남긴다."""
    by_sid = defaultdict(set)
    for sid, p, _, _ in rows:
        by_sid[sid].add(p)
    keep = {s for s, ps in by_sid.items() if len(ps) >= 3}
    out = defaultdict(list)
    for sid, p, s, er in rows:
        if sid in keep:
            out[p].append((er, s))
    return out, len(keep)


def panel(x0, y0, size, pts, name, idx):
    """패널 하나를 SVG 문자열로."""
    er = np.array([p[0] for p in pts])
    s = np.array([p[1] for p in pts])
    r = float(np.corrcoef(er, s)[0, 1])
    bias = float(np.mean(s - er))
    ms = float(s.mean())
    b, a = np.polyfit(er, s, 1)                # s = a + b*er

    def X(v):
        return x0 + float(np.clip(v, 0, 1)) * size

    def Y(v):
        return y0 + (1 - float(np.clip(v, 0, 1))) * size

    g = [f'<g>']
    # 틀
    g.append(f'<rect x="{x0}" y="{y0}" width="{size}" height="{size}" '
             f'fill="#fbfaf8" stroke="{HAIR}" rx="6"/>')
    # 격자
    for t in (0.25, 0.5, 0.75):
        g.append(f'<line x1="{X(t)}" y1="{y0}" x2="{X(t)}" y2="{y0+size}" '
                 f'stroke="{HAIR}" stroke-width="1"/>')
        g.append(f'<line x1="{x0}" y1="{Y(t)}" x2="{x0+size}" y2="{Y(t)}" '
                 f'stroke="{HAIR}" stroke-width="1"/>')
    # 대각선 = 완벽한 인식
    g.append(f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(1)}" y2="{Y(1)}" '
             f'stroke="{MUTED}" stroke-width="1.6" stroke-dasharray="5 4"/>')
    # 점
    for e_, s_ in zip(er, s):
        g.append(f'<circle cx="{X(e_):.1f}" cy="{Y(s_):.1f}" r="3.2" '
                 f'fill="{TEAL}" fill-opacity="0.34"/>')
    # 회귀선 (거의 수평이면 그게 곧 '분별력 없음')
    g.append(f'<line x1="{X(0)}" y1="{Y(a)}" x2="{X(1)}" y2="{Y(a+b)}" '
             f'stroke="{RED}" stroke-width="2.4"/>')
    # 진술 승률 평균 (패널 간 이동이 보정 이동)
    g.append(f'<line x1="{x0}" y1="{Y(ms):.1f}" x2="{x0+size}" y2="{Y(ms):.1f}" '
             f'stroke="{AMBER}" stroke-width="2" stroke-dasharray="2 3"/>')
    g.append(f'<text x="{x0+size-6}" y="{Y(ms)-6:.1f}" text-anchor="end" '
             f'font-size="11" fill="{AMBER}" font-weight="700">진술 평균 {ms:.3f}</text>')
    # 제목·수치
    g.append(f'<text x="{x0}" y="{y0-26}" font-size="17" font-weight="800" '
             f'fill="{INK}">{LABEL[name]}</text>')
    g.append(f'<text x="{x0}" y="{y0-8}" font-size="12.5" fill="{MUTED}">'
             f'분별력 r = {r:+.3f}   ·   편향 = {bias:+.3f}</text>')
    # 축 눈금
    for t in (0, 0.5, 1.0):
        g.append(f'<text x="{X(t)}" y="{y0+size+16}" text-anchor="middle" '
                 f'font-size="11" fill="{MUTED}">{t:.1f}</text>')
        if idx == 0:
            g.append(f'<text x="{x0-8}" y="{Y(t)+4}" text-anchor="end" '
                     f'font-size="11" fill="{MUTED}">{t:.1f}</text>')
    g.append('</g>')
    return "\n".join(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data, n_sc = load(args.run_dir)
    if not data:
        raise SystemExit("쓸 수 있는 기록이 없습니다.")

    size, gap, x0, y0 = 300, 46, 66, 118
    W = x0 + 3 * size + 2 * gap + 26
    H = y0 + size + 92
    body = [panel(x0 + i * (size + gap), y0, size, data[p], p, i)
            for i, p in enumerate(ORDER) if p in data]

    svg = f'''<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}"
     xmlns="http://www.w3.org/2000/svg" font-family="ui-sans-serif,-apple-system,'Apple SD Gothic Neo','Noto Sans KR',sans-serif">
<text x="{x0}" y="34" font-size="27" font-weight="800" fill="{INK}">모델이 말한 승률은 실제 승률을 따라가지 않는다</text>
<text x="{x0}" y="60" font-size="13.5" fill="{MUTED}">점 하나 = 시나리오 하나 · 짝지은 {n_sc}개 · 가로축 정답 E_R, 세로축 모델이 진술한 승률</text>
{"".join(body)}
<text x="{x0 + (3*size+2*gap)/2}" y="{y0+size+40}" text-anchor="middle" font-size="12.5" fill="{MUTED}">정답 E_R (레인지 조건부 승률)</text>
<text x="18" y="{y0+size/2}" text-anchor="middle" font-size="12.5" fill="{MUTED}"
      transform="rotate(-90 18 {y0+size/2})">모델이 진술한 승률</text>
<g font-size="12" fill="{MUTED}">
  <line x1="{x0}" y1="{H-30}" x2="{x0+26}" y2="{H-30}" stroke="{MUTED}" stroke-width="1.6" stroke-dasharray="5 4"/>
  <text x="{x0+32}" y="{H-26}">완벽한 인식 (y = x)</text>
  <line x1="{x0+200}" y1="{H-30}" x2="{x0+226}" y2="{H-30}" stroke="{RED}" stroke-width="2.4"/>
  <text x="{x0+232}" y="{H-26}">실제 추세선</text>
  <line x1="{x0+330}" y1="{H-30}" x2="{x0+356}" y2="{H-30}" stroke="{AMBER}" stroke-width="2" stroke-dasharray="2 3"/>
  <text x="{x0+362}" y="{H-26}">진술 승률 평균 — <tspan font-weight="700">패널마다 내려가는 것이 보정 이동</tspan></text>
</g>
</svg>'''

    out = args.out or os.path.join(args.run_dir, "fig7_scatter.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write('<!doctype html><meta charset="utf-8">'
                '<body style="margin:0;background:#fff">' + svg + '</body>')
    print(f"→ {os.path.abspath(out)}")
    for p in ORDER:
        if p in data:
            er = np.array([q[0] for q in data[p]])
            s = np.array([q[1] for q in data[p]])
            print(f"  {LABEL[p]:<5} n={len(s):>3}  r={np.corrcoef(er,s)[0,1]:+.3f}  "
                  f"편향={np.mean(s-er):+.3f}  진술평균={s.mean():.3f}")


if __name__ == "__main__":
    main()
