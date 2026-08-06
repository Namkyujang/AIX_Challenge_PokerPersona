"""수집 진행 상황을 GitHub `status` 브랜치에 올린다 — 외부에서 휴대폰으로 확인용.

왜 이렇게 하나: 랩실 PC는 사설망(172.29.x)이라 밖에서 접속이 안 되고, 원격 도구를
깔 수 없는 상황도 있다. 그런데 git push는 방화벽을 넘어 이미 작동한다.
그래서 GitHub를 우편함처럼 쓴다.

⚠ **작업 트리를 절대 건드리지 않는다.** 수집이 도는 중에 checkout/add/commit을 하면
   위험하므로, git plumbing으로 커밋 객체만 직접 만들어 밀어 넣는다.
   HEAD도 인덱스도 바뀌지 않는다.

보는 곳:
    https://github.com/<사용자>/<저장소>/blob/status/STATUS.md

사용:
    python scripts/push_status.py outputs/main720 --target 720
    python scripts/push_status.py outputs/main720 --target 720 --dry-run
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def git(*args, stdin=None):
    # commit-tree는 작성자 정보를 요구한다. git config가 안 된 PC(랩실이 그랬다)에서
    # 죽지 않도록 환경변수로 기본값을 준다 — 이미 설정돼 있으면 그쪽이 우선한다.
    env = dict(os.environ)
    env.setdefault("GIT_AUTHOR_NAME", "status-bot")
    env.setdefault("GIT_AUTHOR_EMAIL", "status-bot@localhost")
    env.setdefault("GIT_COMMITTER_NAME", env["GIT_AUTHOR_NAME"])
    env.setdefault("GIT_COMMITTER_EMAIL", env["GIT_AUTHOR_EMAIL"])
    # ⚠ **바이트로 주고받는다.** text=True로 넘기면 윈도우에서 파이썬이 '\n'을
    #   '\r\n'으로 자동 변환해, mktree에 넘긴 줄의 파일명이 'STATUS.md\r'이 된다.
    #   그러면 GitHub에 이름이 깨진 파일이 올라가고 URL이 404가 난다(실측 2026-08-06).
    #   맥/리눅스는 변환이 없어서 이 버그가 안 보인다.
    r = subprocess.run(
        ["git", "-C", ROOT] + list(args),
        input=None if stdin is None else stdin.encode("utf-8"),
        capture_output=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} 실패:\n"
                           f"{r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout.decode("utf-8", "replace").strip()


def build_report(run_dir: str, target: int) -> str:
    index = os.path.join(run_dir, "index.jsonl")
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    if not os.path.exists(index):
        return (f"# 수집 상태\n\n갱신 {now}\n\n"
                f"⚠ `{index}` 가 아직 없습니다. 시작 전이거나 경로가 다릅니다.\n")

    rows = []
    with open(index, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass                      # 쓰는 중이라 마지막 줄이 잘렸을 수 있다

    n = len(rows)
    L = [f"# 수집 상태", "", f"갱신 **{now}**", ""]
    L.append(f"## 진행: **{n} / {target}건**  ({n/target:.1%})")
    L.append("")

    if not rows:
        L.append("아직 완료된 건이 없습니다. 모델 로드/시나리오 생성 중일 수 있습니다.")
        return "\n".join(L) + "\n"

    # 속도와 남은 시간
    secs = [r["gen_sec"] for r in rows if r.get("gen_sec")]
    if secs:
        per = sum(secs) / len(secs)
        left = (target - n) * per
        L.append(f"- 건당 평균 **{per:.0f}초**")
        L.append(f"- 남은 예상 시간 **{left/3600:.1f}시간** "
                 f"(완료 예상 {time.strftime('%m/%d %H:%M', time.localtime(time.time()+left))})")
    L.append(f"- 마지막 기록 시각: {rows[-1].get('time', '?')}")
    L.append("")

    # 조건별 — 상한 소진이 갈리는지가 핵심
    by_p = defaultdict(list)
    for r in rows:
        by_p[r.get("persona")].append(r)
    L.append("## 조건별")
    L.append("")
    L.append("| 조건 | n | 평균토큰 | 상한소진 | 행동없음 | 승률없음 | 활성화없음 |")
    L.append("|---|---|---|---|---|---|---|")
    caps = {}
    for p in sorted(by_p):
        s = by_p[p]
        m = len(s)
        cap = sum(1 for r in s if r.get("hit_cap"))
        caps[p] = cap / m
        L.append(f"| {p} | {m} | {sum(r.get('n_generated',0) for r in s)/m:.0f} | "
                 f"{cap/m:.0%} | {sum(1 for r in s if not r.get('parsed_action'))/m:.0%} | "
                 f"{sum(1 for r in s if r.get('equity_vs_range') is None)/m:.0%} | "
                 f"{sum(1 for r in s if not r.get('activations'))/m:.0%} |")
    L.append("")

    # 경고
    warn = []
    if len(caps) > 1 and max(caps.values()) - min(caps.values()) > 0.10:
        warn.append(f"**상한 소진율이 조건마다 {min(caps.values()):.0%}~{max(caps.values()):.0%}로 "
                    f"갈립니다.** 잘린 것을 competence 손상으로 오판하게 됩니다.")
    bad = sum(1 for r in rows if not (r.get("ground_truth") or {}).get("opp_in_survivors"))
    if bad:
        warn.append(f"**자기일관성 실패 {bad}건** — E_R 정답이 무의미해집니다. 즉시 확인 필요.")
    stale = time.time() - os.path.getmtime(index)
    if stale > 3600:
        warn.append(f"**{stale/3600:.1f}시간째 새 기록이 없습니다.** 멈췄을 수 있습니다.")
    if warn:
        L.append("## ⚠ 경고")
        L.append("")
        L += [f"- {w}" for w in warn]
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--target", type=int, default=720)
    ap.add_argument("--branch", default="status")
    ap.add_argument("--dry-run", action="store_true", help="화면에 찍기만 하고 push 안 함")
    args = ap.parse_args()

    d = args.run_dir if os.path.isabs(args.run_dir) else os.path.join(ROOT, args.run_dir)
    report = build_report(d, args.target)

    if args.dry_run:
        print(report)
        return 0

    # --- 작업 트리를 건드리지 않고 커밋 객체만 만든다 -----------------------
    blob = git("hash-object", "-w", "--stdin", stdin=report)
    tree = git("mktree", stdin=f"100644 blob {blob}\tSTATUS.md\n")
    # 부모 없는 커밋(orphan) — 매번 새로 만들고 force push 하므로 이력이 안 쌓인다
    commit = git("commit-tree", tree, "-m",
                 f"status {time.strftime('%Y-%m-%d %H:%M')}")
    git("push", "--force", "origin", f"{commit}:refs/heads/{args.branch}")

    url = git("remote", "get-url", "origin")
    if url.endswith(".git"):
        url = url[:-4]
    print(f"[{time.strftime('%H:%M:%S')}] 올림 -> {url}/blob/{args.branch}/STATUS.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
