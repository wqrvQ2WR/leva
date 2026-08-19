#!/usr/bin/env python3
"""레바스튜디오 쇼츠의 '완성 그림' 프레임을 자동으로 뽑아 저장한다.

쇼츠 구조가 두 가지다.
  1) 스피드페인팅형 : 그리는 과정 -> 마지막에 완성 그림 풀프레임  (마지막 컷이 정답)
  2) 방송클립형     : 내용 -> 채널 아웃트로 카드                   (마지막 컷은 버려야 함)

그래서 영상 뒷부분을 장면 전환 기준으로 잘라 후보 컷을 여러 개 뽑고,
여러 영상에서 똑같이 반복되는 컷(= 채널 아웃트로)은 자동으로 걸러낸다.
한번 배운 아웃트로는 저장 폴더의 .outro 에 기억해 둔다.

사용법
    python3 leva.py                # 최근 20개
    python3 leva.py -n 100         # 최근 100개
    python3 leva.py URL            # 다른 채널/재생목록/영상도 가능
    python3 leva.py -o ~/Pictures/leva --keep
"""
import argparse
import concurrent.futures as cf
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CHANNEL = "https://www.youtube.com/channel/UCFqvKeEMGrJfJPEOafy1v4Q/shorts"
NAME_TMPL = "%(upload_date>%Y%m%d)s_%(id)s_%(title).50s.%(ext)s"
# 기본 클라이언트가 403 나는 영상이 있어 순서대로 재시도한다.
# (web_embedded 는 1080p 까지 나오고, mweb 은 360p 뿐이지만 최후 보루)
CLIENTS = [None, "web_embedded", "mweb"]
SCENE_TH = 0.3      # 장면 전환 판정 임계값
MIN_SEG = 0.5       # 이보다 짧은 컷은 후보에서 제외 (초)
MAX_CAND = 10       # 영상당 후보 컷 개수 (아웃트로가 여러 컷을 먹는 영상이 있다)
SAME = 6.0          # 16x16 지문 평균 차이가 이 이하면 같은 프레임으로 본다
TEMPLATE = Path(__file__).parent / "outro_card.png"   # 채널 아웃트로 카드 로고
EDGE_TH = 0.18      # 템플릿 엣지 매칭 점수가 이 이상이면 아웃트로


def run(cmd):
    return subprocess.run(cmd, capture_output=True)


def duration(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "csv=p=0", str(path)]).stdout.decode().strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


def gray(path, t=None, n=8):
    """이미지/영상에서 n x n 그레이스케일 픽셀을 뽑는다."""
    cmd = ["ffmpeg", "-v", "error"]
    if t is not None:
        cmd += ["-ss", f"{t:.3f}"]
    cmd += ["-i", str(path), "-frames:v", "1", "-vf", f"scale={n}:{n}",
            "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    return run(cmd).stdout


def flat(path, t):
    """페이드아웃/암전처럼 사실상 단색인 프레임인지."""
    px = gray(path, t)
    return not px or (max(px) - min(px)) < 8


def fingerprint(png):
    """가운데 절반만 잘라 16x16 로 줄인 걸 지문으로 쓴다.

    - 8x8 average hash 는 '흰 배경 + 가운데 캐릭터' 그림끼리 자꾸 같다고 나와서 못 쓴다.
    - 아웃트로에 영상별 제목 바가 붙은 변종이 있어서, 위아래를 잘라내야 같은 카드로 인식된다."""
    px = run(["ffmpeg", "-v", "error", "-i", str(png), "-frames:v", "1",
              "-vf", "crop=iw:ih/2:0:ih/4,scale=16:16", "-pix_fmt", "gray",
              "-f", "rawvideo", "-"]).stdout
    return px if px else None


def outro_score(png):
    """아웃트로 카드 로고가 프레임 안에 있는지 (크기·위치 무관) 0~1 점수.

    카드에 영상별 제목 바가 붙는 변종이 있어 지문 비교로는 안 잡힌다.
    엣지 맵끼리 여러 배율로 템플릿 매칭하면 정상 그림(~0.13)과 확실히 갈린다.
    OpenCV 가 없으면 0 을 돌려주고 지문 방식만 쓴다."""
    try:
        import cv2
    except ImportError:
        return 0.0
    if not TEMPLATE.exists():
        return 0.0
    tpl = cv2.imread(str(TEMPLATE), cv2.IMREAD_GRAYSCALE)
    img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    if tpl is None or img is None:
        return 0.0
    h, w = img.shape
    img = cv2.resize(img, (480, int(480 * h / w)))
    ie, te = cv2.Canny(img, 80, 200), cv2.Canny(tpl, 80, 200)
    best = 0.0
    for tw in range(80, 441, 20):
        t = cv2.resize(te, (tw, int(tw * te.shape[0] / te.shape[1])))
        if t.shape[0] >= ie.shape[0] or t.shape[1] >= ie.shape[1]:
            continue
        best = max(best, float(cv2.matchTemplate(ie, t, cv2.TM_CCOEFF_NORMED).max()))
    return best


def close(a, b):
    """두 지문이 사실상 같은 그림인지 (픽셀 평균 차이 기준)."""
    if not a or not b or len(a) != len(b):
        return False
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a) <= SAME


def cuts(path, start, end):
    """start~end 구간의 장면 전환 시각 목록 (절대 초)."""
    r = run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", str(path),
             "-vf", f"select='gt(scene,{SCENE_TH})',metadata=print:file=-",
             "-an", "-f", "null", "-"])
    times = [start + float(m) for m in re.findall(r"pts_time:([\d.]+)", r.stdout.decode())]
    return [t for t in times if start < t < end]


def candidates(path, dur, offset, window):
    """뒤에서부터 컷 단위로 훑으며 대표 프레임 시각을 뽑는다."""
    start = max(dur - window, 0.0)
    bounds = [start] + cuts(path, start, dur) + [dur]
    out = []
    for i in range(len(bounds) - 1, 0, -1):
        s, e = bounds[i - 1], bounds[i]
        if e - s < MIN_SEG:
            continue
        t = e - offset if e - offset > s + 0.15 else (s + e) / 2
        if flat(path, t):
            continue
        out.append(t)
        if len(out) >= MAX_CAND:
            break
    return out or [max(dur - offset, 0.0)]


def download(vid, work, maxres):
    for client in CLIENTS:
        cmd = ["yt-dlp", "--no-simulate", "--print", "after_move:filepath",
               "-f", "bv*/b", "-S", f"res:{maxres},+size", "--no-playlist",
               "-o", str(work / NAME_TMPL), f"https://www.youtube.com/watch?v={vid}"]
        if client:
            cmd[1:1] = ["--extractor-args", f"youtube:player_client={client}"]
        r = run(cmd)
        out = r.stdout.decode().strip()
        if r.returncode == 0 and out:
            path = Path(out.splitlines()[-1])
            if path.exists():
                return path, ""
        err = (r.stderr.decode().strip().splitlines() or [""])[-1]
    return None, err


def collect(vid, tmpdir, args):
    """영상 1개: 받아서 후보 프레임들을 tmp 에 저장하고 정보 반환."""
    work = Path(tmpdir) / vid
    work.mkdir(exist_ok=True)
    video, err = download(vid, work, args.res)
    if not video:
        return {"id": vid, "error": f"다운로드 실패: {err}"}
    dur = duration(video)
    if dur <= 0:
        return {"id": vid, "error": "길이 확인 불가"}

    frames, hashes = [], []
    for i, t in enumerate(candidates(video, dur, args.offset, args.window)):
        png = work / f"cand{i}.png"
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video),
             "-frames:v", "1", str(png)])
        if png.exists() and png.stat().st_size:
            frames.append(png)
            hashes.append(fingerprint(png))
    if not frames:
        return {"id": vid, "error": "프레임 추출 실패"}
    if args.keep:
        shutil.move(str(video), Path(args.out).expanduser() / video.name)
    else:
        video.unlink(missing_ok=True)
    return {"id": vid, "stem": video.stem, "frames": frames, "hashes": hashes,
            "scores": {}, "pick": 0}


def save(rec, outdir, archive, again=False):
    shutil.copyfile(rec["frames"][rec["pick"]], outdir / (rec["stem"] + ".png"))
    if not again:
        with archive.open("a") as f:
            f.write(rec["id"] + "\n")


def choose(rec, outro):
    """아웃트로로 판정되는 컷은 건너뛴다. (지문 일치 + 카드 로고 검출)"""
    for i, h in enumerate(rec["hashes"]):
        if any(close(h, o) for o in outro):
            continue
        if i not in rec["scores"]:
            rec["scores"][i] = outro_score(rec["frames"][i])
        if rec["scores"][i] >= EDGE_TH:
            continue
        rec["pick"] = i
        return
    rec["pick"] = len(rec["hashes"]) - 1


def learn_outro(recs, outro):
    """여러 영상이 똑같은 컷으로 끝나면 그건 그림이 아니라 아웃트로다."""
    new = False
    for i, a in enumerate(recs):
        ha = a["hashes"][a["pick"]]
        if any(close(ha, o) for o in outro):
            continue
        if sum(1 for b in recs[i + 1:] if close(ha, b["hashes"][b["pick"]])) >= 1:
            outro.append(ha)
            new = True
    return new


def relearn(recs, outro, outdir, archive):
    """새로 알아낸 아웃트로를 반영해 이미 저장한 것까지 다시 고른다. 교체된 장수 반환."""
    fixed = 0
    while learn_outro(recs, outro):
        for rec in recs:
            old = rec["pick"]
            choose(rec, outro)
            if rec["pick"] != old:
                save(rec, outdir, archive, again=True)
                fixed += 1
    return fixed


def main():
    ap = argparse.ArgumentParser(description="레바스튜디오 쇼츠 완성 그림 프레임 저장기")
    ap.add_argument("url", nargs="?", default=CHANNEL, help="채널/재생목록/영상 URL (기본: 레바스튜디오 쇼츠)")
    ap.add_argument("-o", "--out", default=str(Path(__file__).parent / "frames"), help="저장 폴더")
    ap.add_argument("-n", "--limit", type=int, default=20, help="최근 몇 개까지 (기본 20)")
    ap.add_argument("--offset", type=float, default=0.3, help="컷 끝에서 몇 초 앞 프레임을 쓸지 (기본 0.3)")
    ap.add_argument("--window", type=float, default=35.0, help="영상 뒤쪽 몇 초를 분석할지 (기본 35)")
    ap.add_argument("--res", type=int, default=1920, help="받을 최대 세로 해상도 (기본 1920)")
    ap.add_argument("-j", "--jobs", type=int, default=4, help="동시 처리 개수 (기본 4)")
    ap.add_argument("--all", action="store_true", help="이미 받은 것도 다시 처리")
    ap.add_argument("--keep", action="store_true", help="영상 파일도 같이 보관")
    args = ap.parse_args()

    for prog in ("yt-dlp", "ffmpeg", "ffprobe"):
        if not shutil.which(prog):
            sys.exit(f"{prog} 가 필요하다:  brew install {'yt-dlp' if prog == 'yt-dlp' else 'ffmpeg'}")

    outdir = Path(args.out).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)
    args.out = str(outdir)
    archive = outdir / ".done"
    outro_file = outdir / ".outro"
    done = set(archive.read_text().split()) if archive.exists() else set()
    outro = [bytes.fromhex(x) for x in outro_file.read_text().split()] if outro_file.exists() else []

    print(f"목록 확인: {args.url}")
    r = run(["yt-dlp", "--flat-playlist", "--playlist-end", str(args.limit),
             "--print", "%(id)s", args.url])
    if r.returncode != 0:
        sys.exit("목록 가져오기 실패:\n" + r.stderr.decode().strip())
    ids = [x for x in r.stdout.decode().split() if x]
    todo = ids if args.all else [v for v in ids if v not in done]
    print(f"영상 {len(ids)}개 중 새 것 {len(todo)}개 -> {outdir}")
    if not todo:
        return

    saved, failed = 0, []
    with tempfile.TemporaryDirectory() as tmp:
        recs = []
        with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futs = {ex.submit(collect, v, tmp, args): v for v in todo}
            for i, fut in enumerate(cf.as_completed(futs), 1):
                rec = fut.result()
                if "error" in rec:
                    failed.append(f"{rec['id']} {rec['error']}")
                    print(f"[{i}/{len(todo)}] 실패: {rec['id']} {rec['error']}")
                else:
                    # 일단 지금까지 아는 아웃트로 기준으로 바로 저장한다.
                    # (다 끝나면 새로 학습한 아웃트로 기준으로 교체)
                    recs.append(rec)
                    choose(rec, outro)
                    save(rec, outdir, archive)
                    saved += 1
                    print(f"[{i}/{len(todo)}] 저장: {rec['stem'][:60]}")
                    # 처리할 때마다 아웃트로를 다시 학습해 이미 저장한 것도 바로 교체한다
                    n = relearn(recs, outro, outdir, archive)
                    if n:
                        outro_file.write_text("\n".join(h.hex() for h in outro))
                        print(f"    아웃트로 학습 -> {n}장 앞 컷으로 교체")

    print(f"\n완료: {saved}장 저장 -> {outdir}" + (f" (실패 {len(failed)}개)" if failed else ""))


if __name__ == "__main__":
    main()
