"""Get pinned public research copies after reviewing the original dataset terms."""

import csv, hashlib, io, json, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

VERSIONS = {
    "Weizmann": "599370ecdb63db3fe46ce55d3182ab4192766d52",
    "KTH": "574b270cd7dcb43bddb79bcbb5c4e49b1acab874",
}
CATALOG = "7e5f658f2093d34e064d15962e998bbe6e919f6d7ae1f0871f36914fa53c0c4a"
ANNOTATION = "4a1287ee0318ea6662c74fe66d4cfdadeb627996d1c34ac2fed38e628ab1eb4b"


def request(url):
    return subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--retry",
            "2",
            "--max-time",
            "90",
            url,
        ]
    )


def prepare():
    """Regenerate the original action manifest without distributing filenames or videos."""
    dest = Path("videos.csv")
    if not dest.exists():
        out = io.StringIO(newline="")
        w = csv.writer(out)
        w.writerow(["task", "repo", "revision", "relative", "bytes", "sha256"])
        for name, rev in VERSIONS.items():
            for fold in ["train", "validation", "test"] if name == "KTH" else ["train"]:
                url = f"https://huggingface.co/api/datasets/dronefreak/{name}-Actions/tree/{rev}/data/{fold}"
                for r in json.loads(request(url)):
                    if not r["path"].endswith(".mp4"):
                        continue
                    k = "weizmann" if name == "Weizmann" else Path(r["path"]).stem[-2:]
                    w.writerow([k, name + "-Actions", rev, r["path"], r["size"], r["lfs"]["oid"]])
        raw = out.getvalue().encode()
        if hashlib.sha256(raw).hexdigest() != CATALOG:
            raise ValueError("Check upstream file list against archived videos.csv")
        dest.write_bytes(raw)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != CATALOG:
        raise ValueError("Unexpected videos.csv")
    p = Path("refs/kth.txt")
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        for url in [
            "https://www.csc.kth.se/cvap/actions/00sequences.txt",
            "https://huggingface.co/datasets/dronefreak/KTH-Actions/resolve/"
            + VERSIONS["KTH"]
            + "/original/00sequences.txt",
        ]:
            try:
                raw = request(url)
            except subprocess.CalledProcessError:
                continue
            if hashlib.sha256(raw).hexdigest() == ANNOTATION:
                p.write_bytes(raw)
                break
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != ANNOTATION:
        raise ValueError("Unexpected or missing KTH timing file")


def get(r):
    p = Path("data") / r["task"] / Path(r["relative"]).name
    p.parent.mkdir(parents=True, exist_ok=True)

    def ok(f):
        return (
            f.exists()
            and f.stat().st_size == int(r["bytes"])
            and hashlib.sha256(f.read_bytes()).hexdigest() == r["sha256"]
        )

    if ok(p):
        return True
    url = (
        "https://huggingface.co/datasets/dronefreak/"
        + r["repo"]
        + "/resolve/"
        + r["revision"]
        + "/"
        + r["relative"]
    )
    f = p.with_suffix(".partial")
    for tryid in range(3):
        proc = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--max-time",
                "90",
                "--connect-timeout",
                "20",
                "-o",
                str(f),
                url,
            ],
            capture_output=True,
        )
        if proc.returncode == 0 and ok(f):
            f.replace(p)
            return True
        if tryid < 2:
            time.sleep(5 + 10 * tryid)
    print("Failed", p.name, proc.stderr[:80], flush=True)
    return False


def main():
    prepare()
    if sys.argv[1:] == ["--manifest-only"]:
        return
    with open("videos.csv") as fp:
        records = list(csv.DictReader(fp))
    for task in sys.argv[1:] or ["weizmann", "d4", "d1", "d2", "d3"]:
        part = [r for r in records if r["task"] == task]
        assert part
        print(task, len(part), flush=True)
        s = 0
        t = time.time()
        with ThreadPoolExecutor(max_workers=7) as ex:
            for i, ok in enumerate(ex.map(get, part), 1):
                s += int(ok)
                if i % 10 == 0 or i == len(part):
                    print(task, i, s, round(time.time() - t), flush=True)
        if s != len(part):
            raise RuntimeError("Incomplete task " + task)
        print("Verified", task, s, flush=True)


if __name__ == "__main__":
    main()
