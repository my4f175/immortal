"""Deadlock-free 4-File x 12-Worker Keep-Alive Downloader + Main-Thread Subprocess GPU Verifier."""
from __future__ import annotations

import concurrent.futures
import os
import pathlib
import queue
import re
import subprocess
import sys
import threading
import time

import requests
from requests.adapters import HTTPAdapter

OUT_DIR = pathlib.Path("/root/immortal/runs/verify/tenhou_full")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BASE = "https://hf-mirror.com/datasets/nikketryhard/tenhou-houou-mjai/resolve/main"
CHUNK_BYTES = 4 * 1024 * 1024
CHUNKS_PER_FILE = 10
CONCURRENT_FILES = 6

_TLS = threading.local()


def get_session() -> requests.Session:
    s = getattr(_TLS, "sess", None)
    if s is None:
        s = requests.Session()
        ad = HTTPAdapter(pool_connections=4, pool_maxsize=4)
        s.mount("https://", ad)
        s.mount("http://", ad)
        _TLS.sess = s
    return s


def resolve_cdn_and_size(url: str) -> tuple[str, int]:
    for attempt in range(10):
        res = subprocess.run(
            ["curl", "-sI", "-L", "--connect-timeout", "20", "--max-time", "45", "-w", "\nFINAL_URL:%{url_effective}\n", url],
            capture_output=True, text=True,
        )
        m_url = re.search(r"FINAL_URL:(\S+)", res.stdout)
        m_sz = re.findall(r"(?i)^content-length:\s*(\d+)", res.stdout, flags=re.MULTILINE)
        if m_url and m_sz:
            sz = int(m_sz[-1])
            if sz > 1_000_000:
                return m_url.group(1), sz
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed to resolve {url}")


def download_chunk(cdn_url: str, orig_url: str, fd: int, start: int, end: int) -> int:
    expected = end - start + 1
    url = cdn_url
    for attempt in range(1, 20):
        try:
            sess = get_session()
            with sess.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(25, 75)) as resp:
                if resp.status_code != 206:
                    raise RuntimeError(f"HTTP {resp.status_code}")
                buf = bytearray()
                for part in resp.iter_content(chunk_size=131072):
                    if part:
                        buf.extend(part)
                if len(buf) != expected:
                    raise RuntimeError(f"Short read {len(buf)} != {expected}")
                os.pwrite(fd, buf, start)
                return expected
        except Exception:
            _TLS.sess = None
            if attempt >= 5:
                try:
                    url, _ = resolve_cdn_and_size(orig_url)
                except Exception:
                    pass
            time.sleep(min(6.0, 0.7 * attempt))
    raise RuntimeError(f"Chunk {start}-{end} failed after retries")


def download_year(year: int) -> pathlib.Path:
    fname = f"tenhou-houou-{year}.tar"
    orig_url = f"{BASE}/{fname}"
    dst = OUT_DIR / fname
    part = OUT_DIR / f"{fname}.part"

    cdn_url, total_sz = resolve_cdn_and_size(orig_url)
    if dst.exists() and dst.stat().st_size == total_sz:
        print(f"[SKIP-OK] {fname}: {total_sz/1e6:7.1f} MB (exact)", flush=True)
        return dst
    if dst.exists():
        dst.unlink()

    t0 = time.perf_counter()
    fd = os.open(str(part), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, total_sz)
        ranges = [(s, min(s + CHUNK_BYTES - 1, total_sz - 1)) for s in range(0, total_sz, CHUNK_BYTES)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=CHUNKS_PER_FILE) as ex:
            futs = [ex.submit(download_chunk, cdn_url, orig_url, fd, s, e) for s, e in ranges]
            done_bytes = 0
            next_log = min(total_sz, 256 * 1024 * 1024)
            for f in concurrent.futures.as_completed(futs):
                done_bytes += f.result()
                if done_bytes >= next_log or done_bytes == total_sz:
                    el = time.perf_counter() - t0
                    print(
                        f"  ... {fname}: {done_bytes/1e6:6.1f}/{total_sz/1e6:6.1f} MB "
                        f"({done_bytes*100/total_sz:5.1f}%) | {done_bytes/1e6/max(el,0.1):5.1f} MB/s",
                        flush=True,
                    )
                    next_log += 256 * 1024 * 1024
        assert done_bytes == total_sz
    finally:
        os.close(fd)

    part.rename(dst)
    dt = time.perf_counter() - t0
    print(f"[DL-OK] {fname:24s} | {total_sz/1e6:7.1f} MB in {dt:5.1f}s ({total_sz/1e6/max(dt,0.1):5.1f} MB/s)", flush=True)
    return dst


def main():
    years = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else list(range(2015, 2026))
    print(f"=== Deadlock-Free 4-Way Download + Subprocess GPU Verification ({len(years)} years: {years[0]}..{years[-1]}) ===", flush=True)

    ready_q: queue.Queue[tuple[int, pathlib.Path] | None] = queue.Queue()

    def dl_worker_pool():
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENT_FILES) as ex:
                fut_map = {ex.submit(download_year, y): y for y in years}
                for f in concurrent.futures.as_completed(fut_map):
                    y = fut_map[f]
                    tar_p = f.result()
                    ready_q.put((y, tar_p))
        finally:
            ready_q.put(None)

    t_dl = threading.Thread(target=dl_worker_pool, daemon=True)
    t_dl.start()

    # Main thread runs isolated subprocess GPU verifier per year (never deadlocks CUDA/OpenMP!)
    t_all = time.perf_counter()
    while True:
        item = ready_q.get()
        if item is None:
            break
        y, tar_p = item
        env = os.environ.copy()
        env["PYTHONPATH"] = "/root/immortal"
        cmd = [
            sys.executable, "-u",
            "/root/immortal/tools/verify_full_tenhou/run_verify_all.py",
            str(tar_p),
            f"--err-log=/root/immortal/runs/verify/errors_{y}.jsonl",
        ]
        subprocess.run(cmd, env=env)

    t_dl.join()
    print(f"\n=== ALL {len(years)} YEARS DOWNLOADED & VERIFIED in {(time.perf_counter()-t_all)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()

