#!/usr/bin/env python3
"""Download a list of (url, relpath) pairs in parallel with curl, skip existing. usage: mirror_list.py LIST OUTDIR [workers]"""
import sys, os, subprocess, concurrent.futures as cf
lst, outd = sys.argv[1], sys.argv[2]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 32
items = [l.rstrip('\n').split('\t') for l in open(lst) if l.strip()]
def get(it):
    url, rel = it; f = os.path.join(outd, rel)
    if os.path.exists(f) and os.path.getsize(f) > 0: return 0
    os.makedirs(os.path.dirname(f), exist_ok=True)
    for _ in range(8):
        r = subprocess.run(['curl', '-s', '-f', '-L', '--max-time', '600', '-o', f + '.tmp', url])
        if r.returncode == 0: os.rename(f + '.tmp', f); return 0
    return 1
with cf.ThreadPoolExecutor(W) as ex:
    bad = 0
    for n, b in enumerate(ex.map(get, items)):
        bad += b
        if n % 5000 == 0: print(n, len(items), 'bad', bad, flush=True)
print('DONE bad', bad, flush=True)
