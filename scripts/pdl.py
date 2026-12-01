#!/usr/bin/env python3
"""Parallel, resumable ranged downloader (curl-based). usage: pdl.py URL OUT SIZE [workers] [piece_MB]"""
import sys, os, subprocess, concurrent.futures as cf, time
url, out, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
W = int(sys.argv[4]) if len(sys.argv) > 4 else 8
P = (int(sys.argv[5]) if len(sys.argv) > 5 else 256) * 2**20
pdir = out + '.parts'; os.makedirs(pdir, exist_ok=True)
pieces = [(i, s, min(s + P, size) - 1) for i, s in enumerate(range(0, size, P))]
def get(p):
    i, a, b = p; f = f'{pdir}/{i:05d}'; need = b - a + 1
    for t in range(50):
        if os.path.exists(f) and os.path.getsize(f) == need: return i
        have = os.path.getsize(f) if os.path.exists(f) else 0
        if have > need: os.remove(f); have = 0
        subprocess.run(['curl', '-s', '-L', '--max-time', '1800', '-r', f'{a+have}-{b}', '-o', f + '.tmp', url])
        if os.path.exists(f + '.tmp'):
            with open(f, 'ab') as o, open(f + '.tmp', 'rb') as t_: o.write(t_.read())
            os.remove(f + '.tmp')
        if os.path.exists(f) and os.path.getsize(f) == need: return i
        time.sleep(min(60, 5 * (t + 1)))
    raise RuntimeError(f'piece {i} failed')
t0 = time.time()
with cf.ThreadPoolExecutor(W) as ex:
    for n, i in enumerate(ex.map(get, pieces)):
        if n % 10 == 0: print(f'{n+1}/{len(pieces)} {time.time()-t0:.0f}s', flush=True)
with open(out + '.tmp', 'wb') as o:
    for i, _, _ in pieces:
        with open(f'{pdir}/{i:05d}', 'rb') as f_:
            while (c := f_.read(2**26)): o.write(c)
assert os.path.getsize(out + '.tmp') == size
os.rename(out + '.tmp', out)
import shutil; shutil.rmtree(pdir); print('DONE', time.time() - t0, flush=True)
