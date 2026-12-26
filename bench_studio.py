"""Time the 1536 × 1024 short-prompt Studio 05 worker in isolation.

Launch using the Studio XPU environment. The executable worker performs its
own free-XPU preflight. Output directories are new and exclusively created.
No model or automatic image downloads. Leave the local canvas idle.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from PIL import Image

FOX = "a cinematic photograph of a red fox standing on snowy pine needles at golden hour, sharp focus, 85mm lens"
JOB = dict(width=1536, height=1024, steps=4, strength=0., attention='sage', seed=42, prompt=FOX)
REFERENCE = 'a578c18b1cdcce5e798232de2c772ed1e33d815a275fb248fd8010ff9df12d27'


def check_ready():
    if os.name == 'nt':
        power = (ctypes.c_ubyte * 12)()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power)) or power[0] != 1:
            raise RuntimeError('Connect AC and check power')
    try:
        with build_opener(ProxyHandler({})).open('http://127.0.0.1:8197/studio-health', timeout=3) as response:
            status = json.load(response)
        if status.get('busy') or status.get('worker'):
            raise RuntimeError('The local canvas worker is active')
    except URLError as exc:
        if not isinstance(exc.reason, ConnectionRefusedError):
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='New output folder')
    parser.add_argument('--warm', type=int, default=2, choices=range(1, 11))
    parser.add_argument('--resident', type=int, default=16, choices=range(1, 29))
    parser.add_argument('--device', action='store_true', help='Disable host-USM weight storage')
    parser.add_argument('--no-balance', action='store_true', help='Keep original streaming allocations')
    parser.add_argument('--down64', action='store_true', help='Enable experimental padded down projections')
    args = parser.parse_args()
    root = Path(os.environ.get('STUDIO_ENGINE', r'D:\Krea-XPU-Studio\engine05'))
    if not (root/'worker.py').is_file():
        parser.error('Point STUDIO_ENGINE to the local engine05 directory')
    check_ready()
    output = args.directory.resolve()
    if shutil.disk_usage(output.parent).free < 3 * 2**30:
        raise RuntimeError('Check output disk space')
    output.mkdir()
    env = dict(os.environ, PYTHONUTF8='1', KREA_MAX_RESIDENT=str(args.resident),
               KREA_USM=str(int(not args.device)), KREA_BALANCE=str(int(not args.no_balance)),
               KREA_DOWN64=str(int(args.down64)))
    first = time.perf_counter()
    process = subprocess.Popen([sys.executable, '-B', '-u', 'worker.py'], cwd=root,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, encoding='utf-8')
    measurements = []
    try:
        for i in range(1 + args.warm):
            image = output/f'fox-{i}.png'
            if i:
                check_ready()
            start = time.perf_counter() if i else first
            process.stdin.write(json.dumps(dict(JOB, path=str(image))) + '\n')
            process.stdin.flush()
            for line in process.stdout:
                if not line.startswith('@@'):
                    continue
                record = json.loads(line[2:])
                if 'error' in record:
                    raise RuntimeError(record['error'])
                if record.get('done'):
                    break
            else:
                raise RuntimeError('Studio worker stopped without output')
            record['receipt_s'] = time.perf_counter() - start
            record['sha256'] = hashlib.sha256(image.read_bytes()).hexdigest()
            with Image.open(image) as png:
                if png.size != (1536, 1024) or png.format != 'PNG':
                    raise RuntimeError('Invalid output')
                png.verify()
            with (output/'measurements.jsonl').open('a', encoding='utf8') as fh:
                print(json.dumps(record), file=fh)
            name = 'cold' if not i else f'warm {i}'
            swaps = sum(row.get('stream_moves', 0) for row in record['passes'])
            print(f"{name} receipt {record['receipt_s']:.3f} s, sample {record['sample']:.3f} s, "
                  f"{record['resident']} resident, {swaps} swaps, {record['sha256'][:12]}", flush=True)
            if record['sha256'] != REFERENCE or record['sage_blocks'] != 108:
                raise RuntimeError('Local reference differs. Check backend and compare the actual pixels.')
            measurements.append(record)
        vals = [r['receipt_s'] for r in measurements[1:]]
        print(f'Warm median {statistics.median(vals):.3f} s, best {min(vals):.3f} s')
    finally:
        process.stdin.close()
        process.wait(timeout=60)
    if process.returncode:
        raise RuntimeError(f'Worker exited with {process.returncode}')


if __name__ == '__main__':
    main()
