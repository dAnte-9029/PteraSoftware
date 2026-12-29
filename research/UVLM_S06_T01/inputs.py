"""Pinned archive. Classify using only the two leading fields."""
import hashlib
import zipfile
from pathlib import Path

import numpy as np

ZIP = Path('.local/Lift.zip')
SHA = 'd0b86a854634c51c3e4ec496c92d48fa8be9682fb563574439da59e53eac6504'
HEADER = b'# t/T, theta [deg],L [N],L_std [N]'
N = 9999


def check(ok):
    if not ok:
        raise ValueError('input gate failed')


def motion(t, a):
    check(len(t) == N+1 and np.isfinite(a).all())
    check(np.max(abs(t-np.linspace(0, 1, N+1))) < 1e-12)
    hi, lo = a.max(), a.min()
    p = t[a == hi]
    q = (t[a == lo]+.5) % 1-.5
    top, bottom = (p.min()+p.max())/2, (q.min()+q.max())/2
    cut = a.argmax()
    check(np.all(np.diff(a[:cut+1]) >= 0) and np.all(np.diff(a[cut:]) <= 0))
    z = np.interp(0, a[:cut], t[:cut])
    xi = top-bottom
    amp = 32 if hi < 48 else 64
    x = .3 if xi < .4 else .5
    check(max(abs(hi-amp), abs(lo+amp)) < .1 and abs(xi-x) < .02)
    check(max(abs(top-z-x/2), abs(bottom-z+x/2)) < .02)
    # Central secants, measured in degrees per normalized period.
    v = (np.roll(a[:-1], -100)-np.roll(a[:-1], 100))*N/200
    out = dict(z=z, top=top, bottom=bottom, xi=xi, up_peak=top-z,
               low_peak=1+bottom-z, low=lo, high=hi, seam=a[-1]-a[0],
               flat=int(sum(np.diff(a) == 0)), top_width=np.ptp(p),
               bottom_width=np.ptp(q), dt_error=max(abs(np.diff(t)-1/N)))
    for label, center in [('up', z), ('down', z+.5)]:
        speed = np.median(v[abs(t[:-1]-center) < .02])
        ii = np.where(abs(v/speed-1) < .05)[0]
        out[label] = [speed, t[ii.min()], t[ii.max()], len(ii)/N]
    return str(amp)+('S' if x == .5 else 'A'), out


def read():
    check(hashlib.sha256(ZIP.read_bytes()).hexdigest() == SHA)
    records = {}
    with zipfile.ZipFile(ZIP) as archive:
        for name in archive.namelist():
            if name.startswith('__MACOSX/'):
                continue
            with archive.open(name) as f:
                check(f.readline().strip() == HEADER)
                t, a = np.asarray([row.split(b',', 2)[:2] for row in f], float).T
            key, meta = motion(t, a)
            check(key not in records)
            records[key] = (name, t, a, dict(meta, member=name))
    check(set(records) == {'32S', '32A', '64S', '64A'})
    return records


if __name__ == '__main__':
    import json
    print(json.dumps({k: v[-1] for k, v in read().items()}, indent=2))
