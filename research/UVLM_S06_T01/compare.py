"""Conditional diagnostics. Run from this directory."""
import hashlib
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
from inputs import N, ZIP, check, read


def load():
    for path, digest in [
        ('freeze.md', 'c3d0b44e4e6e3f0b6906c4f1dd3865382d221241798b4515d0b836062acbae78'),
        ('inputs.py', '8f12020bcd68b34d03fe08878fa35cd19ac2f5787af707d253b9fe25e4e43980'),
        ('motion.json', 'fac241048c19f4c8fa2338b5c5801f388ca147d1597439c702f78477173b6db8')]:
        check(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest)
    records = read()
    check(json.loads(Path('motion.json').read_text()) == {k:v[-1] for k,v in records.items()})
    pair = []
    with zipfile.ZipFile(ZIP) as archive:
        for key in ('32S', '32A'):
            name, t, a, meta = records[key]
            with archive.open(name) as f:
                L, sd = np.loadtxt(f, delimiter=',', usecols=(2, 3)).T
            check(len(L) == len(t) and np.isfinite([L, sd]).all() and min(sd) >= 0)
            pair.append((t[:-1], a[:-1], meta, L, sd))
    return pair


def sample(y, t):
    # y includes the redundant right endpoint
    return np.interp((t % 1)*N, np.arange(N+1), np.r_[y[:-1], y[0]])


def inverse(x, t, query, fraction=.5):
    values, start, count = np.unique(x, return_index=True, return_counts=True)
    if fraction is None:
        # Exact inverse of piecewise linear angle, mid-time on ties.
        if x[0] > x[-1]:
            return inverse(x[::-1], t[::-1], query, None)
        out = np.interp(query, x, t, left=np.nan, right=np.nan)
        j = np.minimum(np.searchsorted(values, query), len(values)-1)
        tied = values[j] == query
        k = j[tied]
        out[tied] = (t[start[k]]+t[start[k]+count[k]-1])/2
        return out
    mid = t[start]*(1-fraction)+t[start+count-1]*fraction
    return np.interp(query, values, mid, left=np.nan, right=np.nan)


def split(t, m):
    r = (t-m['bottom']) % 1
    return r < m['xi'], np.minimum.reduce([r, 1-r, abs(r-m['xi'])])


def weights(t, valid):
    edge = np.diff(np.r_[t, t[0]+1])*valid*np.roll(valid, -1)
    return (edge+np.roll(edge, 1))/2


def mapping(pair, offset=0, scale=1, fraction=.5, stride=1):
    (s, b, sm, *_), (t, a, am, *_) = pair
    t, a = t[::stride], a[::stride]
    up, da = split(t, am)
    su, _ = split(s, sm)
    g = np.full_like(t, np.nan)
    for direction in (True, False):
        j = np.where(su == direction)[0]
        r = (s[j]-sm['bottom']) % 1
        order = np.argsort(r)[::stride]
        i = up == direction
        g[i] = sm['bottom']+inverse(b[j][order], r[order], a[i]*scale+offset, fraction)
    valid = np.isfinite(g) & (a > am['low']) & (a < am['high'])
    g = np.nan_to_num(g)
    w = weights(t, valid)
    return t, g, up, np.minimum(da, split(g, sm)[1]), w


def metrics(pair, mapped, common=0, extra=0, full=False):
    (s, b, sm, S, ss), (_, a, am, A, sa) = pair
    t, g, up, dist, w = mapped
    u = (t-am['z']) % 1
    clock = sample(S, u+sm['z']+common)
    warped = sample(S, g+common)
    observed = sample(A, t+common+extra)
    raw, d = observed-clock, observed-warped
    T = w.sum()
    I = lambda y: np.sum(w*y)
    result = dict(time=T, rms=np.sqrt(I(d*d)/T), inc=I(d*up), dec=I(d*~up),
                  raw_rms=np.sqrt(np.mean(raw**2)))
    if not full:
        return list(result.values())
    env = sample(sa, t)+sample(ss, g)
    ok = w > 0

    def extremes(y, mask):
        idx = np.where(mask)[0]
        return [[y[i], u[i]] for i in (idx[y[idx].argmin()], idx[y[idx].argmax()])]

    result.update(clock_mean=raw.mean(), clock_extrema=extremes(raw, np.ones_like(ok)),
                  clock_supported=I(raw), warp=I(warped-clock), residual=I(d),
                  extremes=extremes(d, ok), envelope_rms=np.sqrt(I(env**2)/T),
                  anti_rms=np.sqrt(np.mean((S[:-1]+sample(S, s+.5))**2)),
                  S_rms=np.sqrt(np.mean(S[:-1]**2)),
                  spread_S_A=[np.percentile(x[:-1], [0,50,100]).tolist() for x in (ss,sa)],
                  seam_S_A=[[x[-1]-x[0] for x in p[3:]] for p in pair],
                  angle_fraction_A=np.ptp(a[ok])/np.ptp(a),
                  angle_fraction_S=np.ptp(a[ok])/np.ptp(b),
                  outside=int(sum((a > max(b)) | (a < min(b)))),
                  env_factor_peak=np.max(abs(d[ok])/env[ok]))
    for r in (.15, .075):
        inside = dist <= r
        result[str(r)] = dict(time_in=I(inside), E_in=I(d*d*inside), E_out=I(d*d*~inside))
    for key, mask in [('increase', up), ('decrease', ~up)]:
        dt = I(mask)
        result[key] = dict(time=dt, angle=[min(a[mask & ok]), max(a[mask & ok])],
                           extrema=extremes(d, mask & ok), bias=-I(mask*d)/dt,
                           env_factor=abs(I(mask*d))/I(mask*env))
    check(abs(I(raw)-I(warped-clock)-I(d)) < 1e-12)
    return result, (u, observed, clock, warped, d, ok)


def figure(data):
    u, A, S, W, D, ok = data
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="530">',
             '<rect width="100%" height="100%" fill="white"/>']
    def label(x,y,msg,color='#213549'):
        lines.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="sans-serif">{msg}</text>')
    label(40,26,'7677   /   32°     Conditional archive comparison     •     lift [N]')
    for row, traces in enumerate([[(A,'A','#00796b'),(S,'S clock','#914608'),
                                   (W,'S warped','#5442b5')], [(D,'A − S warped','#b33454')]]):
        y = 155+230*row
        limit = int(np.ceil(max(max(abs(v[ok])) for v,_,_ in traces)))
        for n in (-limit,0,limit):
            h = y-90*n/limit
            label(24,h+5,n)
            lines.append(f'<path d="M60 {h}h800" stroke="#cbd5df"/>')
        for j,(v,name,color) in enumerate(traces):
            label(70+j*180,y-100,name,color)
            path = ''
            prev = False
            for i in np.argsort(u)[::30]:
                if name in ('A','S clock') or ok[i]:
                    path += ('L' if prev else 'M')+f'{60+800*u[i]:.1f} {y-90*v[i]/limit:.1f}'
                    prev = True
                else:
                    prev = False
            lines.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
    for i in range(6):
        label(56+i*160,498,f'{i/5:.1f}')
    label(240,522,'u = t/T from increasing zero crossing')
    Path('comparison.svg').write_text('\n'.join(lines+['</svg>']))


if __name__ == '__main__':
    pair = load()
    base, data = metrics(pair, mapping(pair), full=True)
    figure(data)
    rows, params = [], []
    for off, gain in itertools.product([-.5,0,.5], [.99,1,1.01]):
        m = mapping(pair, off, gain)
        for c, e in itertools.product([-.01,0,.01], repeat=2):
            params.append([off,gain,c,e])
            rows.append(metrics(pair, m, c, e))
    base['min_inc_case'] = params[np.argmin(np.array(rows)[:,2])]
    base['common_only'] = [metrics(pair, mapping(pair), c) for c in (-.01,.01)]
    base['scan_min_max'] = [np.min(rows, axis=0).tolist(), np.max(rows, axis=0).tolist()]
    exact = mapping(pair, fraction=None)
    i = exact[-1] > 0
    base['exact'] = metrics(pair, exact)
    base['exact_angle_error'] = max(abs(sample(np.r_[pair[0][1],0],exact[1][i])-pair[1][1][i]))
    check(base['exact_angle_error'] < 1e-9)
    base['first_last_halfgrid'] = [metrics(pair, mapping(pair, fraction=f, stride=k))
                                   for f,k in [(0,1),(1,1),(.5,2)]]
    print(json.dumps(base, indent=2))
