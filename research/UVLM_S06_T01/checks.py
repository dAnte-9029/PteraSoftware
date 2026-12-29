"""Analytic fixtures, independent quadrature and conditional forward operators."""
import json
import numpy as np
from scipy import signal
from compare import inverse, load, mapping, metrics, sample, weights


def rms(x):
    return np.sqrt(np.mean(x*x))


def operator(y, kind):
    # Periodic steady state. One hypothetical period = 10000 samples at 1 kHz.
    n = len(y)
    h = np.arange(n//2+1)
    omega = 2*np.pi*h/n
    if kind == 'gaussian':
        H = np.exp(-.5*(2*np.pi*h*.015)**2)
    else:
        sos = np.vstack([signal.butter(4, 35, fs=1000, output='sos'),
                         signal.cheby2(6, 20, 3.6, fs=1000, output='sos')])
        H = signal.sosfreqz(sos, worN=omega)[1]
        H *= signal.freqz(np.ones(30)/30, worN=omega)[1]
        if kind == 'two_pass':
            H = abs(H)**2
        elif kind == 'jitter':
            # Six coherent whole-cycle offsets, no independent point noise.
            H *= np.exp(2j*np.pi*h[:,None]*np.linspace(-.005,.005,6)).mean(axis=1)
    return np.fft.irfft(np.fft.rfft(y)*H, n=n)


def synthetic(n):
    t = np.arange(n)/n
    g = lambda x: x+.36*np.sin(2*np.pi*x)/(2*np.pi)
    a = lambda x: np.sin(2*np.pi*x)
    F = lambda x: a(x)**3+.25*a(x)
    u = g(t)
    up = np.cos(2*np.pi*u) >= 0
    w = np.empty_like(t)
    for flag in (True, False):
        s = t/2+(-.25 if flag else .25)
        i = up == flag
        w[i] = inverse(a(s), s, a(u[i]))
    good = np.isfinite(w)
    assert good.mean() > .999
    def interp(y):
        return np.interp(w[good] % 1, np.r_[t,1], np.r_[y,y[0]])
    out = {'C1': rms(F(u[good])-interp(F(t)))}
    B = lambda x: F(x)+.3*np.cos(2*np.pi*x)
    out['C2'] = rms(B(u[good])-interp(B(t)))
    out['C3'] = rms(F(g(t[good]-.01))-interp(F(t-.01)))
    for kind in ['gaussian','causal','two_pass','jitter'][:4 if n == 10000 else 1]:
        out['C4_'+kind] = rms(operator(F(u),kind)[good]-interp(operator(F(t),kind)))
    missing = np.isnan(inverse(a(t), t, 1.05*a(u)))
    assert np.array_equal(missing, abs(1.05*a(u)) > 1)
    out['C5_fraction'] = missing.mean()
    # Instantaneous derivative divided by 2 pi.
    out['C6'] = rms((np.cos(2*np.pi*u)*(1+.36*np.cos(2*np.pi*t)))[good]
                    -interp(np.cos(2*np.pi*t)))
    assert max(out['C1'],out['C2']) < 1e-5
    assert min(v for k,v in out.items() if k not in ('C1','C2')) > 50*max(out["C1"],out["C2"])
    return out


def audit():
    pair = load()
    m = mapping(pair)
    t, g, up, _, w = m
    base, (_, A, _, W, d, ok) = metrics(pair, m, full=True)
    # Integrate each contiguous island independently.
    runs = np.split(np.where(ok)[0], np.where(np.diff(np.where(ok)[0]) != 1)[0]+1)
    q = lambda y: sum(np.trapezoid(y[i], t[i]) for i in runs)
    assert not ok[0]
    err = max(abs(q(d*up)-base['inc']), abs(q(d*~up)-base['dec']),
              abs(np.sqrt(q(d*d)/q(np.ones_like(d)))-base['rms']))
    assert err < 1e-12
    mismatch = max(abs(sample(np.r_[pair[0][1],0],g[ok])-pair[1][1][ok]))
    assert mismatch < .11
    assert np.allclose(weights(np.array([0,.1,.4,.6]), np.array([1,0,1,1],bool)),
                       [.2,0,.1,.3])
    # Same instantaneous branch law on archived angles, unit amplitude.
    out = dict(quadrature_error=err, inverse_error_deg=mismatch)
    for kind in ('identity','causal','two_pass','jitter'):
        y = []
        for s, b, *_ in pair:
            x = np.interp(np.arange(10000)/10000, np.r_[s,1], np.r_[b,b[0]])/32
            raw = .8*x+.2*x**3
            z = raw if kind == 'identity' else operator(raw, kind)
            y.append(np.interp(s*10000, np.arange(10001), np.r_[z,z[0]]))
        diff = y[1]-sample(np.r_[y[0],0],g)
        out[kind] = [np.sqrt(q(diff**2)/w.sum()), q(diff*up), q(diff*~up)]
    return out


if __name__ == '__main__':
    print(json.dumps(dict(coarse=synthetic(5000), fine=synthetic(10000),
                          forward=audit()), indent=2))
