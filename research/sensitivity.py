"""Use the selected mesh and dt for the Fig.19 speed discrepancy and tip truncation."""
from run import case, R, np
from analyze import x, stats, errors, save, refs

rows = []
for speed, trim in [(2.9, 0.005), (2.8, 0.005), (2.9, 0.002), (2.9, 0.008)]:
    _, raw = case(6, 6, 89, 2, "P", speed=speed, trim=trim)
    y = np.interp(x, raw[:, 0], -raw[:, 3])
    rows.append(dict(speed=speed, trim=trim, **stats(y), **errors(y, refs["upstream"])))
save("sensitivity", rows)
