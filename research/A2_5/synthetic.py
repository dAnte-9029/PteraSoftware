import numpy as np, sys
from native import probe

a, b = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 0.4, 4))
x = np.stack([a, b, 0.13 * a * a + b * b], 2).reshape(-1, 3)
print(
    len(
        list(
            probe(
                dict(
                    ns=4, H=np.eye(len(x)), x=[x, x * 1.002], v=[x * 2, x * 3], dt=0.001
                ),
                "synthetic",
            )
        )
    )
)
