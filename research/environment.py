from pathlib import Path
import importlib.metadata, platform, os, sys, json, subprocess
import numpy, scipy, mujoco, numba, pyvista, pterasoftware as ps, threadpoolctl
from pterasoftware._aerodynamics_functions import get_kernel_thread_ceiling

root = Path.cwd().resolve()
source = Path(ps.__file__).resolve().relative_to(root)
assert str(source) == "pterasoftware/__init__.py"
assert Path(sys.prefix).resolve() == root / ".venv-a0"
print(
    platform.freedesktop_os_release()["PRETTY_NAME"],
    platform.machine(),
    platform.release(),
)
print(platform.python_version(), platform.python_compiler())
print("PteraSoftware", importlib.metadata.version("PteraSoftware"), source)
print(
    next(
        r
        for r in Path("/proc/cpuinfo").read_text().splitlines()
        if r.startswith("model name")
    )
)
print(
    os.cpu_count(), "logical threads", Path("/proc/meminfo").read_text().splitlines()[0]
)
if __import__("shutil").which("nvidia-smi"):
    print(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], text=True
        )
    )
for (
    k
) in "DISPLAY NUMBA_NUM_THREADS MKL_NUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS MPLBACKEND PYVISTA_OFF_SCREEN VTK_DEFAULT_OPENGL_WINDOW MUJOCO_GL".split():
    print(k, os.getenv(k))
print("kernel thread ceiling", get_kernel_thread_ceiling())
for info in threadpoolctl.threadpool_info():
    print({k: v for k, v in info.items() if k != "filepath"})
