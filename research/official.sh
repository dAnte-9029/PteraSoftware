set -eu
source research/env.sh
export NUMBA_NUM_THREADS=8
# The host Python may otherwise load a libstdc++ too old for Mesa LLVM.
if ! python -c 'import ctypes; ctypes.CDLL("libOSMesa.so.8")' 2>/dev/null; then
    export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
fi
python -c 'import ctypes; ctypes.CDLL("libOSMesa.so.8")'
d=${1:-$(mktemp -d)}
echo "$d"
if [ ! -d "$d/validation" ]; then cp -r validation "$d/"; fi
cmp validation/validation_study.py "$d/validation/validation_study.py"
mv -f "$d/log" "$d/log.$(date +%s)" 2>/dev/null || true
/usr/bin/time -f 'wall_s %e peak_KiB %M' -o research/results/official.time taskset -c 0,2,4,6,8,10 python -ui "$d/validation/validation_study.py" > "$d/log" 2>&1 <<'PY'
np.savetxt('research/results/official.csv',np.c_[normalized_times,exp_lifts,final_flap_sim_lifts],delimiter=',',header='phase,exp_N,sim_N',comments='')
np.savetxt('research/results/official_native.csv',np.c_[times,sim_lifts],delimiter=',',header='t_s,L_N',comments='')
print("resolved",converged_prescribed_wake,converged_num_flaps,converged_panel_aspect_ratio,converged_num_chordwise_panels,converged_problem.delta_time,converged_problem.num_steps,converged_solver.steady_problems[-1].airplanes[0].wings[0].num_spanwise_panels)
PY
if grep -q Traceback "$d/log" || ! grep -q "resolved " "$d/log"; then tail -c 1500 "$d/log"; exit 1; fi
cp "$d"/validation/{draw.webp,lift_validation.pdf} research/results/
