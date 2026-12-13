#!/usr/bin/env bash
# Generate the local-feedback factorial, fit bounded batches, archive, then prune geometry.
# Usage: bash h1.sh [--generate-only | --analysis-only]
# Direct local Python execution; no external launcher required.
# Full factorial estimates interactions between competition, necromass, and cost. Four matched resampled sets are a screening budget, not a
# claim of full robustness; assess main effects and interactions in the paper.
set -euo pipefail

ROOT="${TUSSOCK_ROOT:-/home/ubuntu/Stochastic-Tussock-Model}"
ROOT="$(cd "$ROOT" && pwd)"
cd "$ROOT"
FULL_CONFIGS="$ROOT/parameterization_configs/h1_full_configs"
PARAM_SCRIPT="$ROOT/scripts/parameterization.py"
ANALYSIS="$ROOT/scripts/compare_hypotheses_incremental.py"
ARCHIVE="$ROOT/h1-incremental"
PYTHON_BIN="$(command -v "${PYTHON_BIN:-python}" || command -v python3)"
export PYTHON_BIN
ANALYSIS_WORKERS="${H1_ANALYSIS_WORKERS:-16}"
TOP_N="${H1_TOP_N:-8}"
CHUNK_SETS="${H1_CHUNK_SETS:-100}"
MAX_DISK_PCT="${H1_MAX_DISK_PCT:-85}"
PLOT_EVERY="${H1_PLOT_EVERY_BATCHES:-1}"
MAX_BATCHES="${H1_MAX_BATCHES:-0}" # 0 = entire remaining sweep
mkdir -p "$ROOT/h1_run_logs"
exec 9>>"$ROOT/h1_run_logs/.launcher.lock"
flock -n 9 || { echo 'Another H1 launcher is running. Check active processes before restarting.' >&2; exit 1; }
MODE="${1:-run}"
if [[ $# -gt 1 || ! "$MODE" =~ ^(run|--generate-only|--analysis-only)$ ]]; then
    echo "Usage: bash $0 [--generate-only | --analysis-only]" >&2
    exit 2
fi

if [[ "$MODE" != --analysis-only ]]; then
    "$PYTHON_BIN" - "$FULL_CONFIGS" <<'PYGEN'
import configparser, csv, itertools, sys, re
from pathlib import Path
dest = Path(sys.argv[1])
forms = ('none','linear','quadratic','logarithmic')
costs = ('none','immediate','cumulative','age_dependent')
template = r"""[Tussock Model]
nsims = 48
nthreads = 80
nyears = 200
# Final simulations always save yearly trajectories.
write_yearly_during_optimization = false

[Paths]
output_dir = h1/placeholder
subdir = resampled_fits_1
training_csv = ./input_data/tussock_density_tussock_diam.csv
# Curasi et al. (2023), doi:10.1111/nph.18751; archive doi:10.5281/zenodo.6896732.
tiller_count_diameter_csv = ./input_data/eriophorum_tiller_count_diameter.csv

[Resampling]
n_sets = 4
train_percent = 25
sample_with_replacement = true
random_seed = 123

[Optimization]
max_evals = 200
n_init = 5
tol_f = 1e-3
tol_x = 1e-3
cma_sigma = 0.5
cma_popsize = 12
cma_patience = 20

[ParameterActivation]
optimize_leaf_offset = true
# Inactive effects and their unused radii are automatically omitted from fitting.
optimize_reproduction_cost = true
optimize_competition_radius_cm = true
optimize_necromass_radius_cm = true
optimize_k_competition_survival = true
optimize_k_competition_reproduction = true
optimize_beta_necromass_survival = true
optimize_beta_necromass_reproduction = true

[ParameterConstraints]
# Exploratory bounds, not literature-estimated priors. leaf_offset is in mm2.
leaf_offset = -300,600
reproduction_cost = 0.0,1.5
competition_radius_cm = 0.5,5.0
necromass_radius_cm = 0.5,5.0
k_competition_survival = 0,8
k_competition_reproduction = 0,8
beta_necromass_survival = -8,8
beta_necromass_reproduction = -8,8

[Mechanisms]
# Curasi et al. (2023), doi:10.1111/nph.18751; archive doi:10.5281/zenodo.6896732.
# Fetcher & Shaver (1982), doi:10.1111/j.1600-0587.1982.tb01034.x.
# Local feedbacks are exploratory hypotheses, not fitted relationships from these papers.
# Competition reference = 11 neighbors at 2 cm * median leaf area (mm2 / 100 = cm2) / pi*2^2.
# Approximate scaling/centering convention, not observed local density.
competition_reference_leaf_area_density = 2.7162497594967397
# Reference areal root necromass density (g/cm2), rounded from Alaskan harvests.
necromass_reference_g_cm2 = 1.5
# Gallois et al. (2025), doi:10.1111/gcb.70153; data doi:10.5281/zenodo.15024475.
# Fixed ratio of mean P3 to P2 root dry mass per soil volume (5 paired Toolik
# graminoid plots). Seasonal production proxy, not a measured turnover rate.
# No new optimized parameter. Change only in a separate sensitivity sweep.
root_seasonal_multiplier = 2.4621363636089337
demographic_model = local_feedback_v3
competition_survival_form = none
competition_reproduction_form = none
necromass_survival_form = none
necromass_reproduction_form = none
# Fetcher (1983), doi:10.2307/2259734. Cost multipliers are hypotheses.
reproduction_cost_form = none

[Constraints]
constraint_year = 25
alive_overflow_threshold = 1000
overgrown_radius_threshold = 2.5
hard_fail_on_overflow = false
require_survive_to_end_for_fit = false
diameter_sd_weight = 0.0
extinct_frac_weight = 5.0
early_extinction_weight = 5.0
overflow_frac_weight = 5.0
tiller_count_diameter_weight = 1.0
# One-sided qualitative spatial constraints; 0 disables each term.
spatial_reproduction_weight = 1.0
spatial_mortality_weight = 1.0

[Plotting]
# 0 disables optimization frames and fitting GIF; positive N plots every N evaluations.
plot_every = 0
plot_kde = false
print_fail_breakdown = false
"""
files, manifest = {}, []
for cs,cr,ms,mr,rc in itertools.product(forms,forms,forms,forms,costs):
    name = f'CS_{cs}_CR_{cr}_MS_{ms}_MR_{mr}_RC_{rc}'
    changes = {'output_dir':f'h1/{name}', 'competition_survival_form':cs,
               'competition_reproduction_form':cr,'necromass_survival_form':ms,
               'necromass_reproduction_form':mr,'reproduction_cost_form':rc}
    text = template
    for k,v in changes.items():
        text,n = re.subn(r'^'+re.escape(k)+r'\s*=.*$',f'{k} = {v}',text,flags=re.M)
        assert n == 1, k
    cfg = configparser.ConfigParser(); cfg.read_string(text)
    files[name] = text
    manifest.append([name,cs,cr,ms,mr,rc,4,48,123,changes['output_dir']])
assert len(files)==1024 and sum(r[6] for r in manifest)==4096
# Manifest mirrors execution priority: null, then 5, 4, 3, 2, 1 active processes.
def manifest_priority(row):
    active = sum(v != 'none' for v in row[1:6])
    return (0 if active == 0 else 6-active, row[0])
manifest.sort(key=manifest_priority)
dest.mkdir(parents=True,exist_ok=True)
extras = {p.stem for p in dest.glob('*.ini')} - files.keys()
if extras: raise SystemExit(f'Unexpected configs: {sorted(extras)[:10]}')
for name,text in files.items():
    path=dest/f'{name}.ini'
    if path.exists():
        # Permit comment/whitespace differences from local edits, but never
        # silently replace a config with different parameter values.
        current = configparser.ConfigParser(interpolation=None)
        wanted = configparser.ConfigParser(interpolation=None)
        current.read_string(path.read_text())
        wanted.read_string(text)
        if current != wanted:
            raise SystemExit(f'Existing config values differ: {path}. Reconcile the launcher template with the existing sweep; no configs overwritten.')
for name,text in files.items():
    path = dest/f'{name}.ini'
    if not path.exists(): path.write_text(text)
with (dest/'manifest.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['question','competition_survival','competition_reproduction','necromass_survival','necromass_reproduction','reproduction_cost','n_sets','nsims','random_seed','output_dir']);w.writerows(manifest)
print(f'Generated {len(files):,} local-feedback architectures and {sum(r[6] for r in manifest):,} fitted sets')
PYGEN
fi

if [[ "$MODE" == --generate-only ]]; then
    exit 0
fi

# Local analysis has its own fixed parameter schema and separate archive.
[[ -f "$ANALYSIS" ]] || { echo "Missing analysis script: $ANALYSIS" >&2; exit 1; }
[[ -f "$ROOT/scripts/compare_hypotheses.py" ]] || { echo 'Missing base comparison script.' >&2; exit 1; }
for value in "$ANALYSIS_WORKERS" "$CHUNK_SETS" "$MAX_DISK_PCT"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid positive numeric setting' >&2; exit 2; }
done
for value in "$TOP_N" "$PLOT_EVERY" "$MAX_BATCHES"; do
    [[ "$value" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'Invalid nonnegative numeric setting' >&2; exit 2; }
done
(( CHUNK_SETS >= 4 && CHUNK_SETS % 4 == 0 && MAX_DISK_PCT <= 95 )) || { echo 'Chunk size must be a multiple of four; disk cutoff must be <=95%.' >&2; exit 2; }
mkdir -p "$ROOT/h1" "$ARCHIVE"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ANALYSIS_CMD=("$PYTHON_BIN" -u "$ANALYSIS" --h-dir "$ROOT/h1" --out-dir "$ARCHIVE"
    --input-data "$ROOT/input_data" --workers "$ANALYSIS_WORKERS"
    --sets-per-chunk "$CHUNK_SETS" --sets-per-question 4
    --top-n "$TOP_N" --packing-sims-per-set 1 --packing-failed-sims-per-set 1
    --packing-years 10 25 50 100 200 --settle-seconds 0)
# No live writer during collection: all fit processes have exited.
# Do not run a separate fitting process or collector on the same local tree.
if [[ "$MODE" == --analysis-only ]]; then
    "${ANALYSIS_CMD[@]}" --flush --delete-raw
    exit 0
fi
[[ -x "$ROOT/model/tussock_model" ]] || { echo "Build model/tussock_model first" >&2; exit 1; }
[[ -f "$PARAM_SCRIPT" ]] || { echo "Missing parameterization script: $PARAM_SCRIPT" >&2; exit 1; }
# Budget simulator threads across concurrent Python fits. The released
# parameterization.py reads nthreads from its INI, not an environment variable.
DETECTED_CPUS="$("$PYTHON_BIN" -c 'import os; print(len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1))')"
TOTAL_CPUS="${TUSSOCK_TOTAL_CPUS:-$DETECTED_CPUS}"
MIN_CPUS="${TUSSOCK_MIN_CPUS_PER_JOB:-10}"
MAX_WORKERS="${TUSSOCK_MAX_WORKERS:-1024}"
for value in "$TOTAL_CPUS" "$MIN_CPUS" "$MAX_WORKERS"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo 'CPU and worker limits must be positive integers.' >&2; exit 1; }
done
(( TOTAL_CPUS <= DETECTED_CPUS )) || TOTAL_CPUS="$DETECTED_CPUS"
JOBS=$(( TOTAL_CPUS / MIN_CPUS ))
(( JOBS >= 1 )) || JOBS=1
(( JOBS <= MAX_WORKERS )) || JOBS="$MAX_WORKERS"
(( JOBS <= 1024 )) || JOBS=1024
THREADS=$(( TOTAL_CPUS / JOBS ))
(( THREADS <= 48 )) || THREADS=48
mkdir -p "$ROOT/h1_run_logs"
LOG_DIR="$(mktemp -d "$ROOT/h1_run_logs/run.XXXXXXXX")"
mkdir -p "$LOG_DIR/configs"
export PARAM_SCRIPT LOG_DIR THREADS PYTHON_BIN
run_one_config() {
    local cfg="$1" name runtime_cfg rc
    name="$(basename "$cfg" .ini)"
    runtime_cfg="$LOG_DIR/configs/$name.ini"
    # Keep generated configs unchanged; retain the exact runtime copy.
    if ! sed -E "s/^[[:space:]]*nthreads[[:space:]]*=.*/nthreads = $THREADS/" "$cfg" > "$runtime_cfg"; then
        echo "FAILED $name: cannot write runtime config" >&2
        return 1
    fi
    printf 'Starting %s (%s threads)\n' "$name" "$THREADS"
    if env PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        "$PYTHON_BIN" "$PARAM_SCRIPT" --config "$runtime_cfg" > "$LOG_DIR/$name.log" 2>&1; then
        printf 'COMPLETE\n' > "$LOG_DIR/$name.status"
        printf 'Completed %s\n' "$name"
    else
        rc=$?
        printf 'FAILED %s\n' "$rc" > "$LOG_DIR/$name.status"
        printf 'FAILED %s (exit %s); see %s\n' "$name" "$rc" "$LOG_DIR/$name.log" >&2
        return 1
    fi
}
export -f run_one_config
echo "Starting H1 competition/necromass sweep: 1,024 architectures, 4,096 fitted sets."
echo "CPU budget: $TOTAL_CPUS; concurrent fits: $JOBS; threads per fit: $THREADS"
echo "Batch: $CHUNK_SETS sets; disk cutoff: ${MAX_DISK_PCT}%; fit logs: $LOG_DIR"
# A synchronous barrier bounds raw geometry on disk to a single batch of fits.
# Python supervises the process group and checks both disk space and archive commits.
"$PYTHON_BIN" - "$ROOT" "$FULL_CONFIGS" "$ARCHIVE" "$JOBS" "$CHUNK_SETS" "$MAX_DISK_PCT" "$PLOT_EVERY" "$MAX_BATCHES" "${ANALYSIS_CMD[@]}" <<'PY_BATCH'
import csv
import configparser
import json
import os
import shutil
import signal
import subprocess
import sys
from collections import Counter
from pathlib import Path

root, configs, archive = map(Path, sys.argv[1:4])
jobs, chunk_sets, cutoff, plot_every, max_batches = map(int, sys.argv[4:9])
analysis = sys.argv[9:]
hdir = root / 'h1'
def active_count(p):
    # Cost names may contain an underscore (age_dependent); index 9 is
    # still its first token and is sufficient to distinguish it from none.
    return sum(p.stem.split('_')[i] != 'none' for i in (1,3,5,7,9))

def complexity(p):
    active = active_count(p)
    return (0 if active == 0 else 6-active, p.stem)

def prioritized_batches(remaining, batch_size):
    # Complete each tier before starting the next, including the null.
    for active in (0,5,4,3,2,1):
        tier = [p for p in remaining if active_count(p) == active]
        for i in range(0,len(tier),batch_size):
            yield tier[i:i+batch_size]

paths = sorted(configs.glob('*.ini'), key=complexity)
expected = {p.stem for p in paths}
if len(paths) != 1024:
    raise SystemExit(f'Expected 1024 configs, found {len(paths)}')

def stop_signal(signum, frame):
    raise KeyboardInterrupt
signal.signal(signal.SIGTERM, stop_signal)

def usage():
    vals = []
    for p in (root, hdir, archive):
        d = shutil.disk_usage(p)
        vals.append((100*d.used/max(1,d.used+d.free), str(p)))
    return max(vals)

def guard():
    pct, path = usage()
    if pct >= cutoff:
        raise RuntimeError(f'Disk cutoff: {pct:.1f}% used at {path} (limit {cutoff}%). No new fits launched.')

def committed():
    p = archive / 'archive_manifest.csv'
    if not p.exists():
        return set()
    counts = Counter()
    seen = set()
    with p.open(newline='') as f:
        for r in csv.DictReader(f):
            q, key = r['question'], r['set_key']
            if q not in expected or key in seen:
                raise RuntimeError(f'Unexpected or duplicate archived set: {key}')
            seen.add(key)
            marker = Path(r['set_dir']) / 'final_population_results.csv'
            if not marker.resolve().is_relative_to(hdir.resolve()) or not marker.is_file():
                raise RuntimeError(f'Archived source missing: {marker}')
            st = marker.stat()
            if [st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev] != json.loads(r['marker_stamp']):
                raise RuntimeError(f'Archived source changed: {marker}; refusing to refit or mix runs')
            counts[q] += 1
    if any(n != 4 for n in counts.values()):
        raise RuntimeError('Archive contains an incomplete architecture; inspect archive_manifest.csv')
    return set(counts)

def validate_existing_versions():
    for snapshot in hdir.glob('*/resampled_fits*/*/set_*/config_snapshot.ini'):
        old = configparser.ConfigParser(interpolation=None)
        new = configparser.ConfigParser(interpolation=None)
        old.read(snapshot)
        new.read(configs / (snapshot.relative_to(hdir).parts[0] + '.ini'))
        for key in ('demographic_model', 'root_seasonal_multiplier'):
            if old.get('Mechanisms',key,fallback=None) != new.get('Mechanisms',key,fallback=None):
                raise RuntimeError(f'Incompatible existing run: {snapshot}. Move old h1 and archive aside before continuing.')

def collect(plots=False):
    cmd = analysis + ['--flush', '--delete-raw']
    if not plots:
        cmd += ['--skip-plots']
    subprocess.run(cmd, check=True)
    return committed()

def existing():
    return {p.name for p in hdir.iterdir() if p.is_dir()}

def kill_group(p):
    # xargs and its fit workers share a separate process group.
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    # A child could remain after xargs exits, so kill any surviving group.
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()

def fit_batch(batch):
    guard()
    cmd = ['xargs', '-0', '-r', '-n', '1', '-P', str(jobs),
           'bash', '-c', 'run_one_config "$1"', '_']
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, start_new_session=True)
    try:
        p.stdin.write(b''.join(os.fsencode(str(x))+b'\0' for x in batch))
        p.stdin.close()
        while True:
            try:
                rc = p.wait(timeout=5)
                return rc
            except subprocess.TimeoutExpired:
                pct, path = usage()
                if pct >= cutoff:
                    print(f'DISK GUARD: {pct:.1f}% used at {path}; stopping active fits.', flush=True, file=sys.stderr)
                    kill_group(p)
                    return 99
    except BaseException:
        kill_group(p)
        raise

# Recover any journal / finished but unarchived fits from a previous invocation.
# An incomplete or legacy 16-set architecture is never overwritten automatically.
unknown = existing() - expected
if unknown:
    raise SystemExit(f'Unexpected local-feedback directories: {sorted(unknown)[:10]}. Move aside before starting.')
validate_existing_versions()
done = collect() if existing() or (archive/'archive_manifest.csv').exists() or (archive/'.pending.json').exists() else set()
blocked = existing() - done
if blocked:
    raise SystemExit(f'{len(blocked)} existing architectures not safely archived: {sorted(blocked)[:10]}. Inspect logs; move incomplete architecture directories OUT of h1 before retrying. No files overwritten.')
remaining = [p for p in paths if p.stem not in done]
batch_size = chunk_sets//4
print(f'Resuming with {len(done)} committed architectures; {len(remaining)} remaining.', flush=True)
counts = Counter(active_count(p) for p in remaining)
print('Remaining by priority: ' + ', '.join(f'{n} active: {counts[n]}' for n in (0,5,4,3,2,1)), flush=True)
for number, batch in enumerate(prioritized_batches(remaining,batch_size),1):
    print(f'Batch {number}: {active_count(batch[0])} active processes; {len(batch)} architectures, {len(batch)*4} sets; {usage()[0]:.1f}% disk used.', flush=True)
    rc = fit_batch(batch)
    # Even after a fit failure or disk cutoff, salvage only complete architectures.
    done = collect(plots=bool(plot_every and number%plot_every==0))
    missing = {p.stem for p in batch} - done
    if rc or missing:
        raise SystemExit(f'Batch stopped: fit exit={rc}; {len(missing)} architectures not committed: {sorted(missing)[:10]}. Raw files for failed sets retained; no further fits started.')
    guard()
    print(f'Committed {len(done)}/{len(paths)} architectures ({len(done)*4} sets); {usage()[0]:.1f}% disk used.', flush=True)
    if max_batches and number >= max_batches:
        break
if done:
    subprocess.run(analysis+['--plots-only'],check=True)
print(f'Results: {archive} ({len(done)*4} fitted sets archived)',flush=True)
PY_BATCH
