#!/usr/bin/env bash
# Generate the new H1 full factorial, run local fits, then compare hypotheses.
# Usage: bash run_h1_full_sweep.sh [--generate-only | --analysis-only]
# Direct local Python execution; no external launcher required.
# Full factorial avoids assuming that success without crowding predicts success
# with crowding. Four matched resampled sets are a screening budget, not a
# claim of full robustness; assess main effects and interactions in the paper.
set -euo pipefail

ROOT="${TUSSOCK_ROOT:-/home/ubuntu/Stochastic-Tussock-Model}"
ROOT="$(cd "$ROOT" && pwd)"
cd "$ROOT"
H1_CONFIGS="$ROOT/parameterization_configs/h1_configs"
FULL_CONFIGS="$ROOT/parameterization_configs/h1_full_configs"
PARAM_SCRIPT="$ROOT/scripts/parameterization.py"
ANALYSIS="$ROOT/scripts/compare_hypotheses.py"
PYTHON_BIN="$(command -v "${PYTHON_BIN:-python}" || command -v python3)"
export PYTHON_BIN
ANALYSIS_WORKERS="${H1_ANALYSIS_WORKERS:-16}"
TOP_N="${H1_TOP_N:-8}"
MODE="${1:-run}"
if [[ $# -gt 1 || ! "$MODE" =~ ^(run|--generate-only|--analysis-only)$ ]]; then
    echo "Usage: bash $0 [--generate-only | --analysis-only]" >&2
    exit 2
fi

if [[ "$MODE" != --analysis-only ]]; then
    "$PYTHON_BIN" - "$H1_CONFIGS" "$FULL_CONFIGS" <<'PY'
import configparser
import csv
import itertools
import re
import sys
from pathlib import Path

source, dest = map(Path, sys.argv[1:])
radial = ('none', 'linear', 'logarithmic', 'exponential',
          'full_quadratic', 'centered_gaussian', 'radial_hinge')
costs = ('none', 'immediate', 'cumulative', 'age_dependent')
crowd = ('none', 'linear', 'quadratic', 'hinge', 'hill')
expected = set(itertools.product(radial, radial, costs))

def parse(text):
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read_string(text)
    return cfg

def update_ini(text, changes, comments):
    # Edit existing options in their own sections; preserve original comments.
    lines = text.splitlines()
    sections = {}
    for i, line in enumerate(lines):
        m = re.fullmatch(r'\s*\[([^]]+)\]\s*', line)
        if m:
            sections[m.group(1)] = i
    for section in sorted(changes, key=lambda s: sections[s], reverse=True):
        start = sections[section] + 1
        end = next((i for i in range(start, len(lines))
                    if re.fullmatch(r'\s*\[([^]]+)\]\s*', lines[i])), len(lines))
        pending = dict(changes[section])
        for i in range(start, end):
            m = re.match(r'^\s*([A-Za-z0-9_]+)\s*=', lines[i])
            if m and m.group(1).lower() in pending:
                key = m.group(1).lower()
                lines[i] = f'{key} = {pending.pop(key)}'
        # Insert before trailing blank lines to retain section spacing.
        at = end
        while at > start and not lines[at-1].strip():
            at -= 1
        additions = [f'{k} = {v}' for k, v in pending.items()]
        additions += [c for c in comments.get(section, []) if c not in lines[start:end]]
        lines[at:at] = additions
    return '\n'.join(lines) + '\n'

backbones = {}
for path in sorted(source.glob('*.ini')):
    text = path.read_text()
    cfg = parse(text)
    m = cfg['Mechanisms']
    key = (m['spatial_survival_form'], m['spatial_reproduction_form'],
           m.get('reproduction_cost_form', 'none'))
    if key not in expected or key in backbones:
        raise SystemExit(f'Unexpected or duplicate H1 architecture: {path}: {key}')
    if m.getboolean('use_crowding_survival', fallback=False) or m.getboolean('use_crowding_reproduction', fallback=False):
        raise SystemExit(f'H1 template already has crowding enabled: {path}')
    if cfg.getint('Resampling', 'random_seed') != 123:
        raise SystemExit(f'Expected common H1 seed 123: {path}')
    # H1 was rerun with weight 1, not the original weight 5.
    if cfg.getfloat('Constraints', 'tiller_count_diameter_weight') != 1.0:
        raise SystemExit(f'Expected current H1 tiller_count_diameter_weight=1.0: {path}')
    backbones[key] = (path, text, cfg)
# If old configs were deleted, reconstruct them from the original release.
# This embedded baseline is the released H1 INI with the later weight=1 change.
# No old config directory, ZIP file, or network access is required.
if not backbones:
    print(f'No old INIs in {source}; using embedded H1 release baseline.')
    template = r"""[Tussock Model]
nsims = 48
nthreads = 80
nyears = 200
# Final simulations always save yearly trajectories.
write_yearly_during_optimization = false

[Paths]
output_dir = h1/S_centered_gaussian_R_centered_gaussian
subdir = resampled_fits_1
training_csv = ./input_data/tussock_density_tussock_diam.csv
tiller_count_diameter_csv = ./input_data/eriophorum_tiller_count_diameter.csv

[Resampling]
n_sets = 16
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
optimize_reproduction_cost = false
# Forms determine which parameters are active.
optimize_leaf_offset = true
optimize_beta_survival = true
optimize_h_survival = true
optimize_beta_reproduction = true
optimize_h_reproduction = true
optimize_k_crowd_survival = false
optimize_k_crowd_reproduction = false

[ParameterConstraints]
# Exploratory bound, not estimated from the cited study.
reproduction_cost = 0.0,1.5
# beta is sign-free. Bounds are numerical search guards.
beta_survival = -8,8
h_survival = 0.1,100
beta_reproduction = -8,8
h_reproduction = 0.25,100
k_crowd_survival = 0,10
k_crowd_reproduction = 0,10
leaf_offset = -300,600

[Mechanisms]
# Fetcher, N. (1983). Optimal life-history characteristics and vegetative demography in Eriophorum vaginatum. Journal of Ecology 71(2):561-570. DOI: 10.2307/2259734.
# Estimated survival costs of daughter production increased with age; the causal mechanism was not established. These alternative survival multipliers are hypotheses, not empirically fitted cost functions.
# Immediate: exp(-c * previous_year_daughters); cumulative: exp(-c * lifetime_daughters).
# Age-dependent: exp(-c * previous_year_daughters * age / 4).
reproduction_cost_form = none
spatial_survival_form = centered_gaussian
spatial_reproduction_form = centered_gaussian
use_crowding_survival = false
use_crowding_reproduction = false
crowding_radius_cm = 2.0

[Constraints]
constraint_year = 25
alive_overflow_threshold = 1000
overgrown_radius_threshold = 2.5
hard_fail_on_overflow = false
require_survive_to_end_for_fit = false
diameter_sd_weight = 1.0
extinct_frac_weight = 5.0
early_extinction_weight = 5.0
overflow_frac_weight = 5.0
tiller_count_diameter_weight = 1.0
# One-sided qualitative spatial constraints; 0 disables each term.
spatial_reproduction_weight = 2.0
spatial_mortality_weight = 2.0

[Plotting]
# 0 disables optimization frames and fitting GIF; positive N plots every N evaluations.
plot_every = 0
plot_kde = false
print_fail_breakdown = false
"""
    for s, r, rc in sorted(expected):
        name = f'S_{s}_R_{r}' + (f'_RC_{rc}' if rc != 'none' else '')
        activation = {'optimize_reproduction_cost': str(rc != 'none').lower()}
        bounds = {}
        for process, form in [('survival', s), ('reproduction', r)]:
            if form == 'full_quadratic':
                activation[f'optimize_beta2_{process}'] = 'true'
                bounds[f'beta2_{process}'] = '-0.2,0.2'
        text = update_ini(template, {
            'Paths': {'output_dir': f'h1/{name}'},
            'ParameterActivation': activation,
            'ParameterConstraints': bounds,
            'Mechanisms': {'spatial_survival_form': s,
                           'spatial_reproduction_form': r,
                           'reproduction_cost_form': rc},
        }, {})
        backbones[(s,r,rc)] = (Path(name + '.ini'), text, parse(text))
if set(backbones) != expected:
    raise SystemExit(f'Expected 196 distinct H1 architectures, found {len(backbones)} in {source}. If this is a partial old directory, move it aside to use the embedded baseline. Missing examples: {sorted(expected-set(backbones))[:5]}')

files = {}
manifest = []
for (s, r, rc), (path, text, base) in sorted(backbones.items()):
    backbone = f'S_{s}_R_{r}' + (f'_RC_{rc}' if rc != 'none' else '')
    for cs, cr in itertools.product(crowd, repeat=2):
        name = f'{backbone}_CS_{cs}_CR_{cr}'
        if name in files:
            raise SystemExit(f'Duplicate H1 name: {name}')
        activation = {}
        bounds = {}
        for process, form in [('survival', cs), ('reproduction', cr)]:
            activation.update({
                f'optimize_k_crowd_{process}': str(form != 'none').lower(),
                f'optimize_crowd_threshold_{process}': str(form == 'hinge').lower(),
                f'optimize_crowd_half_{process}': str(form == 'hill').lower(),
                f'optimize_crowd_hill_{process}': str(form == 'hill').lower(),
            })
            bounds.update({
                f'k_crowd_{process}': '0,20' if process == 'reproduction' and form == 'hinge' else '0,10',
                f'crowd_threshold_{process}': '0,100',
                f'crowd_half_{process}': '0.25,100',
                f'crowd_hill_{process}': '0.25,8',
            })
        changes = {
            'Paths': {'output_dir': f'h1/{name}'},
            'Resampling': {'n_sets': '4'},
            'ParameterActivation': activation,
            'ParameterConstraints': bounds,
            'Mechanisms': {
                'use_crowding_survival': str(cs != 'none').lower(),
                'use_crowding_reproduction': str(cr != 'none').lower(),
                'crowding_survival_form': cs,
                'crowding_reproduction_form': cr,
            },
        }
        comments = {
            'Paths': [
                '# Curasi et al. (2023), doi:10.1111/nph.18751; data doi:10.5281/zenodo.6896732.',
                '# Tiller-count/diameter reference: Curasi harvest data; training_csv provenance is not inferred from its filename.',
            ],
            'Mechanisms': [
                '# Crowding effects are centered at 11 living neighbors at 2 cm in the current model.',
                '''# Crowding functional forms and bounds are exploratory hypotheses, not empirically fitted functions.''',
                '# Full factorial: do not assume radial regulation, reproductive costs, and crowding act independently.',
                '# Retain no-crowding controls; use matched resampling/seeds to examine main effects and interactions.',
                '# Four resampled sets per architecture are for initial screening; assess robustness separately.',
            ],
        }
        if '10.2307/2259734' not in text:
            comments['Mechanisms'].append('# Fetcher (1983), Optimal life-history characteristics and vegetative demography in Eriophorum vaginatum, doi:10.2307/2259734. Reproductive-cost functions are hypotheses motivated by this study.')
        new_text = update_ini(text, changes, comments)
        new = parse(new_text)
        # Ensure the generator has not altered any unrelated setting.
        for section in base.sections():
            for k, v in base.items(section):
                if k not in changes.get(section, {}) and new.get(section, k) != v:
                    raise SystemExit(f'Unintended setting change: {name}: {section}/{k}')
        for section, opts in changes.items():
            for k, v in opts.items():
                if new.get(section, k) != v:
                    raise SystemExit(f'Failed to set {name}: {section}/{k}')
        files[name] = new_text
        manifest.append([name, path.name, s, r, rc, cs, cr, 4,
                         new.getint('Tussock Model', 'nsims'), new.getint('Resampling', 'random_seed'), new['Paths']['output_dir']])

assert len(files) == 4900
assert sum(row[7] for row in manifest) == 19600
# A dedicated config directory prevents accidental inclusion of old H1 configs.
dest.mkdir(parents=True, exist_ok=True)
extras = {p.stem for p in dest.glob('*.ini')} - files.keys()
if extras:
    raise SystemExit(f'Unexpected INI files in {dest}: {sorted(extras)[:10]}. Move them before launching.')
for name, text in files.items():
    path = dest / f'{name}.ini'
    if path.exists() and path.read_text() != text:
        raise SystemExit(f'Existing config differs: {path}. Move the old config directory before regenerating.')
for name, text in files.items():
    (dest / f'{name}.ini').write_text(text)
with (dest / 'manifest.csv').open('w', newline='') as handle:
    w = csv.writer(handle)
    w.writerow(['question', 'h1_template', 'radial_survival', 'radial_reproduction',
                'reproduction_cost', 'crowding_survival', 'crowding_reproduction',
                'n_sets', 'nsims', 'random_seed', 'output_dir'])
    w.writerows(manifest)
print(f'Generated {len(files):,} H1 configs and {sum(r[7] for r in manifest):,} fitted sets in {dest}')
PY
fi

if [[ "$MODE" == --generate-only ]]; then
    exit 0
fi

# Use the existing analysis script and its supported CLI, without changing it.
[[ -f "$ANALYSIS" ]] || { echo "Missing analysis script: $ANALYSIS" >&2; exit 1; }
[[ "$ANALYSIS_WORKERS" =~ ^[1-9][0-9]*$ && "$TOP_N" =~ ^[0-9]+$ ]] || { echo 'Invalid analysis worker/plot count' >&2; exit 1; }
HELP="$("$PYTHON_BIN" "$ANALYSIS" --help)"
for flag in --h-dir --input-data --workers --top-n --packing-sims-per-set --packing-failed-sims-per-set --packing-years --skip-large-compiled-csvs; do
    [[ "$HELP" == *"$flag"* ]] || { echo "Analysis script does not advertise $flag" >&2; exit 1; }
done

# All architecture tables are retained; detailed plots are limited to TOP_N.
# Packing ON: one survivor and one failed simulation per set, where available.
# The analyzer also includes each sampled simulation's actual terminal year.
ANALYSIS_CMD=("$PYTHON_BIN" "$ANALYSIS" --h-dir "$ROOT/h1"
    --input-data "$ROOT/input_data" --workers "$ANALYSIS_WORKERS"
    --top-n "$TOP_N" --packing-sims-per-set 1
    --packing-failed-sims-per-set 1 --packing-years 10 25 50 100 200
    --skip-large-compiled-csvs)
# Execute parameterization.py directly, with a bounded local Bash worker pool.
if [[ "$MODE" != --analysis-only ]]; then
    [[ -f "$PARAM_SCRIPT" ]] || { echo "Missing parameterization script: $PARAM_SCRIPT" >&2; exit 1; }
    # Refuse to mix the old 16-set H1 experiment with the new 4-set H1.
    # Never automatically remove or rename previous results.
    if [[ -d "$ROOT/h1" ]] && [[ -n "$(find "$ROOT/h1" -mindepth 1 -maxdepth 3 -type d -name 'resampled_fits*' -print -quit)" ]]; then
        echo "Existing H1 fits detected under $ROOT/h1. Archive or move them before starting the new H1; no files deleted." >&2
        exit 1
    fi
    # Budget simulator threads across concurrent Python fits. The released
    # parameterization.py reads nthreads from its INI, not an environment variable.
    DETECTED_CPUS="$("$PYTHON_BIN" -c 'import os; print(len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1))')"
    TOTAL_CPUS="${TUSSOCK_TOTAL_CPUS:-$DETECTED_CPUS}"
    MIN_CPUS="${TUSSOCK_MIN_CPUS_PER_JOB:-10}"
    MAX_WORKERS="${TUSSOCK_MAX_WORKERS:-4900}"
    for value in "$TOTAL_CPUS" "$MIN_CPUS" "$MAX_WORKERS"; do
        [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo 'CPU and worker limits must be positive integers.' >&2; exit 1; }
    done
    (( TOTAL_CPUS <= DETECTED_CPUS )) || TOTAL_CPUS="$DETECTED_CPUS"
    JOBS=$(( TOTAL_CPUS / MIN_CPUS ))
    (( JOBS >= 1 )) || JOBS=1
    (( JOBS <= MAX_WORKERS )) || JOBS="$MAX_WORKERS"
    (( JOBS <= 4900 )) || JOBS=4900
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
    echo "Starting local H1 sweep: 4,900 architectures, 19,600 fitted sets."
    echo "CPU budget: $TOTAL_CPUS; concurrent fits: $JOBS; threads per fit: $THREADS"
    echo "Fit logs: $LOG_DIR"
    # xargs waits for all workers; any failed fit prevents the analysis stage.
    if ! find "$FULL_CONFIGS" -maxdepth 1 -type f -name '*.ini' -print0 | sort -z | \
        xargs -0 -r -n 1 -P "$JOBS" bash -c 'run_one_config "$1"' _; then
        echo "One or more fits failed. See $LOG_DIR; analysis not started." >&2
        exit 1
    fi
fi

# All local fits must succeed before analysis starts.
# Keep compare_hypotheses.py unchanged, including its DOI/reference comments.
# Analysis remains potentially memory-intensive even without compiled CSV exports.
echo "Starting packing-enabled H1 analysis."
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 "${ANALYSIS_CMD[@]}"
echo "Results: $ROOT/h1"
