#!/usr/bin/env python3
import argparse
import configparser
import csv
import math
import os
import random
import subprocess
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import cma
try:
    import seaborn as sns
    _HAS_SNS = True
except Exception:
    _HAS_SNS = False

RADIAL_FORMS = {
    "none",
    "linear",
    "quadratic",
    "logarithmic",
    "saturating",
    "exponential",
    "full_quadratic",
    "centered_gaussian",
    "radial_hinge",
}

SCALE_RADIAL_FORMS = {"logarithmic", "saturating", "exponential", "centered_gaussian", "radial_hinge"}

CROWDING_FORMS = {
    "none",
    "linear",
    "quadratic",
    "hinge",
    "hill",
}

ALL_MODEL_PARAM_NAMES = [
    "beta_survival",
    "beta2_survival",
    "h_survival",
    "beta_reproduction",
    "beta2_reproduction",
    "h_reproduction",
    "k_crowd_survival",
    "k_crowd_reproduction",
    "crowd_threshold_survival",
    "crowd_threshold_reproduction",
    "crowd_half_survival",
    "crowd_half_reproduction",
    "crowd_hill_survival",
    "crowd_hill_reproduction",
    "leaf_offset",
    "reproduction_cost",
]


@dataclass
class ParameterConstraint:
    lower: float | None = None
    upper: float | None = None


@dataclass
class PathSettings:
    output_dir: str
    training_csv: str
    tiller_count_diameter_csv: str
    subdir: str


@dataclass
class OptimizationSettings:
    max_evals: int
    n_init: int
    tol_f: float
    tol_x: float
    cma_sigma: float
    cma_popsize: int
    cma_patience: int


@dataclass
class ConstraintSettings:
    overgrown_radius_threshold: float
    hard_fail_on_overflow: bool
    require_survive_to_end_for_fit: bool
    diameter_sd_weight: float
    extinct_frac_weight: float
    early_extinction_weight: float
    overflow_frac_weight: float
    tiller_count_diameter_weight: float
    spatial_reproduction_weight: float = 0.0
    spatial_mortality_weight: float = 0.0


@dataclass
class PlotSettings:
    plot_every: int
    plot_kde: bool
    print_fail_breakdown: bool


@dataclass
class MechanismSettings:
    use_crowding_survival: bool
    use_crowding_reproduction: bool
    crowding_radius_cm: float
    spatial_survival_form: str
    spatial_reproduction_form: str
    crowding_survival_form: str
    crowding_reproduction_form: str
    reproduction_cost_form: str = "none"


@dataclass
class ResamplingSettings:
    n_sets: int
    train_percent: float
    sample_with_replacement: bool
    random_seed: int | None


@dataclass
class RunSettings:
    sites: list | None
    config_path: Path
    config_dir: Path
    project_root: Path
    paths: PathSettings
    optimization: OptimizationSettings
    constraints: ConstraintSettings
    plotting: PlotSettings
    mechanisms: MechanismSettings
    resampling: ResamplingSettings
    active_params: list[str]
    param_constraints: dict[str, ParameterConstraint]


def parse_args():
    parser = argparse.ArgumentParser(description="Tussock model parameterization with repeated random training subsets")
    parser.add_argument("--config", type=str, required=True, help="Path to the combined ini config file")
    parser.add_argument("--sites", nargs="*", default=None)
    return parser.parse_args()


def read_bool(config, section, key, fallback=False):
    return config.getboolean(section, key, fallback=fallback)


def resolve_path(base_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def canonical_radial_form(raw: str) -> str:
    form = str(raw).strip().lower()
    aliases = {
        "": "none",
        "log": "logarithmic",
        "sat": "saturating",
        "hyperbolic": "saturating",
        "exp": "exponential",
    }
    form = aliases.get(form, form)
    if form not in RADIAL_FORMS:
        raise ValueError(
            f"Unknown radial form '{raw}'. Allowed forms: {sorted(RADIAL_FORMS)}"
        )
    return form


def radial_params_for(process: str, form: str) -> list[str]:
    form = canonical_radial_form(form)
    if form == "none":
        return []
    params = [f"beta_{process}"]
    if form == "full_quadratic":
        params.append(f"beta2_{process}")
    elif form in SCALE_RADIAL_FORMS:
        params.append(f"h_{process}")
    return params


def canonical_crowding_form(raw: str) -> str:
    form = str(raw).strip().lower()
    aliases = {
        "": "linear",
        "threshold": "hinge",
        "sigmoid": "hill",
        "sigmoidal": "hill",
    }
    form = aliases.get(form, form)
    if form not in CROWDING_FORMS:
        raise ValueError(
            f"Unknown crowding form '{raw}'. Allowed forms: {sorted(CROWDING_FORMS)}"
        )
    return form


def crowding_params_for(process: str, form: str) -> list[str]:
    form = canonical_crowding_form(form)
    if form == "none":
        return []
    params = [f"k_crowd_{process}"]
    if form == "hinge":
        params.append(f"crowd_threshold_{process}")
    elif form == "hill":
        params.extend([f"crowd_half_{process}", f"crowd_hill_{process}"])
    return params


# Fetcher, N. (1983). Optimal life-history characteristics and vegetative demography in Eriophorum vaginatum. Journal of Ecology 71(2):561-570. DOI: 10.2307/2259734.
# Estimated survival costs of daughter production increased with age; the causal mechanism was not established. These alternative survival multipliers are hypotheses, not empirically fitted cost functions.
REPRODUCTION_COST_FORMS = {"none", "immediate", "cumulative", "age_dependent"}

def read_reproduction_cost_form(config):
    form = config.get("Mechanisms", "reproduction_cost_form", fallback="none").strip()
    if form not in REPRODUCTION_COST_FORMS:
        raise ValueError(f"Unknown reproduction_cost_form: {form}")
    return form


def determine_active_params(config: configparser.ConfigParser) -> list[str]:
    mech = config["Mechanisms"] if config.has_section("Mechanisms") else {}
    survival_form = canonical_radial_form(mech.get("spatial_survival_form", "none"))
    reproduction_form = canonical_radial_form(mech.get("spatial_reproduction_form", "none"))
    def optimize_enabled(name: str, fallback: bool = True) -> bool:
        if not config.has_section("ParameterActivation"):
            return fallback
        return config.getboolean(
            "ParameterActivation",
            f"optimize_{name}",
            fallback=fallback,
        )
    active = []
    if optimize_enabled("leaf_offset", True):
        active.append("leaf_offset")
    for name in radial_params_for("survival", survival_form):
        if optimize_enabled(name, True):
            active.append(name)
    for name in radial_params_for("reproduction", reproduction_form):
        if optimize_enabled(name, True):
            active.append(name)
    if str(mech.get("use_crowding_survival", "false")).lower() == "true":
        survival_crowding_form = canonical_crowding_form(
            mech.get("crowding_survival_form", "linear")
        )
        for name in crowding_params_for("survival", survival_crowding_form):
            if optimize_enabled(name, True):
                active.append(name)
    if str(mech.get("use_crowding_reproduction", "false")).lower() == "true":
        reproduction_crowding_form = canonical_crowding_form(
            mech.get("crowding_reproduction_form", "linear")
        )
        for name in crowding_params_for("reproduction", reproduction_crowding_form):
            if optimize_enabled(name, True):
                active.append(name)
    if read_reproduction_cost_form(config) != "none" and optimize_enabled("reproduction_cost", True):
        active.append("reproduction_cost")
    # Preserve order and guard against accidental duplicates.
    out = []
    seen = set()
    for name in active:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def parse_parameter_constraint(raw: str) -> ParameterConstraint:
    """Parse one parameter constraint from the config.
    Supported syntax:
      blank      -> unconstrained
      >0 or >=0  -> lower bound only
      <0 or <=0  -> upper bound only
      0,1        -> lower and upper bounds
      ,1         -> upper bound only
      -5,        -> lower bound only
    """
    raw = str(raw).strip()
    if raw == "":
        return ParameterConstraint()
    if raw.startswith(">="):
        return ParameterConstraint(lower=float(raw[2:].strip()), upper=None)
    if raw.startswith(">"):
        return ParameterConstraint(lower=float(raw[1:].strip()), upper=None)
    if raw.startswith("<="):
        return ParameterConstraint(lower=None, upper=float(raw[2:].strip()))
    if raw.startswith("<"):
        return ParameterConstraint(lower=None, upper=float(raw[1:].strip()))
    if "," in raw:
        lo_raw, hi_raw = raw.split(",", 1)
        lo = float(lo_raw.strip()) if lo_raw.strip() != "" else None
        hi = float(hi_raw.strip()) if hi_raw.strip() != "" else None
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"Invalid constraint '{raw}': lower bound is greater than upper bound")
        return ParameterConstraint(lower=lo, upper=hi)
    raise ValueError(f"Could not parse parameter constraint '{raw}'. Use blank, >0, <0, or lower,upper such as 0,1.")


def read_parameter_constraints(config: configparser.ConfigParser) -> dict[str, ParameterConstraint]:
    constraints = {name: ParameterConstraint() for name in ALL_MODEL_PARAM_NAMES}
    constraints["reproduction_cost"] = ParameterConstraint(lower=0.0, upper=1.5)
    # h parameters are fitted distance scales and must stay strictly positive.
    constraints["h_survival"] = ParameterConstraint(lower=1e-3, upper=None)
    constraints["beta2_survival"] = ParameterConstraint(lower=-0.2, upper=0.2)
    constraints["h_reproduction"] = ParameterConstraint(lower=1e-3, upper=None)
    constraints["beta2_reproduction"] = ParameterConstraint(lower=-0.2, upper=0.2)
    constraints["k_crowd_survival"] = ParameterConstraint(lower=1e-12, upper=None)
    constraints["k_crowd_reproduction"] = ParameterConstraint(lower=1e-12, upper=None)
    constraints["crowd_threshold_survival"] = ParameterConstraint(lower=0.0, upper=None)
    constraints["crowd_threshold_reproduction"] = ParameterConstraint(lower=0.0, upper=None)
    constraints["crowd_half_survival"] = ParameterConstraint(lower=1e-3, upper=None)
    constraints["crowd_half_reproduction"] = ParameterConstraint(lower=1e-3, upper=None)
    constraints["crowd_hill_survival"] = ParameterConstraint(lower=1e-3, upper=None)
    constraints["crowd_hill_reproduction"] = ParameterConstraint(lower=1e-3, upper=None)
    if not config.has_section("ParameterConstraints"):
        return constraints
    for name in ALL_MODEL_PARAM_NAMES:
        raw = config.get("ParameterConstraints", name, fallback="").strip()
        if raw:
            constraints[name] = parse_parameter_constraint(raw)
    return constraints


def apply_parameter_constraint(name: str, value: float, param_constraints: dict[str, ParameterConstraint] | None = None) -> float:
    if not np.isfinite(value):
        raise ValueError(f"Non-finite value for parameter '{name}': {value}")
    if param_constraints is None:
        param_constraints = {}
    c = param_constraints.get(name, ParameterConstraint())
    out = float(value)
    if c.lower is not None:
        out = max(float(c.lower), out)
    if c.upper is not None:
        out = min(float(c.upper), out)
    return float(out)


def has_parameter_constraint(name: str, param_constraints: dict[str, ParameterConstraint]) -> bool:
    c = param_constraints.get(name, ParameterConstraint())
    return c.lower is not None or c.upper is not None


def load_combined_config(config_path: str, cli_sites=None):
    config_path = Path(config_path).resolve()
    config_dir = config_path.parent
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.resolve()
    config = configparser.ConfigParser()
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    config.read(config_path)
    if "Tussock Model" not in config:
        raise ValueError(f"Missing [Tussock Model] section in {config_path}")
    output_dir_raw = config.get("Paths", "output_dir", fallback="parameterization_outputs")
    training_csv_raw = config.get("Paths", "training_csv", fallback="./input_data/tussock_density_tussock_diam.csv")
    tiller_count_diameter_csv_raw = config.get(
        "Paths",
        "tiller_count_diameter_csv",
        fallback="./input_data/eriophorum_tiller_count_diameter.csv",
    )
    subdir = config.get("Paths", "subdir", fallback="runs")
    output_dir = resolve_path(project_root, output_dir_raw)
    training_csv = resolve_path(project_root, training_csv_raw)
    tiller_count_diameter_csv = resolve_path(project_root, tiller_count_diameter_csv_raw)
    paths = PathSettings(
        output_dir=str(output_dir),
        training_csv=str(training_csv),
        tiller_count_diameter_csv=str(tiller_count_diameter_csv),
        subdir=str(subdir),
    )
    optimization = OptimizationSettings(
        max_evals=config.getint("Optimization", "max_evals", fallback=200),
        n_init=config.getint("Optimization", "n_init", fallback=5),
        tol_f=config.getfloat("Optimization", "tol_f", fallback=1e-3),
        tol_x=config.getfloat("Optimization", "tol_x", fallback=1e-3),
        cma_sigma=config.getfloat("Optimization", "cma_sigma", fallback=0.5),
        cma_popsize=config.getint("Optimization", "cma_popsize", fallback=12),
        cma_patience=config.getint("Optimization", "cma_patience", fallback=10),
    )
    constraints = ConstraintSettings(
        overgrown_radius_threshold=config.getfloat("Constraints", "overgrown_radius_threshold", fallback=2.5),
        hard_fail_on_overflow=read_bool(config, "Constraints", "hard_fail_on_overflow", fallback=False),
        require_survive_to_end_for_fit=read_bool(config, "Constraints", "require_survive_to_end_for_fit", fallback=False),
        diameter_sd_weight=config.getfloat("Constraints", "diameter_sd_weight", fallback=1.0),
        extinct_frac_weight=config.getfloat("Constraints", "extinct_frac_weight", fallback=5.0),
        early_extinction_weight=config.getfloat(
            "Constraints",
            "early_extinction_weight",
            fallback=5.0,
        ),
        overflow_frac_weight=config.getfloat("Constraints", "overflow_frac_weight", fallback=5.0),
        tiller_count_diameter_weight=config.getfloat(
            "Constraints",
            "tiller_count_diameter_weight",
            fallback=5.0,
        ),
        spatial_reproduction_weight=config.getfloat(
            "Constraints", "spatial_reproduction_weight", fallback=0.0),
        spatial_mortality_weight=config.getfloat(
            "Constraints", "spatial_mortality_weight", fallback=0.0),
    )
    for name in ("spatial_reproduction_weight", "spatial_mortality_weight"):
        value = getattr(constraints, name)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")
    plotting = PlotSettings(
        plot_every=config.getint("Plotting", "plot_every", fallback=0),
        plot_kde=read_bool(config, "Plotting", "plot_kde", fallback=False),
        print_fail_breakdown=read_bool(config, "Plotting", "print_fail_breakdown", fallback=False),
    )
    mechanisms = MechanismSettings(
        use_crowding_survival=read_bool(config, "Mechanisms", "use_crowding_survival", fallback=False),
        use_crowding_reproduction=read_bool(config, "Mechanisms", "use_crowding_reproduction", fallback=False),
        crowding_radius_cm=config.getfloat("Mechanisms", "crowding_radius_cm", fallback=2.0),
        spatial_survival_form=canonical_radial_form(
            config.get("Mechanisms", "spatial_survival_form", fallback="none")
        ),
        spatial_reproduction_form=canonical_radial_form(
            config.get("Mechanisms", "spatial_reproduction_form", fallback="none")
        ),
        crowding_survival_form=canonical_crowding_form(
            config.get("Mechanisms", "crowding_survival_form", fallback="linear")
        ),
        crowding_reproduction_form=canonical_crowding_form(
            config.get("Mechanisms", "crowding_reproduction_form", fallback="linear")
        ),
        reproduction_cost_form=read_reproduction_cost_form(config),
    )
    resampling = ResamplingSettings(
        n_sets=config.getint("Resampling", "n_sets", fallback=1),
        train_percent=config.getfloat("Resampling", "train_percent", fallback=100.0),
        sample_with_replacement=read_bool(config, "Resampling", "sample_with_replacement", fallback=False),
        random_seed=(config.getint("Resampling", "random_seed", fallback=-1) if config.has_section("Resampling") else -1),
    )
    if resampling.random_seed == -1:
        resampling.random_seed = None
    active_params = determine_active_params(config)
    param_constraints = read_parameter_constraints(config)
    sites = cli_sites if cli_sites is not None else None
    run_settings = RunSettings(
        sites=sites,
        config_path=config_path,
        config_dir=config_dir,
        project_root=project_root,
        paths=paths,
        optimization=optimization,
        constraints=constraints,
        plotting=plotting,
        mechanisms=mechanisms,
        resampling=resampling,
        active_params=active_params,
        param_constraints=param_constraints,
    )
    return config, run_settings


def _safe_makedirs(dirpath: str | Path):
    if dirpath:
        Path(dirpath).mkdir(parents=True, exist_ok=True)


def default_parameter_values() -> OrderedDict:
    return OrderedDict([
        ("beta_survival", 0.0),
        ("beta2_survival", 0.0),
        ("h_survival", 5.0),
        ("beta_reproduction", 0.0),
        ("beta2_reproduction", 0.0),
        ("h_reproduction", 5.0),
        ("k_crowd_survival", 0.1),
        ("k_crowd_reproduction", 0.1),
        ("crowd_threshold_survival", 5.0),
        ("crowd_threshold_reproduction", 5.0),
        ("crowd_half_survival", 5.0),
        ("crowd_half_reproduction", 5.0),
        ("crowd_hill_survival", 2.0),
        ("crowd_hill_reproduction", 2.0),
        ("leaf_offset", 0.0),
        ("reproduction_cost", 0.0),
    ])


def coerce_model_param(name: str, value: float, param_constraints: dict[str, ParameterConstraint] | None = None) -> float:
    return apply_parameter_constraint(name, value, param_constraints)


def read_parameter_file(param_file: str | Path, param_constraints: dict[str, ParameterConstraint] | None = None) -> OrderedDict:
    params = default_parameter_values()
    param_file = Path(param_file)
    if not param_file.exists():
        raise FileNotFoundError(f"Model parameter file not found: {param_file}")
    with param_file.open("r") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if k not in params:
                raise ValueError(f"Unexpected key in parameter file '{param_file}': '{k}'. Allowed keys: {list(params.keys())}")
            params[k] = coerce_model_param(k, float(v), param_constraints)
    return params


def random_initial_parameters(
    active_params: list[str],
    param_constraints: dict[str, ParameterConstraint] | None = None,
    mechanisms: MechanismSettings | None = None,
    rng: random.Random | None = None,
) -> OrderedDict:
    rng = rng if rng is not None else random
    params = default_parameter_values()
    if param_constraints is None:
        param_constraints = {}
    def logu(lo, hi):
        return 10 ** rng.uniform(math.log10(lo), math.log10(hi))
    def beta_init(process: str) -> float:
        form = "linear"
        if mechanisms is not None:
            form = (
                mechanisms.spatial_survival_form
                if process == "survival"
                else mechanisms.spatial_reproduction_form
            )
        # These are initialization ranges, not biological bounds. beta remains
        # sign-free so H1 can discover either increasing or decreasing radial effects.
        if form == "quadratic":
            return rng.uniform(-0.02, 0.02)
        if form in {"linear", "full_quadratic", "radial_hinge"}:
            return rng.uniform(-0.20, 0.20)
        if form == "exponential":
            return rng.uniform(-1.0, 1.0)
        return rng.uniform(-5.0, 5.0)
    for name in active_params:
        if name == "beta_survival":
            params[name] = beta_init("survival")
        elif name == "beta_reproduction":
            params[name] = beta_init("reproduction")
        elif name in {"beta2_survival", "beta2_reproduction"}:
            params[name] = rng.uniform(-0.02, 0.02)
        elif name in {"h_survival", "h_reproduction"}:
            params[name] = logu(0.5, 30.0)
        elif name in {"k_crowd_survival", "k_crowd_reproduction"}:
            process = "survival" if name.endswith("survival") else "reproduction"
            crowd_form = "linear"
            if mechanisms is not None:
                crowd_form = (
                    mechanisms.crowding_survival_form
                    if process == "survival"
                    else mechanisms.crowding_reproduction_form
                )
            if crowd_form == "quadratic":
                params[name] = logu(1e-7, 0.1)
            elif crowd_form == "hill":
                params[name] = logu(1e-3, 10.0)
            else:
                params[name] = logu(1e-4, 3.0)
        elif name in {"crowd_threshold_survival", "crowd_threshold_reproduction"}:
            params[name] = rng.uniform(0.0, 30.0)
        elif name in {"crowd_half_survival", "crowd_half_reproduction"}:
            params[name] = logu(0.5, 30.0)
        elif name in {"crowd_hill_survival", "crowd_hill_reproduction"}:
            params[name] = logu(0.5, 4.0)
        elif name == "leaf_offset":
            params[name] = rng.uniform(-200.0, 200.0)
        elif name == "reproduction_cost":
            params[name] = rng.uniform(0.0, 1.5)
    for k in params:
        params[k] = coerce_model_param(k, params[k], param_constraints)
    return params


def initialize_random_parameter_file(
    param_file: str | Path,
    active_params: list[str],
    param_constraints: dict[str, ParameterConstraint] | None = None,
    mechanisms: MechanismSettings | None = None,
    rng: random.Random | None = None,
) -> OrderedDict:
    params = random_initial_parameters(
        active_params,
        param_constraints,
        mechanisms=mechanisms,
        rng=rng,
    )
    write_parameter_file(params, param_file)
    return params


def write_parameter_file(parameters: OrderedDict, param_file: str | Path):
    param_file = Path(param_file)
    _safe_makedirs(param_file.parent)
    with param_file.open("w") as f:
        for k, v in parameters.items():
            f.write(f"{k}={float(v)}\n")


def write_parameter_snapshot(parameters: OrderedDict, site_outdir: str | Path):
    write_parameter_file(parameters, Path(site_outdir) / "parameters.txt")


def write_config_snapshot(src_config: configparser.ConfigParser, out_path: str | Path):
    out_path = Path(out_path)
    _safe_makedirs(out_path.parent)
    with out_path.open("w") as f:
        src_config.write(f)


def params_to_vector(params: OrderedDict, active_params: list[str]) -> np.ndarray:
    return np.array([params[k] for k in active_params], dtype=float)


def vector_to_params(
    vec: np.ndarray,
    template: OrderedDict,
    active_params: list[str],
    param_constraints: dict[str, ParameterConstraint] | None = None,
) -> OrderedDict:
    out = OrderedDict(template)
    for k, v in zip(active_params, vec):
        out[k] = coerce_model_param(k, float(v), param_constraints)
    return out


def sample_random_params_around(
    base_params: OrderedDict,
    active_params: list[str],
    log10_span: float,
    param_constraints: dict[str, ParameterConstraint] | None = None,
) -> OrderedDict:
    out = OrderedDict(base_params)
    if param_constraints is None:
        param_constraints = {}
    def logmul_positive(v, span):
        basep = float(max(1e-12, abs(v)))
        return basep * (10 ** random.uniform(-span, span))
    for k in active_params:
        base = float(base_params[k])
        if k in {"beta2_survival", "beta2_reproduction"}:
            scale = max(0.005, abs(base) * 0.5)
            out[k] = base + random.uniform(-scale, scale)
        elif k in {"beta_survival", "beta_reproduction"}:
            scale = max(0.05, abs(base) * 0.5)
            out[k] = base + random.uniform(-scale, scale)
        elif k in {
            "h_survival", "h_reproduction",
            "k_crowd_survival", "k_crowd_reproduction",
            "crowd_half_survival", "crowd_half_reproduction",
            "crowd_hill_survival", "crowd_hill_reproduction",
        }:
            out[k] = logmul_positive(base if base > 0 else 1.0, log10_span)
        elif k in {"crowd_threshold_survival", "crowd_threshold_reproduction"}:
            scale = max(1.0, abs(base) * 0.5)
            out[k] = base + random.uniform(-scale, scale)
        elif k == "leaf_offset":
            out[k] = base + random.uniform(-200.0, 200.0)
        elif k == "reproduction_cost":
            out[k] = base + random.uniform(-0.25, 0.25)
        else:
            out[k] = base
        out[k] = coerce_model_param(k, out[k], param_constraints)
    return out


def fixed_axis_limits_from_observed(training_diameters: np.ndarray, bins: int = 30) -> dict:
    obs = np.asarray(training_diameters, dtype=float)
    obs = obs[np.isfinite(obs)]
    if obs.size == 0:
        return {"xlim": (0.0, 1.0), "ylim": (0.0, 1.0)}
    xmin = float(np.min(obs))
    xmax = float(np.max(obs))
    span = xmax - xmin
    pad = 0.05 * span if span > 0 else 0.5
    xlim = (xmin - pad, xmax + pad)
    hist, _ = np.histogram(obs, bins=bins, density=True)
    ymax = float(np.max(hist)) if hist.size else 1.0
    if not np.isfinite(ymax) or ymax <= 0:
        ymax = 1.0
    return {"xlim": xlim, "ylim": (0.0, 1.1 * ymax)}


def tussock_model(
    config_path: str | Path,
    output_dir: str | Path,
    output_mode: str,
    project_root: str | Path,
    simulation_seed: int,
):
    """Run the C++ simulator with a deterministic base seed.
    The patched C++ model reads TUSSOCK_BASE_SEED and deterministically derives
    one independent seed per sim_id. Reusing the same base seed for every
    objective evaluation gives common random numbers, making candidate losses
    directly comparable instead of letting CMA-ES optimize Monte Carlo noise.
    """
    cp = configparser.ConfigParser()
    cp.read(config_path)
    num_sims = int(cp.get("Tussock Model", "nsims"))
    num_threads = int(cp.get("Tussock Model", "nthreads"))
    sim_time = int(cp.get("Tussock Model", "nyears"))
    mode_flag = 1 if output_mode.lower().startswith("s") else 0
    cpp_input = f"{sim_time}\n{num_sims}\n{Path(output_dir)}\n{num_threads}\n{mode_flag}\n"
    exe = os.path.abspath(os.path.join("model", "tussock_model"))
    if not os.path.exists(exe):
        raise FileNotFoundError(f"Expected binary not found: {exe}")
    env = os.environ.copy()
    env["TUSSOCK_BASE_SEED"] = str(int(simulation_seed))
    p = subprocess.Popen(
        [exe, "--config", str(Path(config_path).resolve())],
        cwd=str(project_root),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    out, err = p.communicate(input=cpp_input)
    if p.returncode != 0:
        raise RuntimeError(f"tussock_model failed (code={p.returncode})\nstdout:\n{out}\nstderr:\n{err}")


def wasserstein_distance_1d(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or y.size == 0:
        return np.inf
    x_sorted = np.sort(x)
    y_sorted = np.sort(y)
    n = x_sorted.size
    m = y_sorted.size
    i = 0
    j = 0
    cdfx = 0.0
    cdfy = 0.0
    prev = min(x_sorted[0], y_sorted[0])
    w1 = 0.0
    while i < n or j < m:
        next_x = x_sorted[i] if i < n else np.inf
        next_y = y_sorted[j] if j < m else np.inf
        nxt = next_x if next_x < next_y else next_y
        w1 += abs(cdfx - cdfy) * (nxt - prev)
        if next_x == nxt:
            val = nxt
            while i < n and x_sorted[i] == val:
                i += 1
            cdfx = i / n
        if next_y == nxt:
            val = nxt
            while j < m and y_sorted[j] == val:
                j += 1
            cdfy = j / m
        prev = nxt
    return w1


def multivariate_energy_distance(observed: np.ndarray, simulated: np.ndarray) -> float:
    """Energy distance between two multivariate samples.
    Both samples must already be on comparable scales. The result is zero only
    when the two distributions match in the population limit.
    """
    observed = np.asarray(observed, dtype=float)
    simulated = np.asarray(simulated, dtype=float)
    if observed.ndim != 2 or simulated.ndim != 2:
        raise ValueError("Energy-distance inputs must be two-dimensional arrays")
    if observed.shape[1] != simulated.shape[1]:
        raise ValueError("Energy-distance samples must have the same number of columns")
    if observed.shape[0] == 0 or simulated.shape[0] == 0:
        return 5.0
    d_xy = np.linalg.norm(
        observed[:, None, :] - simulated[None, :, :],
        axis=2,
    ).mean()
    d_xx = np.linalg.norm(
        observed[:, None, :] - observed[None, :, :],
        axis=2,
    ).mean()
    d_yy = np.linalg.norm(
        simulated[:, None, :] - simulated[None, :, :],
        axis=2,
    ).mean()
    return float(max(0.0, 2.0 * d_xy - d_xx - d_yy))


def tiller_count_diameter_joint_loss(
    sim_df: pd.DataFrame,
    observed_df: pd.DataFrame,
) -> tuple[float, int]:
    """Match the empirical joint distribution of diameter and living tillers.
    The two coordinates are standardized by the observed standard deviations,
    so diameter and tiller count contribute comparably. Overflowed simulations
    are deliberately retained at the state where they stopped, so explosive
    trajectories remain visible to this empirical loss. Extinct and non-finite
    endpoints are excluded and handled by their own loss components.
    """
    required_obs = {"d", "N_alive"}
    missing_obs = required_obs.difference(observed_df.columns)
    if missing_obs:
        raise ValueError(
            "Tiller count/diameter CSV is missing columns: "
            + ", ".join(sorted(missing_obs))
        )
    obs = observed_df[["d", "N_alive"]].apply(
        pd.to_numeric,
        errors="coerce",
    ).dropna()
    obs = obs[(obs["d"] > 0.0) & (obs["N_alive"] > 0.0)]
    final_diameter = pd.to_numeric(sim_df["final_diameter"], errors="coerce")
    alive_final = pd.to_numeric(sim_df["alive_final"], errors="coerce")
    valid_sim = (
        final_diameter.notna()
        & np.isfinite(final_diameter)
        & (final_diameter > 0.0)
        & alive_final.notna()
        & np.isfinite(alive_final)
        & (alive_final > 0.0)
    )
    sim = sim_df.loc[valid_sim, ["final_diameter", "alive_final"]].copy()
    sim.columns = ["d", "N_alive"]
    sim = sim.apply(pd.to_numeric, errors="coerce").dropna()
    if obs.empty or sim.empty:
        return 5.0, int(len(sim))
    obs_values = obs.to_numpy(dtype=float)
    sim_values = sim.to_numpy(dtype=float)
    center = np.mean(obs_values, axis=0)
    scale = np.std(obs_values, axis=0, ddof=0)
    scale[~np.isfinite(scale) | (scale <= 0.0)] = 1.0
    obs_z = (obs_values - center) / scale
    sim_z = (sim_values - center) / scale
    return multivariate_energy_distance(obs_z, sim_z), int(len(sim_values))


def read_sim_summaries(sim_outdir: str | Path, num_sims: int) -> pd.DataFrame:
    summary_dir = Path(sim_outdir) / "summaries"
    if not summary_dir.is_dir():
        return pd.DataFrame({
            "sim_id": np.arange(num_sims, dtype=int),
            "final_t": -1,
            "final_diameter": np.nan,
            "alive_y": 0,
            "rmax_y": np.inf,
            "overflow_t": -1,
            "extinct_t": -1,
            "missing_year": 1,
            "alive_final": 0,
            "LeafArea": np.nan
        })
    dfs = []
    for i in range(num_sims):
        fn = summary_dir / f"summary_{i}.csv"
        if fn.exists():
            dfs.append(pd.read_csv(fn))
    if not dfs:
        return pd.DataFrame(columns=[
            "sim_id", "final_t", "final_diameter", "alive_y", "rmax_y",
            "overflow_t", "extinct_t", "missing_year", "alive_final", "LeafArea"
        ])
    df = pd.concat(dfs, ignore_index=True)
    df = df.drop_duplicates(subset=["sim_id"], keep="last").set_index("sim_id").reindex(range(num_sims)).reset_index()
    for c, default in [("LeafArea", np.nan), ("alive_final", 0), ("final_t", -1)]:
        if c not in df.columns:
            df[c] = default
    df["missing_year"] = df["missing_year"].fillna(1).astype(int)
    df["alive_y"] = df["alive_y"].fillna(0).astype(int)
    df["alive_final"] = df["alive_final"].fillna(0).astype(int)
    df["rmax_y"] = df["rmax_y"].fillna(np.inf)
    df["final_diameter"] = pd.to_numeric(df["final_diameter"], errors="coerce")
    df["overflow_t"] = df["overflow_t"].fillna(-1).astype(int)
    df["extinct_t"] = df["extinct_t"].fillna(-1).astype(int)
    df["final_t"] = df["final_t"].fillna(-1).astype(int)
    df["LeafArea"] = pd.to_numeric(df["LeafArea"], errors="coerce")
    return df


def write_population_results(sim_df: pd.DataFrame, iteration_label: int, out_csv_path: str | Path, overgrown_radius_threshold: float):
    out_csv_path = Path(out_csv_path)
    _safe_makedirs(out_csv_path.parent)
    file_exists = out_csv_path.exists()
    alive_final_flag = sim_df["alive_final"].to_numpy(dtype=int)
    final_diameter = sim_df["final_diameter"].to_numpy(dtype=float)
    rmax_y = sim_df["rmax_y"].to_numpy(dtype=float)
    overflow_t = sim_df["overflow_t"].to_numpy(dtype=int)
    row = {
        "iteration": int(iteration_label),
        "alive_tussocks_final": int(np.sum(alive_final_flag > 0)),
        "extinct_tussocks_final": int(np.sum(alive_final_flag <= 0)),
        "overgrown_tussocks": int(np.sum(np.isfinite(rmax_y) & (rmax_y > float(overgrown_radius_threshold)))),
        "overflow_tussocks": int(np.sum(overflow_t >= 0)),
        "avg_tussock_diameter": float(np.nanmean(final_diameter)) if np.any(np.isfinite(final_diameter)) else np.nan,
    }
    with out_csv_path.open("a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def spatial_event_loss(df: pd.DataFrame, event: str, weight: float) -> tuple[float, float, int, int]:
    """One-sided penalty per replicate, averaged over replicates with events.

    The C++ simulator ranks parents among eligible survivors and dying tillers
    among pre-mortality living tillers. It omits annual risk sets with fewer
    than ten members. Within a replicate, all eligible events have equal
    weight, and across replicates all defined means have equal weight.
    No events => undefined mean; no spatial penalty (other losses still apply).
    A disabled penalty can also read legacy summaries without the new columns.
    """
    if event not in {"birth", "death"}:
        raise ValueError(f"Unknown radial event {event}")
    q_col = f"mean_{event}_radial_percentile"
    n_col = f"n_{event}_events"
    if not {q_col, n_col}.issubset(df.columns):
        if weight > 0.0:
            raise ValueError(f"Spatial penalty enabled but {q_col}/{n_col} missing; "
                             "recompile the updated C++ simulator and use fresh summaries.")
        return 0.0, np.nan, 0, 0
    known = pd.to_numeric(df["final_t"], errors="coerce").ge(0)
    q = pd.to_numeric(df.loc[known, q_col], errors="coerce").to_numpy(dtype=float)
    n = pd.to_numeric(df.loc[known, n_col], errors="coerce").to_numpy(dtype=float)
    valid_count = np.isfinite(n) & (n >= 0) & (n == np.floor(n))
    valid_q = np.isfinite(q) & (q >= 0.0) & (q <= 1.0)
    invalid = ~valid_count | ((n > 0) & ~valid_q)
    if weight > 0.0 and np.any(invalid):
        raise ValueError(f"Invalid spatial event summaries for {event}; "
                         "check simulator version and summary files.")
    mask = valid_count & valid_q & (n > 0)
    if not np.any(mask):
        return 0.0, np.nan, 0, 0
    values = q[mask]
    bias = 2.0 * values - 1.0 if event == "birth" else 1.0 - 2.0 * values
    return float(np.maximum(0.0, bias).mean()), float(values.mean()), int(mask.sum()), int(n[mask].sum())


def diameter_objective(
    sim_outdir,
    num_sims,
    iteration_label,
    training_data,
    tiller_count_diameter_data,
    frames_dir,
    axis_limits,
    constraints: ConstraintSettings,
    plotting: PlotSettings,
):
    """Evaluate diameter fit and the empirical diameter--living-tiller relation.
    There is no fixed living-tiller target at an arbitrary constraint year.
    Population size is constrained directly by the observed joint distribution
    of terminal tussock diameter and living tiller count. Overflowed simulations
    remain in both empirical comparisons at the state where they stopped, so an
    explosion cannot disappear from the objective merely because the simulator
    terminated it early.
    """
    training_data = training_data.copy()
    training_data["field_davg"] = pd.to_numeric(
        training_data["diam"],
        errors="coerce",
    )
    training_diameters = training_data["field_davg"].dropna().to_numpy(dtype=float)
    training_diameters = training_diameters[np.isfinite(training_diameters)]
    if training_diameters.size == 0:
        components = {
            "loss": float("inf"),
            "fit_loss_raw": float("inf"),
            "fit_loss_weighted": float("inf"),
            "diameter_sd_loss_raw": np.nan,
            "diameter_sd_loss_weighted": np.nan,
            "tiller_count_diameter_loss_raw": np.nan,
            "tiller_count_diameter_loss_weighted": np.nan,
            "extinct_frac_raw": np.nan,
            "extinct_loss_weighted": np.nan,
            "early_extinction_loss_raw": np.nan,
            "early_extinction_loss_weighted": np.nan,
            "overflow_frac_raw": np.nan,
            "overflow_loss_weighted": np.nan,
            "obs_std": np.nan,
            "n_fit_sims": 0,
            "n_joint_sims": 0,
            "missing_frac": np.nan,
            "spatial_reproduction_loss_raw": np.nan,
            "spatial_mortality_loss_raw": np.nan,
            "spatial_reproduction_loss_weighted": np.nan,
            "spatial_mortality_loss_weighted": np.nan,
            "mean_birth_radial_percentile": np.nan,
            "mean_death_radial_percentile": np.nan,
            "n_birth_spatial_sims": 0,
            "n_death_spatial_sims": 0,
            "n_birth_events": 0,
            "n_death_events": 0,
            "loss_without_spatial": float("inf"),
            "spatial_reproduction_weight": constraints.spatial_reproduction_weight,
            "spatial_mortality_weight": constraints.spatial_mortality_weight,
        }
        return float("inf"), components
    obs_std = (
        float(np.std(training_diameters))
        if training_diameters.size > 1
        else 1.0
    )
    if not np.isfinite(obs_std) or obs_std <= 0.0:
        obs_std = 1.0
    df = read_sim_summaries(sim_outdir, num_sims=num_sims)
    final_diameter = pd.to_numeric(
        df["final_diameter"],
        errors="coerce",
    ).to_numpy(dtype=float)
    alive_final = pd.to_numeric(
        df["alive_final"],
        errors="coerce",
    ).fillna(0).to_numpy(dtype=int)
    overflow_mask = (
        pd.to_numeric(df["overflow_t"], errors="coerce")
        .fillna(-1)
        .to_numpy(dtype=int)
        >= 0
    )
    valid_endpoint = np.isfinite(final_diameter) & (final_diameter > 0.0)
    missing_frac = float(np.mean(~valid_endpoint)) if num_sims > 0 else 0.0
    extinct_mask = alive_final <= 0
    extinct_frac = float(np.mean(extinct_mask)) if num_sims > 0 else 0.0
    overflow_frac = float(np.mean(overflow_mask)) if num_sims > 0 else 0.0
    # Fully extinct candidate sets previously received the same fallback loss
    # regardless of whether the simulations died immediately or persisted for
    # many years. Give the optimizer partial credit for later extinction so it
    # has a gradient across the otherwise flat all-extinct region.
    final_t = (
        pd.to_numeric(df["final_t"], errors="coerce")
        .fillna(-1)
        .to_numpy(dtype=float)
    )
    extinct_t = (
        pd.to_numeric(df["extinct_t"], errors="coerce")
        .fillna(-1)
        .to_numpy(dtype=float)
    )
    known_sim = final_t >= 0.0
    persistence_fraction = np.ones(len(df), dtype=float)
    # Missing simulation summaries receive no persistence credit.
    persistence_fraction[~known_sim] = 0.0
    extinct_with_timing = known_sim & (extinct_t >= 0.0)
    persistence_fraction[extinct_with_timing] = np.clip(
        (extinct_t[extinct_with_timing] + 1.0)
        / np.maximum(final_t[extinct_with_timing] + 1.0, 1.0),
        0.0,
        1.0,
    )
    early_extinction_loss = (
        float(1.0 - np.mean(persistence_fraction))
        if num_sims > 0
        else 0.0
    )
    # Overflowed endpoints are retained. Their terminal diameter and living
    # count are the state at which the threshold was crossed and therefore
    # provide useful direction to the optimizer.
    fit_mask = valid_endpoint.copy()
    if constraints.require_survive_to_end_for_fit:
        fit_mask &= ~extinct_mask
    sim_diam_fit = final_diameter[fit_mask]
    if sim_diam_fit.size == 0:
        fit_loss = 5.0 * obs_std
        sd_loss = 1.0
    else:
        fit_loss = wasserstein_distance_1d(
            training_diameters,
            sim_diam_fit,
        )
        simulated_sd = (
            float(np.std(sim_diam_fit))
            if sim_diam_fit.size > 1
            else 0.0
        )
        if not np.isfinite(simulated_sd):
            simulated_sd = 0.0
        sd_loss = abs(simulated_sd - obs_std) / obs_std
    tiller_count_diameter_loss, n_joint_sims = (
        tiller_count_diameter_joint_loss(
            sim_df=df,
            observed_df=tiller_count_diameter_data,
        )
    )
    w_sd = constraints.diameter_sd_weight
    w_count_diameter = constraints.tiller_count_diameter_weight
    w_ext = constraints.extinct_frac_weight
    w_early_ext = constraints.early_extinction_weight
    w_over = constraints.overflow_frac_weight
    fit_loss_weighted = float(fit_loss)
    sd_loss_weighted = w_sd * obs_std * float(sd_loss)
    tiller_count_diameter_loss_weighted = (
        w_count_diameter
        * obs_std
        * float(tiller_count_diameter_loss)
    )
    extinct_loss_weighted = w_ext * obs_std * extinct_frac
    early_extinction_loss_weighted = (
        w_early_ext * obs_std * early_extinction_loss
    )
    overflow_loss_weighted = w_over * obs_std * overflow_frac
    w_birth = constraints.spatial_reproduction_weight
    w_death = constraints.spatial_mortality_weight
    birth_loss, birth_q, n_birth_sims, n_birth = spatial_event_loss(df, "birth", w_birth)
    death_loss, death_q, n_death_sims, n_death = spatial_event_loss(df, "death", w_death)
    birth_loss_weighted = w_birth * obs_std * birth_loss
    death_loss_weighted = w_death * obs_std * death_loss
    loss_without_spatial = (
        fit_loss_weighted
        + sd_loss_weighted
        + tiller_count_diameter_loss_weighted
        + extinct_loss_weighted
        + early_extinction_loss_weighted
        + overflow_loss_weighted
    )
    loss = loss_without_spatial + birth_loss_weighted + death_loss_weighted
    components = {
        "loss": float(loss),
        # Raw terms.
        "fit_loss_raw": float(fit_loss),
        "diameter_sd_loss_raw": float(sd_loss),
        "tiller_count_diameter_loss_raw": float(
            tiller_count_diameter_loss
        ),
        "extinct_frac_raw": float(extinct_frac),
        "early_extinction_loss_raw": float(early_extinction_loss),
        "overflow_frac_raw": float(overflow_frac),
        # Weighted terms that sum to total loss.
        "fit_loss_weighted": float(fit_loss_weighted),
        "diameter_sd_loss_weighted": float(sd_loss_weighted),
        "tiller_count_diameter_loss_weighted": float(
            tiller_count_diameter_loss_weighted
        ),
        "extinct_loss_weighted": float(extinct_loss_weighted),
        "early_extinction_loss_weighted": float(
            early_extinction_loss_weighted
        ),
        "overflow_loss_weighted": float(overflow_loss_weighted),
        # Diagnostics.
        "obs_std": float(obs_std),
        "n_fit_sims": int(sim_diam_fit.size),
        "n_joint_sims": int(n_joint_sims),
        "missing_frac": float(missing_frac),
        # Actual weights used this iteration.
        "diameter_sd_weight": float(w_sd),
        "tiller_count_diameter_weight": float(w_count_diameter),
        "extinct_frac_weight": float(w_ext),
        "early_extinction_weight": float(w_early_ext),
        "overflow_frac_weight": float(w_over),
        "spatial_reproduction_loss_raw": birth_loss,
        "spatial_mortality_loss_raw": death_loss,
        "spatial_reproduction_loss_weighted": birth_loss_weighted,
        "spatial_mortality_loss_weighted": death_loss_weighted,
        "mean_birth_radial_percentile": birth_q,
        "mean_death_radial_percentile": death_q,
        "n_birth_spatial_sims": n_birth_sims,
        "n_death_spatial_sims": n_death_sims,
        "n_birth_events": n_birth,
        "n_death_events": n_death,
        "loss_without_spatial": float(loss_without_spatial),
        "spatial_reproduction_weight": float(w_birth),
        "spatial_mortality_weight": float(w_death),
    }
    do_plot = (
        plotting.plot_every is not None
        and int(plotting.plot_every) > 0
        and iteration_label % int(plotting.plot_every) == 0
    )
    if do_plot:
        Path(frames_dir).mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots()
        if plotting.plot_kde and _HAS_SNS:
            sns.kdeplot(
                training_diameters,
                label="Observed",
                linewidth=1,
                ax=ax,
            )
            if sim_diam_fit.size > 0:
                sns.kdeplot(
                    sim_diam_fit,
                    label="Modeled",
                    linewidth=1,
                    ax=ax,
                )
        else:
            ax.hist(
                training_diameters,
                bins=30,
                density=True,
                alpha=0.4,
                label="Observed",
            )
            if sim_diam_fit.size > 0:
                ax.hist(
                    sim_diam_fit,
                    bins=30,
                    density=True,
                    alpha=0.4,
                    label="Modeled",
                )
        ax.set_xlim(*axis_limits["xlim"])
        ax.set_ylim(*axis_limits["ylim"])
        ax.legend()
        ax.set_title(
            f"Iter: {iteration_label} | loss={loss:.3g} | "
            f"fit={fit_loss_weighted:.3g} | "
            f"sd={sd_loss_weighted:.3g} | "
            f"countdiam={tiller_count_diameter_loss_weighted:.3g} | "
            f"ext={extinct_loss_weighted:.3g} | "
            f"earlyext={early_extinction_loss_weighted:.3g} | "
            f"over={overflow_loss_weighted:.3g} | "
            f"birthpos={birth_loss_weighted:.3g} | deathpos={death_loss_weighted:.3g}"
        )
        ax.set_xlabel("Tussock Diameter")
        plt.savefig(
            Path(frames_dir)
            / f"Mean_Tuss_diameter_iteration_{iteration_label}.png",
            dpi=200,
        )
        plt.close(fig)
    return float(loss), components


def animate_fitting(frames_dir, iteration_labels, outfilename):
    frames = []
    frames_dir = Path(frames_dir)
    outfilename = Path(outfilename)
    for lab in iteration_labels:
        fn = frames_dir / f"Mean_Tuss_diameter_iteration_{lab}.png"
        if fn.exists():
            frames.append(Image.open(fn))
    if not frames:
        return
    frames[0].save(outfilename, save_all=True, append_images=frames[1:], duration=75, loop=0)
    for fn in frames_dir.iterdir():
        fn.unlink()
    frames_dir.rmdir()


def write_optimization_results(
    parameters: OrderedDict,
    active_params: list[str],
    loss: float,
    iteration_label,
    out_csv_path: str | Path,
    loss_components: dict | None = None,
):
    out_csv_path = Path(out_csv_path)
    _safe_makedirs(out_csv_path.parent)
    file_exists = out_csv_path.exists()
    row = {k: parameters[k] for k in active_params}
    row.update({"loss": float(loss), "iteration": iteration_label})
    if loss_components is not None:
        for k, v in loss_components.items():
            if k in {"loss", "iteration"}:
                continue
            row[k] = v
    fieldnames = active_params + ["loss", "iteration"]
    if loss_components is not None:
        extra_cols = [k for k in loss_components.keys() if k not in {"loss", "iteration"}]
        fieldnames.extend(extra_cols)
    with out_csv_path.open("a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def pycma_optimize(f, x0, sigma0, max_evals, tol_f, tol_x, project_fn,
                   popsize=0, patience=10, bounds=None, seed=None,
                   initial_loss=float("inf")):
    """Run normalized CMA-ES with native bounds and generation-based stopping.

    Patience measures consecutive generations without a cumulative improvement
    greater than tol_f. Always retain the exact best evaluated solution, even
    when its improvement is too small to reset the patience counter.
    """
    x0 = project_fn(np.array(x0, dtype=float))
    sigma0 = float(max(1e-12, sigma0))
    max_evals = max(0, int(max_evals))
    tol_f = float(tol_f)
    if not np.isfinite(tol_f) or tol_f < 0:
        raise ValueError("tol_f must be finite and nonnegative")
    opts = {
        "maxfevals": max_evals,
        "tolfun": tol_f,
        "tolx": float(tol_x),
        "verb_disp": 1,
        "verbose": -9,
    }
    if popsize is not None and int(popsize) > 0:
        opts["popsize"] = int(popsize)
    if bounds is not None:
        opts["bounds"] = bounds
    if seed is not None:
        opts["seed"] = int(seed)
    es = cma.CMAEvolutionStrategy(x0.tolist(), sigma0, opts)
    best_x = x0.copy()
    best_f = float(initial_loss)
    improvement_anchor = best_f
    evals = 0
    generations = 0
    stagnant = 0
    stop_reason = "evaluation_budget"
    while evals < max_evals:
        native_stop = es.stop()
        if native_stop:
            stop_reason = "CMA-ES: " + ", ".join(str(k) for k in native_stop)
            break
        if max_evals - evals < es.popsize:
            stop_reason = "remaining_budget_smaller_than_population"
            break
        xs = es.ask()
        fvals = []
        for x in xs:
            x_proj = project_fn(np.asarray(x, dtype=float))
            fx = float(f(x_proj))
            fvals.append(fx)
            evals += 1
            if fx < best_f:
                best_f = fx
                best_x = x_proj.copy()
        es.tell(xs, fvals)
        generations += 1
        # Compare to the last meaningful improvement, not just the last
        # generation: multiple small gains can together reset patience.
        if np.isfinite(best_f) and (
            not np.isfinite(improvement_anchor)
            or (improvement_anchor - best_f) > tol_f
        ):
            improvement_anchor = best_f
            stagnant = 0
        else:
            stagnant += 1
        if patience is not None and int(patience) > 0 and stagnant >= int(patience):
            stop_reason = f"patience: {stagnant} generations without improvement > {tol_f:g}"
            break
    print(f"[CMA-ES] stop={stop_reason}; generations={generations}; "
          f"evaluations={evals}/{max_evals}; best_loss={best_f:.6g}", flush=True)
    return best_x, best_f, evals


@dataclass(frozen=True)
class OptimizationCoordinate:
    """Physical value -> optional nonlinear transform -> scaled CMA coordinate."""
    name: str
    kind: str
    center: float
    scale: float
    lower: float | None
    upper: float | None
    log_reference: float = 1.0

    def forward(self, value: float) -> float:
        value = float(value)
        if self.kind == "log":
            value = math.log(value)
        elif self.kind == "log1p":
            value = math.log1p(value / self.log_reference)
        return (value - self.center) / self.scale

    def inverse(self, x: float) -> float:
        # Clip only as a floating-point safety guard, not as search bound handling.
        lo, hi = self.bounds()
        if lo is not None:
            x = max(lo, x)
        if hi is not None:
            x = min(hi, x)
        if lo is not None and x == lo:
            return float(self.lower)
        if hi is not None and x == hi:
            return float(self.upper)
        v = self.center + self.scale * float(x)
        if self.kind == "log":
            return math.exp(v)
        if self.kind == "log1p":
            return self.log_reference * math.expm1(v)
        return v

    def bounds(self) -> tuple[float | None, float | None]:
        return (
            self.forward(self.lower) if self.lower is not None else None,
            self.forward(self.upper) if self.upper is not None else None,
        )


def build_normalized_coordinates(active_params, param_constraints, mechanisms):
    """Use numerical scales, not new biological bounds or priors.

    Bounded positive parameters span six optimizer units in log space.
    Nonnegative crowding with a zero bound uses log1p so zero is representable.
    Beta scales reflect the existing form-specific initialization ranges.
    With sigma=0.5, leaf_offset has an initial physical SD of 50 units.
    """
    coords = []
    defaults = default_parameter_values()
    for name in active_params:
        c = param_constraints.get(name, ParameterConstraint())
        lo, hi = c.lower, c.upper
        if lo is not None and hi is not None and lo >= hi:
            raise ValueError(f"Active parameter {name} needs lower < upper; disable fixed parameters instead.")
        process = "survival" if name.endswith("survival") else "reproduction"
        crowd_form = getattr(mechanisms, f"crowding_{process}_form", "linear")
        radial_form = getattr(mechanisms, f"spatial_{process}_form", "linear")
        kind = "linear"
        reference = {"quadratic": 1e-7, "hill": 1e-3}.get(crowd_form, 1e-4)
        positive = name.startswith(("h_", "crowd_half_", "crowd_hill_", "k_crowd_"))
        if positive and lo is not None and lo >= 0:
            if name.startswith("k_crowd_") and lo <= 1e-12:
                kind = "log1p"
            elif lo > 0:
                kind = "log"
            else:
                kind = "log1p"
        def transform(v):
            if kind == "log":
                return math.log(v)
            if kind == "log1p":
                return math.log1p(v / reference)
            return float(v)
        if kind != "linear":
            if lo is not None and hi is not None:
                a, b = transform(lo), transform(hi)
                center, scale = (a + b) / 2.0, (b - a) / 6.0
            else:
                center, scale = transform(max(defaults[name], lo or 0.0)), 1.0
        elif name == "leaf_offset":
            center, scale = 0.0, 100.0
        elif name.startswith("beta2_"):
            center, scale = 0.0, 0.01
        elif name.startswith("beta_"):
            center = 0.0
            scale = {"linear": 0.1, "quadratic": 0.01, "exponential": 1.0,
                     "full_quadratic": 0.1, "radial_hinge": 0.1}.get(radial_form, 2.5)
        elif lo is not None and hi is not None:
            center, scale = (lo + hi) / 2.0, (hi - lo) / 6.0
        else:
            center, scale = defaults[name], max(abs(defaults[name]), 1.0)
        coords.append(OptimizationCoordinate(name, kind, center, scale, lo, hi, reference))
    return coords


def build_projection_functions(active_params, template_params,
                               param_constraints=None, mechanisms=None):
    """Return projections, decoder, encoder, native bounds and coordinate metadata."""
    param_constraints = param_constraints or {}
    coords = build_normalized_coordinates(active_params, param_constraints, mechanisms)
    limits = [c.bounds() for c in coords]
    bounds = [[lo for lo, _ in limits], [hi for _, hi in limits]]
    def project_vec(x):
        x = np.asarray(x, dtype=float).copy()
        if x.shape != (len(coords),) or not np.isfinite(x).all():
            raise ValueError("Invalid optimization vector")
        for i, (lo, hi) in enumerate(limits):
            if lo is not None:
                x[i] = max(lo, x[i])
            if hi is not None:
                x[i] = min(hi, x[i])
        return x
    def x_to_model_params(x):
        x = project_vec(x)
        return vector_to_params(np.array([c.inverse(v) for c, v in zip(coords, x)]),
                                template_params, active_params, param_constraints)
    def params_to_x(params):
        return project_vec(np.array([c.forward(apply_parameter_constraint(c.name, params[c.name],
                                   param_constraints)) for c in coords], dtype=float))
    return project_vec, x_to_model_params, params_to_x, bounds, coords

def sample_training_subset(df: pd.DataFrame, percent: float, with_replacement: bool, rng: random.Random) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    frac = max(0.0, min(100.0, float(percent))) / 100.0
    if frac <= 0.0:
        raise ValueError("train_percent must be > 0")
    n_total = len(df)
    n_take = max(1, int(math.ceil(frac * n_total)))
    if with_replacement:
        idx = [rng.randrange(n_total) for _ in range(n_take)]
    else:
        if n_take >= n_total:
            idx = list(range(n_total))
            rng.shuffle(idx)
        else:
            idx = rng.sample(range(n_total), n_take)
    subset = df.iloc[idx].copy().reset_index(drop=True)
    return subset


def run_one_fit_set(set_idx: int,
                    base_config: configparser.ConfigParser,
                    run_settings: RunSettings,
                    full_training_df: pd.DataFrame,
                    site_list: list[str],
                    master_rng: random.Random):
    output_root = Path(run_settings.paths.output_dir).resolve()
    run_group_root = output_root / run_settings.paths.subdir
    run_group_root.mkdir(parents=True, exist_ok=True)
    # One sampled training subset per set, shared across all sites.
    set_seed = master_rng.randrange(0, 2**31 - 1)
    set_rng = random.Random(set_seed)
    # Every candidate in this fitting set uses exactly the same stochastic
    # realizations. Final full-output simulations use a separate fixed seed so
    # they provide an independent reproducible check of the selected parameters.
    optimization_model_seed = set_rng.randrange(0, 2**31 - 1)
    final_model_seed = set_rng.randrange(0, 2**31 - 1)
    sampled_training_df = sample_training_subset(
        full_training_df,
        percent=run_settings.resampling.train_percent,
        with_replacement=run_settings.resampling.sample_with_replacement,
        rng=set_rng,
    )
    tiller_count_diameter_path = Path(
        run_settings.paths.tiller_count_diameter_csv
    )
    if not tiller_count_diameter_path.exists():
        raise FileNotFoundError(
            f"Tiller count/diameter data not found: {tiller_count_diameter_path}"
        )
    tiller_count_diameter_data = pd.read_csv(tiller_count_diameter_path)
    required_count_columns = {"d", "N_alive"}
    missing_count_columns = required_count_columns.difference(
        tiller_count_diameter_data.columns
    )
    if missing_count_columns:
        raise ValueError(
            "Tiller count/diameter data is missing columns: "
            + ", ".join(sorted(missing_count_columns))
        )
    for site in site_list:
        print("\n====================================")
        print(f"   SET {set_idx:03d} | PARAMETERIZING SITE: {site}")
        print("====================================\n")
        if site == "ALL":
            training_data = sampled_training_df.copy()
            site_tag = "ALL"
        else:
            training_data = sampled_training_df[sampled_training_df["site"] == site].copy()
            site_tag = str(site)
        if training_data.empty:
            print(f"[set {set_idx:03d}] site {site_tag} has no sampled rows, skipping")
            continue
        training_data["field_davg"] = pd.to_numeric(training_data["diam"], errors="coerce")
        training_diameters = training_data["field_davg"].dropna().values
        if training_diameters.size == 0:
            print(f"[set {set_idx:03d}] site {site_tag} has no valid diam values, skipping")
            continue
        # NEW OUTPUT STRUCTURE:
        #   <output_root>/<subdir>/<site>/set_001/
        site_root = run_group_root / site_tag
        set_root = site_root / f"set_{set_idx:03d}"
        set_root.mkdir(parents=True, exist_ok=True)
        run_param_file = set_root / "parameters.txt"
        run_config_snapshot = set_root / "config_snapshot.ini"
        sampled_training_csv = set_root / "sampled_training_data.csv"
        sampled_training_meta_csv = set_root / "sampled_training_metadata.csv"
        count_diameter_snapshot_csv = set_root / "tiller_count_diameter_data.csv"
        sampled_training_df.to_csv(sampled_training_csv, index=False)
        tiller_count_diameter_data.to_csv(
            count_diameter_snapshot_csv,
            index=False,
        )
        # Separate optimizer RNGs from the sampled training data and C++ RNGs.
        # Separate initialization and CMA-ES seeds for reproducible fitting.
        initialization_seed = set_rng.randrange(1, 2**31 - 1)
        cma_seed = set_rng.randrange(1, 2**31 - 1)
        initialization_rng = random.Random(initialization_seed)
        pd.DataFrame([{
            "set_idx": set_idx,
            "initialization_seed": initialization_seed,
            "cma_seed": cma_seed,
            "normalize_coordinates": True,
            "site": site_tag,
            "seed": set_seed,
            "optimization_model_seed": optimization_model_seed,
            "final_model_seed": final_model_seed,
            "n_rows_sampled": len(sampled_training_df),
            "n_rows_site_training": len(training_data),
            "n_rows_full": len(full_training_df),
            "train_percent": run_settings.resampling.train_percent,
            "sample_with_replacement": run_settings.resampling.sample_with_replacement,
        }]).to_csv(sampled_training_meta_csv, index=False)
        config_for_run = configparser.ConfigParser()
        for sec in base_config.sections():
            config_for_run[sec] = dict(base_config[sec])
        if config_for_run.has_option("Paths", "param_file"):
            config_for_run.remove_option("Paths", "param_file")
        config_for_run.set("Paths", "output_dir", str(set_root))
        config_for_run.set("Paths", "training_csv", str(sampled_training_csv))
        config_for_run.set(
            "Paths",
            "tiller_count_diameter_csv",
            str(count_diameter_snapshot_csv),
        )
        if not config_for_run.has_section("Optimization"):
            config_for_run.add_section("Optimization")
        # Obsolete input switches are ignored; the snapshot records actual behavior.
        for obsolete in ("normalize_coordinates", "optimize_log_space", "step_frac", "step_abs", "init_log10_span"):
            config_for_run.remove_option("Optimization", obsolete)
        config_for_run.set("Optimization", "normalize_coordinates", "true")
        config_for_run.set("Optimization", "optimize_log_space", "true")
        config_for_run.set("Optimization", "cma_sigma", str(run_settings.optimization.cma_sigma))
        config_for_run.set("Optimization", "cma_patience", str(run_settings.optimization.cma_patience))
        if not config_for_run.has_section("Constraints"):
            config_for_run.add_section("Constraints")
        for name in ("spatial_reproduction_weight", "spatial_mortality_weight"):
            config_for_run.set("Constraints", name, str(getattr(run_settings.constraints, name)))
        config_for_run.set("Tussock Model", "write_yearly_during_optimization", str(
            config_for_run.getboolean("Tussock Model", "write_yearly_during_optimization", fallback=False)).lower())
        if not config_for_run.has_section("Plotting"):
            config_for_run.add_section("Plotting")
        config_for_run.set("Plotting", "plot_every", str(run_settings.plotting.plot_every))
        write_config_snapshot(config_for_run, run_config_snapshot)
        template_params = initialize_random_parameter_file(
            run_param_file,
            run_settings.active_params,
            run_settings.param_constraints,
            mechanisms=run_settings.mechanisms,
            rng=initialization_rng,
        )
        axis_limits = fixed_axis_limits_from_observed(training_diameters, bins=30)
        project_vec, x_to_model_params, params_to_x, cma_bounds, coordinates = build_projection_functions(
            run_settings.active_params,
            template_params,
            run_settings.param_constraints,
            run_settings.mechanisms,
        )
        if coordinates:
            pd.DataFrame([dict(name=c.name, transform=c.kind, center=c.center,
                               scale=c.scale, log_reference=c.log_reference,
                               physical_lower=c.lower, physical_upper=c.upper,
                               optimizer_lower=c.bounds()[0], optimizer_upper=c.bounds()[1])
                          for c in coordinates]).to_csv(set_root / "optimization_coordinates.csv", index=False)
        cpp_outdir = set_root / "simulation_outputs"
        cpp_outdir.mkdir(parents=True, exist_ok=True)
        frames_dir = set_root / "mean_diameter_frames"
        opt_csv_path = set_root / "optimization_results.csv"
        pop_csv_path = set_root / "population_results.csv"
        for p in (opt_csv_path, pop_csv_path):
            if p.exists():
                p.unlink()
        eval_label = 0
        frame_labels = []
        best_seen = {"loss": float("inf"), "params": None}
        def objective_vec(x: np.ndarray) -> float:
            nonlocal eval_label
            eval_label += 1
            x = project_vec(x)
            params = x_to_model_params(x)
            write_parameter_file(params, run_param_file)
            write_parameter_snapshot(params, set_root)
            if (run_settings.constraints.spatial_reproduction_weight > 0.0
                    or run_settings.constraints.spatial_mortality_weight > 0.0):
                # Never score stale spatial summaries left over from a candidate.
                for old_summary in (cpp_outdir / "summaries").glob("summary_*.csv"):
                    old_summary.unlink()
            tussock_model(
                config_path=run_config_snapshot,
                output_dir=cpp_outdir,
                output_mode="summary",
                project_root=run_settings.project_root,
                simulation_seed=optimization_model_seed,
            )
            loss, loss_components = diameter_objective(
                sim_outdir=cpp_outdir,
                num_sims=int(base_config.get("Tussock Model", "nsims")),
                iteration_label=eval_label,
                training_data=training_data,
                tiller_count_diameter_data=tiller_count_diameter_data,
                frames_dir=frames_dir,
                axis_limits=axis_limits,
                constraints=run_settings.constraints,
                plotting=run_settings.plotting,
            )
            if (
                run_settings.plotting.plot_every
                and run_settings.plotting.plot_every > 0
                and eval_label % run_settings.plotting.plot_every == 0
            ):
                frame_labels.append(eval_label)
            write_optimization_results(
                params,
                run_settings.active_params,
                loss,
                eval_label,
                opt_csv_path,
                loss_components=loss_components,
            )
            sim_df = read_sim_summaries(
                cpp_outdir,
                num_sims=int(base_config.get("Tussock Model", "nsims")),
            )
            write_population_results(
                sim_df,
                eval_label,
                pop_csv_path,
                run_settings.constraints.overgrown_radius_threshold,
            )
            if loss < best_seen["loss"]:
                best_seen["loss"] = loss
                best_seen["params"] = OrderedDict(params)
            return loss
        if len(run_settings.active_params) == 0:
            loss_trial = objective_vec(np.array([], dtype=float))
            best_seen["loss"] = loss_trial
            best_seen["params"] = OrderedDict(template_params)
        else:
            best_init_loss = float("inf")
            best_init_params = OrderedDict(template_params)
            for _ in range(min(max(1, run_settings.optimization.n_init), max(1, run_settings.optimization.max_evals))):
                trial_params = random_initial_parameters(
                    run_settings.active_params,
                    run_settings.param_constraints,
                    mechanisms=run_settings.mechanisms,
                    rng=initialization_rng,
                )
                x_trial = project_vec(params_to_x(trial_params))
                loss_trial = objective_vec(x_trial)
                if loss_trial < best_init_loss:
                    best_init_loss = loss_trial
                    best_init_params = OrderedDict(trial_params)
            x0 = project_vec(params_to_x(best_init_params))
            sigma0 = run_settings.optimization.cma_sigma
            remaining_budget = max(0, run_settings.optimization.max_evals - eval_label)
            if remaining_budget > 0 and x0.size > 0:
                best_x, _, _ = pycma_optimize(
                    objective_vec,
                    x0,
                    sigma0,
                    remaining_budget,
                    run_settings.optimization.tol_f,
                    run_settings.optimization.tol_x,
                    project_vec,
                    run_settings.optimization.cma_popsize,
                    run_settings.optimization.cma_patience,
                    bounds=cma_bounds,
                    seed=cma_seed,
                    initial_loss=best_init_loss,
                )
                if best_seen["params"] is None:
                    best_seen["params"] = x_to_model_params(best_x)
        final_params = (
            best_seen["params"]
            if best_seen["params"] is not None
            else OrderedDict(template_params)
        )
        print(f"[set {set_idx:03d} | {site_tag}] best loss: {best_seen['loss']:.6g}")
        for k in run_settings.active_params:
            print(f"  {k}={final_params[k]}")
        write_parameter_file(final_params, run_param_file)
        write_parameter_snapshot(final_params, set_root)
        final_sims_dir = set_root / "final_sims"
        final_sims_dir.mkdir(parents=True, exist_ok=True)
        tussock_model(
            config_path=run_config_snapshot,
            output_dir=final_sims_dir,
            output_mode="full",
            project_root=run_settings.project_root,
            simulation_seed=final_model_seed,
        )
        final_summary_df = read_sim_summaries(
            final_sims_dir,
            num_sims=int(base_config.get("Tussock Model", "nsims")),
        )
        final_pop_csv_path = set_root / "final_population_results.csv"
        if final_pop_csv_path.exists():
            final_pop_csv_path.unlink()
        write_population_results(
            final_summary_df,
            eval_label,
            final_pop_csv_path,
            run_settings.constraints.overgrown_radius_threshold,
        )
        if run_settings.plotting.plot_every and run_settings.plotting.plot_every > 0:
            animate_fitting(
                frames_dir,
                frame_labels,
                set_root / "diameter_dist_fitting.gif",
            )
        print(f"Completed site {site_tag}, set {set_idx:03d}")


def main():
    args = parse_args()
    combined_config, run_settings = load_combined_config(args.config, cli_sites=args.sites)
    full_training_df = pd.read_csv(run_settings.paths.training_csv)
    if run_settings.sites is None:
        site_list = ["ALL"]
    elif len(run_settings.sites) == 1 and run_settings.sites[0].lower() == "all":
        site_list = sorted(full_training_df["site"].dropna().unique())
    else:
        site_list = run_settings.sites
    output_root = Path(run_settings.paths.output_dir).resolve()
    group_root = output_root / run_settings.paths.subdir
    group_root.mkdir(parents=True, exist_ok=True)
    seed = run_settings.resampling.random_seed
    if seed is None:
        seed = random.randrange(0, 2**31 - 1)
    master_rng = random.Random(seed)
    pd.DataFrame([{
        "master_seed": seed,
        "common_random_numbers": True,
        "n_sets": run_settings.resampling.n_sets,
        "train_percent": run_settings.resampling.train_percent,
        "sample_with_replacement": run_settings.resampling.sample_with_replacement,
        "subdir": run_settings.paths.subdir,
        "output_root": str(output_root),
        "output_structure": "<output_root>/<subdir>/<site>/set_###",
    }]).to_csv(group_root / "run_manifest.csv", index=False)
    for set_idx in range(1, run_settings.resampling.n_sets + 1):
        run_one_fit_set(
            set_idx=set_idx,
            base_config=combined_config,
            run_settings=run_settings,
            full_training_df=full_training_df,
            site_list=site_list,
            master_rng=master_rng,
        )
    print("All sets done.")
if __name__ == "__main__":
    main()
