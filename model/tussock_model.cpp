#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <limits.h>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <deque>
#if defined(__linux__)
#include <unistd.h>
#endif
#include "tussock_model.h"

static std::mutex g_print_mutex;
static constexpr int DISABLE_REPRO = 0;

static std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static std::uint64_t read_base_seed() {
    const char* raw = std::getenv("TUSSOCK_BASE_SEED");
    if (raw != nullptr && *raw != '\0') {
        try {
            std::size_t used = 0;
            const std::string value_text(raw);
            const std::uint64_t value = std::stoull(value_text, &used, 10);
            if (used == value_text.size()) return value;
        } catch (...) {
        }
    }
    return static_cast<std::uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count()
    );
}

static inline std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) a++;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) b--;
    return s.substr(a, b - a);
}

static inline double clamp01(double p) { return std::max(0.0, std::min(1.0, p)); }
static inline double logistic(double z) {
    if (z >= 0.0) {
        const double ez = std::exp(-z);
        return 1.0 / (1.0 + ez);
    }
    const double ez = std::exp(z);
    return ez / (1.0 + ez);
}

static inline double clamp(double x, double lo, double hi) { return std::max(lo, std::min(hi, x)); }
static double vector_quantile(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    q = std::max(0.0, std::min(1.0, q));
    std::sort(values.begin(), values.end());
    if (values.size() == 1) return values[0];
    const double index = q * static_cast<double>(values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(index));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(index));
    const double fraction = index - static_cast<double>(lo);
    return values[lo] * (1.0 - fraction) + values[hi] * fraction;
}

static double calculate_robust_tussock_diameter(
    const std::vector<Tiller>& tillers,
    double lower_q = 0.025,
    double upper_q = 0.975
) {
    std::vector<double> x_lower_edges;
    std::vector<double> x_upper_edges;
    std::vector<double> y_lower_edges;
    std::vector<double> y_upper_edges;
    x_lower_edges.reserve(tillers.size());
    x_upper_edges.reserve(tillers.size());
    y_lower_edges.reserve(tillers.size());
    y_upper_edges.reserve(tillers.size());
    for (const auto& t : tillers) {
        const double r = t.getEffectiveFootprintRadius();
        x_lower_edges.push_back(t.getX() - r);
        x_upper_edges.push_back(t.getX() + r);
        y_lower_edges.push_back(t.getY() - r);
        y_upper_edges.push_back(t.getY() + r);
    }
    if (tillers.empty()) return 0.0;
    const double width_x =
        vector_quantile(x_upper_edges, upper_q)
        - vector_quantile(x_lower_edges, lower_q);
    const double width_y =
        vector_quantile(y_upper_edges, upper_q)
        - vector_quantile(y_lower_edges, lower_q);
    return 0.5 * (
        std::max(0.0, width_x)
        + std::max(0.0, width_y)
    );
}

static std::filesystem::path get_project_root() {
    try {
#if defined(__linux__)
        char buf[PATH_MAX];
        ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
        if (len > 0) {
            buf[len] = '\0';
            std::filesystem::path exe_path = std::filesystem::canonical(std::filesystem::path(buf));
            return exe_path.parent_path().parent_path();
        }
#endif
        return std::filesystem::current_path();
    } catch (...) {
        return std::filesystem::current_path();
    }
}

std::string ini_get(const std::string& ini_path,
                    const std::string& wanted_section,
                    const std::string& wanted_key,
                    const std::string& fallback) {
    std::ifstream in(ini_path);
    if (!in.is_open()) return fallback;
    std::string line, current_section;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty() || line[0] == ';' || line[0] == '#') continue;
        if (line.front() == '[' && line.back() == ']') {
            current_section = trim(line.substr(1, line.size() - 2));
            continue;
        }
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = trim(line.substr(0, eq));
        std::string val = trim(line.substr(eq + 1));
        if (current_section == wanted_section && key == wanted_key) {
            return val.empty() ? fallback : val;
        }
    }
    return fallback;
}

static bool ini_get_bool(const std::string& ini_path,
                         const std::string& section,
                         const std::string& key,
                         bool fallback) {
    std::string v = ini_get(ini_path, section, key, fallback ? "true" : "false");
    std::string lv = trim(v);
    std::transform(lv.begin(), lv.end(), lv.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    return (lv == "1" || lv == "true" || lv == "yes" || lv == "on");
}

double calculater0(const Tiller& tiller) {
    return std::sqrt(tiller.getX() * tiller.getX() + tiller.getY() * tiller.getY());
}

// Event ranks are diagnostics only: no change to probabilities, RNG, or geometry.
// For each annual risk set, 0 = innermost and 1 = outermost. Ties use midranks.
// Ten eligible tillers is a numerical/interpretive guard, not a fitted prior.
static constexpr std::size_t MIN_SPATIAL_RISK_SET = 10;
using RadialEvent = std::pair<double, bool>;
struct RadialEventSummary {
    double rank_sum = 0.0;
    long long n_events = 0;
    void accumulate(std::vector<RadialEvent>& risk_set) {
        const std::size_t n = risk_set.size();
        if (n < MIN_SPATIAL_RISK_SET) return;
        if (std::none_of(risk_set.begin(), risk_set.end(),
                         [](const RadialEvent& e) { return e.second; })) return;
        // Reject the whole annual risk set if any coordinate is invalid.
        if (std::any_of(risk_set.begin(), risk_set.end(),
                        [](const RadialEvent& e) { return !std::isfinite(e.first); })) return;
        std::sort(risk_set.begin(), risk_set.end(),
                  [](const RadialEvent& a, const RadialEvent& b) { return a.first < b.first; });
        for (std::size_t i = 0; i < n;) {
            std::size_t j = i + 1;
            while (j < n && risk_set[j].first == risk_set[i].first) ++j;
            const double q = 0.5 * (static_cast<double>(i) + static_cast<double>(j - 1))
                             / static_cast<double>(n - 1);
            long long events = 0;
            for (std::size_t k = i; k < j; ++k) events += risk_set[k].second;
            rank_sum += q * static_cast<double>(events);
            n_events += events;
            i = j;
        }
    }
    double mean() const {
        return n_events > 0 ? rank_sum / static_cast<double>(n_events) : std::nan("");
    }
};

static inline std::uint64_t cell_key(int cx, int cy) {
    return (
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(cx)) << 32
    ) | static_cast<std::uint32_t>(cy);
}

struct OverlapStats {
    int passes = 0;
    long long candidates = 0;
    long long overlapped = 0;
    long long scored_moves = 0;
    long long angular_searches = 0;
    long long expanded_searches = 0;
    long long z_adjusts = 0;
    double max_penetration = 0.0;
    double mean_net_displacement_cm = 0.0;
    bool stopped_by_mean_displacement = false;
    double ms = 0.0;
};

struct MechanismConfig {
    bool use_crowding_survival = false;
    bool use_crowding_reproduction = false;
    double crowding_radius_cm = 2.0;
    std::string spatial_survival_form = "none";
    std::string spatial_reproduction_form = "none";
    // H3 crowding-shape models. Supported values:
    // none, linear, quadratic, hinge, hill.
    std::string crowding_survival_form = "linear";
    std::string crowding_reproduction_form = "linear";
    std::string reproduction_cost_form = "none";
};

struct ModelParams {
    // Radial effects are additive on the IPM linear-predictor (logit) scale.
    // beta and beta2 may be positive or negative. h is a positive fitted
    // distance scale for log, saturating, exponential, Gaussian and hinge forms.
    //
    // Crowding effects are also additive on the logit scale. With the default
    // linear crowding form, k_crowd >= 0 and each additional living neighbor
    // contributes -k_crowd to the linear predictor relative to a reference
    // density. Each additional neighbor multiplies odds by exp(-k_crowd).
    double beta_survival = 0.0;
    double beta2_survival = 0.0;
    double h_survival = 5.0;
    double beta_reproduction = 0.0;
    double beta2_reproduction = 0.0;
    double h_reproduction = 5.0;
    double k_crowd_survival = 0.0;
    double k_crowd_reproduction = 0.0;
    // Hinge crowding threshold, in living neighbors inside crowding_radius_cm.
    double crowd_threshold_survival = 5.0;
    double crowd_threshold_reproduction = 5.0;
    // Hill half-saturation (neighbor count) and Hill exponent.
    double crowd_half_survival = 5.0;
    double crowd_half_reproduction = 5.0;
    double crowd_hill_survival = 2.0;
    double crowd_hill_reproduction = 2.0;
    double leaf_offset = 0.0;
    double reproduction_cost = 0.0;
};

struct SimSummary {
    int sim_id = -1;
    int final_t = -1;
    double final_diameter = 0.0;
    int alive_y = -1;
    double rmax_y = 0.0;
    int overflow_t = -1;
    int extinct_t = -1;
    int missing_year = 1;
    int alive_final = 0;
    double leafarea_mean_y = std::nan("");
    long long cumulative_births = 0;
    long long cumulative_deaths = 0;
    long long cumulative_tillers_created = 1;
    double mean_reproduction_probability = std::nan("");
};

struct RuntimeConfig {
    std::filesystem::path config_path;
    std::filesystem::path project_root;
    std::filesystem::path config_dir;
    std::filesystem::path output_root;
    std::filesystem::path param_file_path;
    int constraint_year = 25;
    int alive_overflow_threshold = 600;
};

static RuntimeConfig load_runtime_config(const std::string& config_path_raw) {
    RuntimeConfig rc;
    rc.project_root = get_project_root();
    std::filesystem::path config_path = std::filesystem::path(config_path_raw);
    if (config_path.is_relative()) config_path = rc.project_root / config_path;
    rc.config_path = std::filesystem::weakly_canonical(config_path);
    rc.config_dir = rc.config_path.parent_path();
    std::string output_dir_raw = ini_get(rc.config_path.string(), "Paths", "output_dir", "parameterization_outputs");
    std::filesystem::path output_root = std::filesystem::path(output_dir_raw);
    if (output_root.is_relative()) output_root = rc.config_dir / output_root;
    rc.output_root = output_root;
    rc.param_file_path = rc.output_root / "parameters.txt";
    rc.constraint_year = std::stoi(ini_get(rc.config_path.string(), "Constraints", "constraint_year", "25"));
    rc.alive_overflow_threshold = std::stoi(ini_get(rc.config_path.string(), "Constraints", "alive_overflow_threshold", "600"));
    return rc;
}

// One reusable workspace per worker thread. The spatial grid is a snapshot
// of positions at the start of each pass, exactly as in the original solver.
struct OverlapCell {
    int x, y;
    int head = -1;
    int neighbor_heads[9];
    int neighbor_count = 0;
    int tree_root = -1;
};

// Ordered spatial hierarchy: leaf blocks retain the original descending
// tiller-index order. Bounds expand immediately when a tiller moves.
// Receives only mechanically active footprints from the annual simulation.
struct ContactNode {
    double xmin, xmax, ymin, ymax;
    int begin, end, parent, left = -1, right = -1;
};

struct ResistanceNeighbor {
    double x, y, allowed, allowed2;
};

struct OverlapWorkspace {
    std::vector<double> radii, pass_x, pass_y, live_x, live_y;
    std::vector<int> next_in_cell, cell_x, cell_y, cell_id, dense_grid;
    std::vector<OverlapCell> cells;
    std::vector<ContactNode> contact_nodes;
    std::vector<int> contact_order, contact_leaf;
    std::vector<ResistanceNeighbor> resistance_i, resistance_j;
    std::unordered_map<std::uint64_t, int> sparse_grid;
};

// Experimental global relaxation: squared nominal excess overlap + annual
// displacement penalty. No attraction or prescribed radial direction.
// Default solver for the collective-energy parameterization experiment.
static void collectiveEnergy(std::vector<Tiller>& tillers, OverlapStats& stats, bool tight = false) {
    const auto start = std::chrono::steady_clock::now();
    const int n = static_cast<int>(tillers.size());
    stats = OverlapStats{};
    if (n < 2) return;
    constexpr double lambda = 0.10, contact_tol = 0.01;
    const double mean_tol = tight ? 0.001 : 0.01;
    const int pass_limit = tight ? 100 : 25;
    std::vector<double> x(n), y(n), r(n), x0(n), y0(n), gx(n), gy(n), tx(n), ty(n);
    std::vector<int> cx(n), cy(n), next(n), heads;
    std::unordered_map<std::uint64_t,int> sparse;
    double cell = 0.0; int active = 0;
    for(int i=0;i<n;++i){x[i]=x0[i]=tillers[i].getX();y[i]=y0[i]=tillers[i].getY();r[i]=tillers[i].getRadius();cell=std::max(cell,2*r[i]);active+=r[i]>0;}
    if(cell<=0 || active<2) return;
    // Use a smooth squared hinge, permitting the existing 0.1 mm residual
    // beyond the nominal 10% overlap, including in the line-search objective.
    auto evaluate = [&](const std::vector<double>& px,const std::vector<double>& py,bool gradient,long long& contacts){
        int loX=INT_MAX,hiX=INT_MIN,loY=INT_MAX,hiY=INT_MIN;
        for(int i=0;i<n;++i){cx[i]=int(std::floor(px[i]/cell));cy[i]=int(std::floor(py[i]/cell));loX=std::min(loX,cx[i]);hiX=std::max(hiX,cx[i]);loY=std::min(loY,cy[i]);hiY=std::max(hiY,cy[i]);}
        const long long w=1LL+hiX-loX,h=1LL+hiY-loY;
        const bool dense=w>0 && h>0 && w<=1000000 && h<=1000000/w;
        if(dense)heads.assign(w*h,-1);else sparse.clear();
        for(int i=0;i<n;++i){if(r[i]<=0)continue; if(dense){auto k=(cy[i]-loY)*w+cx[i]-loX;next[i]=heads[k];heads[k]=i;}else{auto q=sparse.emplace(cell_key(cx[i],cy[i]),-1);next[i]=q.first->second;q.first->second=i;}}
        if(gradient){std::fill(gx.begin(),gx.end(),0.0);std::fill(gy.begin(),gy.end(),0.0);}
        double energy=0;contacts=0;
        for(int i=0;i<n;++i){if(r[i]<=0)continue;
            const double ax=px[i]-x0[i],ay=py[i]-y0[i];energy+=lambda*(ax*ax+ay*ay);if(gradient){gx[i]=2*lambda*ax;gy[i]=2*lambda*ay;}
        }
        for(int i=0;i<n;++i){if(r[i]<=0)continue;
            for(int a=-1;a<=1;++a)for(int b=-1;b<=1;++b){const int u=cx[i]+a,v=cy[i]+b;int j=-1;
                if(dense){if(u<loX||u>hiX||v<loY||v>hiY)continue;j=heads[(v-loY)*w+u-loX];}
                else{auto it=sparse.find(cell_key(u,v));if(it!=sparse.end())j=it->second;}
                for(;j>i;j=next[j]){++stats.candidates;const double allowed=0.9*(r[i]+r[j])-contact_tol;if(allowed<=0)continue;
                    const double dx=px[j]-px[i],dy=py[j]-py[i],d2=dx*dx+dy*dy;if(d2>=allowed*allowed)continue;
                    const double d=std::sqrt(d2),e=allowed-d;energy+=e*e;++contacts;
                    if(gradient){double ux,uy;if(d<1e-12){double a0=2.39996322972865332*(i+j+1);ux=std::cos(a0);uy=std::sin(a0);}else{ux=dx/d;uy=dy/d;}
                        const double fx=2*e*ux,fy=2*e*uy;gx[i]+=fx;gy[i]+=fy;gx[j]-=fx;gy[j]-=fy;
                        stats.max_penetration=std::max(stats.max_penetration,r[i]+r[j]-d);
                    }
                }
            }
        }
        return energy;
    };
    double step=0.25;
    for(int pass=0;pass<pass_limit;++pass){long long contacts=0;const double energy=evaluate(x,y,true,contacts);stats.passes=pass+1;stats.overlapped+=contacts;
        if(!contacts)break;
        double g2=0,maxg=0;for(int i=0;i<n;++i){double z=gx[i]*gx[i]+gy[i]*gy[i];g2+=z;maxg=std::max(maxg,z);}
        if(g2<=1e-24)break;
        double a=std::min(step,0.15/std::sqrt(maxg));bool accepted=false;
        for(int trial=0;trial<15;++trial){for(int i=0;i<n;++i){tx[i]=x[i]-a*gx[i];ty[i]=y[i]-a*gy[i];}long long trial_contacts=0;double e=evaluate(tx,ty,false,trial_contacts);++stats.scored_moves;
            if(e<=energy-1e-4*a*g2){accepted=true;break;}a*=0.5;
        }
        if(!accepted)break;
        double sum=0;for(int i=0;i<n;++i)if(r[i]>0)sum+=std::hypot(tx[i]-x[i],ty[i]-y[i]);
        x.swap(tx);y.swap(ty);step=std::min(0.5,a*1.25);stats.mean_net_displacement_cm=sum/active;
        if(stats.mean_net_displacement_cm<=mean_tol){stats.stopped_by_mean_displacement=true;break;}
    }
    for(int i=0;i<n;++i)tillers[i].translate(x[i]-x0[i],y[i]-y0[i]);
    stats.ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
}

void resolveOverlaps(std::vector<Tiller>& tillers, OverlapStats& stats) {
    const char* collective_env = std::getenv("TUSSOCK_COLLECTIVE_MODE");
    const std::string collective_mode = collective_env ? collective_env : "energy";
    if (collective_mode == "energy" || collective_mode == "energy_tight") { collectiveEnergy(tillers, stats, collective_mode == "energy_tight"); return; }
    const bool collective_angular = collective_mode == "angular";

    const auto t0 = std::chrono::high_resolution_clock::now();
    stats = OverlapStats{};
    const int n = static_cast<int>(tillers.size());
    if (n < 2) {
        stats.ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t0).count();
        return;
    }
    constexpr int MAX_PASSES = 25;
    // Permit overlap up to 10% of the combined effective radii.
    constexpr double RELATIVE_OVERLAP_TOLERANCE = 0.10;
    constexpr double MIN_SEPARATION_FRACTION = 1.0 - RELATIVE_OVERLAP_TOLERANCE;
    constexpr double STIFFNESS = 0.95;
    // Experimental modes, independent switches for matched benchmarks.
    const char* gradient_env = std::getenv("TUSSOCK_GRADIENT_SEARCH");
    const bool gradient_search = gradient_env && std::string(gradient_env) == "1";
    const char* stiffness_env = std::getenv("TUSSOCK_ADAPTIVE_STIFFNESS");
    const bool adaptive_stiffness = !stiffness_env || std::string(stiffness_env) == "1";
    // Absolute residual penetration tolerance beyond the nominal 10% overlap.
    constexpr double CONVERGENCE_TOLERANCE_CM = 0.01; // 0.1 mm
    // Stop when the mean magnitude of the net displacement over one full
    // pass is at most 0.1 mm. Retired footprints never enter this solver.
    constexpr double MEAN_DISPLACEMENT_TOLERANCE_CM = 0.01;
    // Set to 1 to recover the previous ordered solver's stopping rule.
    const char* disable_mean_stop = std::getenv("TUSSOCK_DISABLE_MEAN_STOP");
    const bool use_mean_stop = !(disable_mean_stop &&
                                 std::string(disable_mean_stop) == "1");
    constexpr double EPS_D2 = 1e-24;
    // Bound dense allocation; sparse or unusually wide grids use hashing.
    constexpr std::size_t MAX_DENSE_CELLS = 1024 * 1024;
    static thread_local OverlapWorkspace ws;
    const auto count = static_cast<std::size_t>(n);
    ws.radii.resize(count);
    ws.pass_x.resize(count);
    ws.pass_y.resize(count);
    ws.live_x.resize(count);
    ws.live_y.resize(count);
    ws.next_in_cell.resize(count);
    ws.cell_x.resize(count);
    ws.cell_y.resize(count);
    ws.cell_id.resize(count);
    ws.cells.reserve(count);
    ws.contact_order.reserve(count);
    ws.contact_nodes.reserve(count);
    ws.contact_leaf.resize(count);
    auto& radii = ws.radii;
    auto& live_x = ws.live_x;
    auto& live_y = ws.live_y;
    auto& next_in_cell = ws.next_in_cell;
    auto& cells = ws.cells;
    double max_interaction_distance = 0.0;
    for (int i = 0; i < n; ++i) {
        radii[i] = std::max(0.0, tillers[i].getEffectiveFootprintRadius());
        max_interaction_distance = std::max(max_interaction_distance, 2.0 * radii[i]);
    }
    if (max_interaction_distance <= 0.0) {
        stats.ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t0).count();
        return;
    }
    const double cell_size = std::max(max_interaction_distance, 1e-9);
    std::vector<double> proposed_x, proposed_y;
    std::vector<int> proposal_count;
    if (collective_angular) { proposed_x.resize(n); proposed_y.resize(n); proposal_count.resize(n); }
    for (int pass = 0; pass < MAX_PASSES; ++pass) {
        if (collective_angular) {
            std::fill(proposed_x.begin(), proposed_x.end(), 0.0);
            std::fill(proposed_y.begin(), proposed_y.end(), 0.0);
            std::fill(proposal_count.begin(), proposal_count.end(), 0);
        }
        // Previous pass displacement controls relaxation. Limit overshoot
        // to the existing absolute residual tolerance; never increase
        // target separation by more than 0.1 mm.
        const double stiffness = !adaptive_stiffness ? STIFFNESS :
            (pass == 0 || stats.mean_net_displacement_cm > 0.02 ? 1.15 :
             stats.mean_net_displacement_cm > 0.012 ? 1.05 : STIFFNESS);
        double max_drift_x = 0.0, max_drift_y = 0.0;
        int min_x = INT_MAX, max_x = INT_MIN;
        int min_y = INT_MAX, max_y = INT_MIN;
        for (int i = 0; i < n; ++i) {
            // Preserve original division/floor, rather than multiplying by a
            // reciprocal (which could change cell assignment at a boundary).
            const int cx = static_cast<int>(std::floor(tillers[i].getX() / cell_size));
            const int cy = static_cast<int>(std::floor(tillers[i].getY() / cell_size));
            ws.cell_x[i] = cx;
            ws.cell_y[i] = cy;
            ws.pass_x[i] = tillers[i].getX();
            ws.pass_y[i] = tillers[i].getY();
            live_x[i] = ws.pass_x[i];
            live_y[i] = ws.pass_y[i];
            min_x = std::min(min_x, cx); max_x = std::max(max_x, cx);
            min_y = std::min(min_y, cy); max_y = std::max(max_y, cy);
        }
        // Pad the dense grid with an empty one-cell border. All nine neighbor
        // lookups can then use direct indices without boundary branches.
        const std::int64_t width = static_cast<std::int64_t>(max_x) - min_x + 3;
        const std::int64_t height = static_cast<std::int64_t>(max_y) - min_y + 3;
        const std::size_t dense_budget = std::min(MAX_DENSE_CELLS,
            std::max<std::size_t>(4096, std::min(count, MAX_DENSE_CELLS / 16) * 16));
        const bool dense = width > 0 && height > 0
            && width <= static_cast<std::int64_t>(dense_budget)
            && height <= static_cast<std::int64_t>(dense_budget) / width;
        cells.clear();
        auto dense_index = [&](int cx, int cy) -> std::size_t {
            return static_cast<std::size_t>((static_cast<std::int64_t>(cy) - min_y + 1) * width
                + (static_cast<std::int64_t>(cx) - min_x + 1));
        };
        if (dense) {
            ws.dense_grid.assign(static_cast<std::size_t>(width * height), -1);
        } else {
            ws.sparse_grid.clear();
            ws.sparse_grid.max_load_factor(0.7f);
            if (ws.sparse_grid.bucket_count() * ws.sparse_grid.max_load_factor() < count)
                ws.sparse_grid.reserve(count);
        }
        // Insert tillers in ascending index order, so each linked list is in
        // descending index order, identical to the original hash solver.
        for (int i = 0; i < n; ++i) {
            const int cx = ws.cell_x[i], cy = ws.cell_y[i];
            int id;
            if (dense) {
                int& slot = ws.dense_grid[dense_index(cx, cy)];
                if (slot == -1) {
                    slot = static_cast<int>(cells.size());
                    cells.push_back(OverlapCell{cx, cy, -1, {}, 0});
                }
                id = slot;
            } else {
                auto [it, inserted] = ws.sparse_grid.try_emplace(
                    cell_key(cx, cy), static_cast<int>(cells.size()));
                if (inserted) cells.push_back(OverlapCell{cx, cy, -1, {}, 0});
                id = it->second;
            }
            ws.cell_id[i] = id;
            next_in_cell[i] = cells[id].head;
            cells[id].head = i;
        }
        // Cache the nonempty neighboring list heads once per occupied cell.
        // The gx-outer, gy-inner traversal order is unchanged.
        for (auto& cell : cells) {
            cell.neighbor_count = 0;
            if (dense) {
                const auto center = static_cast<std::int64_t>(dense_index(cell.x, cell.y));
                for (int gx = -1; gx <= 1; ++gx) {
                    for (int gy = -1; gy <= 1; ++gy) {
                        const int id = ws.dense_grid[static_cast<std::size_t>(center + gx + gy * width)];
                        if (id != -1) cell.neighbor_heads[cell.neighbor_count++] = cells[id].head;
                    }
                }
            } else {
                for (int gx = -1; gx <= 1; ++gx) {
                    for (int gy = -1; gy <= 1; ++gy) {
                        // Use widened addition to avoid overflow at int limits.
                        const auto x = static_cast<std::int64_t>(cell.x) + gx;
                        const auto y = static_cast<std::int64_t>(cell.y) + gy;
                        if (x < INT_MIN || x > INT_MAX || y < INT_MIN || y > INT_MAX) continue;
                        const auto found = ws.sparse_grid.find(cell_key(static_cast<int>(x), static_cast<int>(y)));
                        if (found != ws.sparse_grid.end())
                            cell.neighbor_heads[cell.neighbor_count++] = cells[found->second].head;
                    }
                }
            }
        }
        // Build an ordered hierarchy inside each original coarse cell.
        // Unlike a radius-blind linked list, each block has bounds expanded
        // by its members' individual contact radii, including arbitrarily small dead tillers.
        auto& nodes = ws.contact_nodes;
        auto& order = ws.contact_order;
        nodes.clear();
        order.clear();
        constexpr int CONTACT_LEAF_SIZE = 8;
        auto build_tree = [&](auto&& self, int begin, int end, int parent) -> int {
            const int id = static_cast<int>(nodes.size());
            nodes.push_back(ContactNode{0,0,0,0,begin,end,parent});
            if (end - begin <= CONTACT_LEAF_SIZE) {
                const int first = order[begin];
                auto& nd = nodes[id];
                const double pad = MIN_SEPARATION_FRACTION * radii[first];
                nd.xmin = live_x[first] - pad; nd.xmax = live_x[first] + pad;
                nd.ymin = live_y[first] - pad; nd.ymax = live_y[first] + pad;
                for (int pos = begin; pos < end; ++pos) {
                    const int j = order[pos];
                    const double x = live_x[j], y = live_y[j];
                    const double pad = MIN_SEPARATION_FRACTION * radii[j];
                    nd.xmin = std::min(nd.xmin, x - pad); nd.xmax = std::max(nd.xmax, x + pad);
                    nd.ymin = std::min(nd.ymin, y - pad); nd.ymax = std::max(nd.ymax, y + pad);
                    ws.contact_leaf[j] = id;
                }
            } else {
                const int mid = begin + (end - begin) / 2;
                const int l = self(self, begin, mid, id);
                const int r = self(self, mid, end, id);
                auto& nd = nodes[id];
                const auto& a = nodes[l]; const auto& b = nodes[r];
                nd.left = l; nd.right = r;
                nd.xmin = std::min(a.xmin,b.xmin); nd.xmax = std::max(a.xmax,b.xmax);
                nd.ymin = std::min(a.ymin,b.ymin); nd.ymax = std::max(a.ymax,b.ymax);
            }
            return id;
        };
        for (auto& cell : cells) {
            const int begin = static_cast<int>(order.size());
            for (int j = cell.head; j != -1; j = next_in_cell[j]) order.push_back(j);
            cell.tree_root = build_tree(build_tree, begin, static_cast<int>(order.size()), -1);
        }
        // Expand only: conservative bounds remain valid until the next pass.
        // Updates never change cell assignment or the original visit order.
        auto update_contact_bounds = [&](int j) {
            const double x = live_x[j], y = live_y[j];
            const double pad = MIN_SEPARATION_FRACTION * radii[j];
            const double xmin = x - pad, xmax = x + pad;
            const double ymin = y - pad, ymax = y + pad;
            for (int id = ws.contact_leaf[j]; id != -1; id = nodes[id].parent) {
                auto& nd = nodes[id];
                if (xmin >= nd.xmin && xmax <= nd.xmax && ymin >= nd.ymin && ymax <= nd.ymax) break;
                nd.xmin = std::min(nd.xmin,xmin); nd.xmax = std::max(nd.xmax,xmax);
                nd.ymin = std::min(nd.ymin,ymin); nd.ymax = std::max(nd.ymax,ymax);
            }
        };
        auto possibly_reachable = [&](const ContactNode& nd, double x, double y,
                                      double radius, double extra) {
            const double dx = std::max({nd.xmin - x, x - nd.xmax, 0.0});
            const double dy = std::max({nd.ymin - y, y - nd.ymax, 0.0});
            // Conservative roundoff margin. Exact pair tests remain unchanged.
            const double reach = MIN_SEPARATION_FRACTION * radius + extra + 2e-12;
            return dx * dx + dy * dy <= reach * reach;
        };
        // Evaluate five displacement splits along each trial direction.
        // Scores are squared residual penetrations with third parties
        // (living and dead). The focal pair is excluded: all directions
        // achieve the same target separation, regardless of the split.
        // A positive movement cost discourages unnecessary displacement.
        constexpr double MOVEMENT_WEIGHT = 0.10;
        // Relative correction directions: normal, +/-30, +/-60, +/-90 deg.
        // Precomputed rotation coefficients avoid trigonometry per collision.
        constexpr std::array<std::array<double, 2>, 7> directions{{
            {{1.0, 0.0}},
            {{0.8660254037844386, 0.5}}, {{0.8660254037844386, -0.5}},
            {{0.5, 0.8660254037844386}}, {{0.5, -0.8660254037844386}},
            {{0.0, 1.0}}, {{0.0, -1.0}}
        }};
        //
        // The grid is frozen for each pass, but scores use current positions.
        // Expand queries by the largest displacement from the pass-start
        // positions, so moved neighbors cannot disappear from the score.
        constexpr std::array<double, 5> shares{{0.0, 0.25, 0.5, 0.75, 1.0}};
        // Collect a conservative union of all potential third-party contacts
        // once per pair. Positions are read live; the pass-start grid is only
        // an index, and drift padding includes neighbors that have since moved.
        auto cache_resistance_neighbors = [&](int i, int j, double max_move) {
            auto& ni = ws.resistance_i;
            auto& nj = ws.resistance_j;
            ni.clear();
            nj.clear();
            const double ix = live_x[i], iy = live_y[i];
            const double jx = live_x[j], jy = live_y[j];
            const double ri = radii[i] + 0.5 * max_interaction_distance + max_move;
            const double rj = radii[j] + 0.5 * max_interaction_distance + max_move;
            const double left = std::min(ix - ri, jx - rj);
            const double right = std::max(ix + ri, jx + rj);
            const double bottom = std::min(iy - ri, jy - rj);
            const double top = std::max(iy + ri, jy + rj);
            const auto cell_bound = [&](double pos, int lo, int hi) {
                return static_cast<std::int64_t>(std::clamp(
                    std::floor(pos / cell_size), static_cast<double>(lo), static_cast<double>(hi)));
            };
            const auto x0 = cell_bound(left - max_drift_x, min_x, max_x);
            const auto x1 = cell_bound(right + max_drift_x, min_x, max_x);
            const auto y0 = cell_bound(bottom - max_drift_y, min_y, max_y);
            const auto y1 = cell_bound(top + max_drift_y, min_y, max_y);
            auto add_if_reachable = [&](std::vector<ResistanceNeighbor>& out,
                                        int moving, double x, double y,
                                        int k, double kx, double ky) {
                const double allowed = MIN_SEPARATION_FRACTION * (radii[moving] + radii[k]);
                if (allowed <= 0.0) return;
                // Triangle inequality: no candidate can reach farther than
                // max_move. A small margin protects floating-point boundaries.
                const double reach = allowed + max_move + 1e-12;
                const double dx = x - kx, dy = y - ky;
                if (dx * dx + dy * dy > reach * reach) return;
                out.push_back({kx, ky, allowed, allowed * allowed});
            };
            auto visit_node = [&](auto&& self, int id) -> void {
                const auto& nd = nodes[id];
                if (!possibly_reachable(nd, ix, iy, radii[i], max_move) &&
                    !possibly_reachable(nd, jx, jy, radii[j], max_move)) return;
                if (nd.left != -1) {
                    self(self, nd.left); self(self, nd.right);
                    return;
                }
                for (int pos = nd.begin; pos < nd.end; ++pos) {
                    const int k = order[pos];
                    if (k == i || k == j) continue;
                    const double kx = live_x[k], ky = live_y[k];
                    if (kx < left || kx > right || ky < bottom || ky > top) continue;
                    add_if_reachable(ni, i, ix, iy, k, kx, ky);
                    add_if_reachable(nj, j, jx, jy, k, kx, ky);
                }
            };
            auto visit = [&](int root) { visit_node(visit_node, root); };
            const long double area = static_cast<long double>(x1 - x0 + 1)
                                   * static_cast<long double>(y1 - y0 + 1);
            if (area > static_cast<long double>(cells.size()) * 2.0L) {
                for (const auto& cell : cells) {
                    if (cell.x >= x0 && cell.x <= x1 && cell.y >= y0 && cell.y <= y1)
                        visit(cell.tree_root);
                }
            } else {
                for (auto cx = x0; cx <= x1; ++cx) {
                    for (auto cy = y0; cy <= y1; ++cy) {
                        int id = -1;
                        if (dense) {
                            id = ws.dense_grid[dense_index(static_cast<int>(cx), static_cast<int>(cy))];
                        } else {
                            const auto it = ws.sparse_grid.find(cell_key(static_cast<int>(cx), static_cast<int>(cy)));
                            if (it != ws.sparse_grid.end()) id = it->second;
                        }
                        if (id != -1) visit(cells[id].tree_root);
                    }
                }
            }
        };
        auto endpoint_cost = [](const std::vector<ResistanceNeighbor>& neighbors,
                                double x, double y) {
            double score = 0.0;
            for (const auto& k : neighbors) {
                const double dx = x - k.x, dy = y - k.y;
                const double d2 = dx * dx + dy * dy;
                const double raw = k.allowed - std::sqrt(d2);
                const double p = d2 < k.allowed2 ? raw : 0.0;
                score += p * p;
            }
            return score;
        };
        auto resistance = [&](const std::vector<ResistanceNeighbor>& neighbors,
                              double x, double y, double mx, double my,
                              unsigned mask) {
            std::array<double, 5> score{}, px{}, py{};
            for (std::size_t a = 0; a < shares.size(); ++a) {
                px[a] = x + shares[a] * mx;
                py[a] = y + shares[a] * my;
            }
            const double left = std::min(x, x + mx), right = std::max(x, x + mx);
            const double bottom = std::min(y, y + my), top = std::max(y, y + my);
            for (const auto& k : neighbors) {
                const double sx = std::max({left - k.x, k.x - right, 0.0});
                const double sy = std::max({bottom - k.y, k.y - top, 0.0});
                if (sx * sx + sy * sy >= k.allowed2) continue;
                for (std::size_t a = 0; a < shares.size(); ++a) {
                    if (!(mask & (1u << a))) continue;
                    const double dx = px[a] - k.x, dy = py[a] - k.y;
                    const double d2 = dx * dx + dy * dy;
                    const double raw = k.allowed - std::sqrt(d2);
                const double p = d2 < k.allowed2 ? raw : 0.0;
                score[a] += p * p;
                }
            }
            return score;
        };
        long long overlaps_this_pass = 0;
        double max_penetration_this_pass = 0.0;
        for (int i = 0; i < n; ++i) {
            const auto& cell = cells[ws.cell_id[i]];
            for (int k = 0; k < cell.neighbor_count; ++k) {
                // Process only potentially colliding blocks, but preserve the
                // original descending index order of all actual corrections.
                auto resolve_pair = [&](int j) {
                    stats.candidates++;
                    const double radius_sum = radii[i] + radii[j];
                    if (radius_sum <= 0.0) return;
                    const double allowed = MIN_SEPARATION_FRACTION * radius_sum;
                    // Read live positions: previous corrections can move i or j.
                    const double dx = live_x[j] - live_x[i];
                    const double dy = live_y[j] - live_y[i];
                    const double distance_squared = dx * dx + dy * dy;
                    // Skip tolerated overlaps before computing a square root.
                    if (distance_squared >= allowed * allowed) return;
                    const bool coincident = distance_squared <= EPS_D2;
                    const double distance = coincident ? 0.0 : std::sqrt(distance_squared);
                    const double penetration = radius_sum - distance;
                    // Ignore physically small residual overlaps.
                    const double excess = allowed - distance;
                    if (excess <= CONVERGENCE_TOLERANCE_CM) return;
                    double unit_x, unit_y;
                    if (coincident) {
                        const double theta = 2.39996322972865332 * static_cast<double>(i + j + 1);
                        unit_x = std::cos(theta);
                        unit_y = std::sin(theta);
                    } else {
                        const double inverse_distance = 1.0 / distance;
                        unit_x = dx * inverse_distance;
                        unit_y = dy * inverse_distance;
                    }
                    const double correction = adaptive_stiffness ? std::min(stiffness * excess, excess + CONVERGENCE_TOLERANCE_CM) : STIFFNESS * excess;
                    // For a rotated correction direction, solve for the
                    // shortest relative translation that gives the same
                    // separation as the original normal correction:
                    // |d + t*u| = distance + correction.
                    // Use the rationalized positive root to avoid loss of
                    // precision for shallow contacts.
                    const double delta_sq = correction * (2.0 * distance + correction);
                    const double ix = live_x[i], iy = live_y[i];
                    const double jx = live_x[j], jy = live_y[j];
                    // The perpendicular trial has the longest relative
                    // translation. The original radius-sum cap still applies.
                    const double max_move = std::min(std::sqrt(delta_sq), radius_sum + 1e-12);
                    cache_resistance_neighbors(i, j, max_move);
                    const auto& ni = ws.resistance_i;
                    const auto& nj = ws.resistance_j;
                    double best_mx = correction * unit_x;
                    double best_my = correction * unit_y;
                    int best_share = 2;
                    const double axial_length_sq = correction * correction;
                    const double axial_lower_bound = MOVEMENT_WEIGHT * (0.5 * axial_length_sq);
                    const double equal_i = endpoint_cost(ni, ix + 0.5 * (-best_mx), iy + 0.5 * (-best_my));
                    const double equal_j = endpoint_cost(nj, jx + 0.5 * best_mx, jy + 0.5 * best_my);
                    double best_cost = equal_i + equal_j + axial_lower_bound;
                    ++stats.scored_moves;
#ifdef TUSSOCK_EXHAUSTIVE_SEARCH
                    // Stage 1: equal axial displacement. If the incumbent
                    // reaches the global movement-only lower bound, no other
                    // candidate can improve it (within the original tie tolerance).
                    if (best_cost > axial_lower_bound + 1e-14) {
                        // Stages 2 and 3: other axial splits, then angular
                        // directions. Keep the original order and objective.
                        for (std::size_t dir = 0; dir < directions.size(); ++dir) {
                            const double c = directions[dir][0], s = directions[dir][1];
                            const double projection = distance * c;
                            const double length = (c == 1.0) ? correction :
                                delta_sq / (std::sqrt(projection * projection + delta_sq) + projection);
                            if (length > radius_sum + 1e-12) continue;
                            const double length_sq = length * length;
                            // Exclude splits whose movement-only cost cannot
                            // beat the incumbent. Neighbor costs are nonnegative.
                            unsigned mask_i = 0u, mask_j = 0u;
                            for (const int a : {2, 1, 3, 0, 4}) {
                                if (dir == 0 && a == 2) continue;
                                const double fi = shares[a], fj = 1.0 - fi;
                                const double movement = length_sq * (fi * fi + fj * fj);
                                if (MOVEMENT_WEIGHT * movement >= best_cost - 1e-14) continue;
                                mask_i |= 1u << a;
                                mask_j |= 1u << (4 - a);
                            }
                            if (!mask_i) continue;
                            const double mx = length * (c * unit_x - s * unit_y);
                            const double my = length * (s * unit_x + c * unit_y);
                            const auto cost_i = resistance(ni, ix, iy, -mx, -my, mask_i);
                            const auto cost_j = resistance(nj, jx, jy, mx, my, mask_j);
                            for (const int a : {2, 1, 3, 0, 4}) {
                                if (!(mask_i & (1u << a))) continue;
                                ++stats.scored_moves;
                                const double fi = shares[a], fj = 1.0 - fi;
                                const double movement = length_sq * (fi * fi + fj * fj);
                                const double cost = cost_i[a] + cost_j[4 - a]
                                                  + MOVEMENT_WEIGHT * movement;
                                if (cost < best_cost - 1e-14) {
                                    best_cost = cost;
                                    best_share = a;
                                    best_mx = mx;
                                    best_my = my;
                                }
                            }
                        }
                    }
#else
                    // Adaptive search: evaluate all axial splits, probe the two
                    // neighboring angular directions at the best axial split,
                    // then refine the more promising direction. Expand when
                    // resistance remains high or a larger angle improves cost.
                    // The candidate objective and feasible separation are unchanged.
                    // This is a heuristic, not an exhaustive minimizer.
                    if (best_cost > axial_lower_bound + 1e-14) {
                        std::array<unsigned, 7> visited{};
                        visited[0] = 1u << 2;
                        auto test_direction = [&](int dir, unsigned requested) {
                            const double c = directions[dir][0], s = directions[dir][1];
                            const double projection = distance * c;
                            const double length = (dir == 0) ? correction :
                                delta_sq / (std::sqrt(projection * projection + delta_sq) + projection);
                            if (length > radius_sum + 1e-12) return;
                            const double length_sq = length * length;
                            unsigned mask_i = 0, mask_j = 0;
                            for (const int a : {2, 1, 3, 0, 4}) {
                                if (!(requested & (1u << a)) || (visited[dir] & (1u << a))) continue;
                                const double fi = shares[a], fj = 1.0 - fi;
                                if (MOVEMENT_WEIGHT * length_sq * (fi*fi + fj*fj) >= best_cost - 1e-14) continue;
                                mask_i |= 1u << a;
                                mask_j |= 1u << (4-a);
                            }
                            if (!mask_i) return;
                            visited[dir] |= mask_i;
                            const double mx = length * (c*unit_x - s*unit_y);
                            const double my = length * (s*unit_x + c*unit_y);
                            // Use the cheaper endpoint kernel for a single probe.
                            if ((mask_i & (mask_i-1)) == 0) {
                                int a=0; while (!(mask_i & (1u<<a))) ++a;
                                const double fi=shares[a], fj=1.0-fi;
                                const double cost=endpoint_cost(ni, ix-fi*mx, iy-fi*my)
                                    + endpoint_cost(nj, jx+fj*mx, jy+fj*my)
                                    + MOVEMENT_WEIGHT*length_sq*(fi*fi+fj*fj);
                                ++stats.scored_moves;
                                if (cost < best_cost-1e-14) {
                                    best_cost=cost; best_share=a; best_mx=mx; best_my=my;
                                }
                                return;
                            }
                            const auto cost_i = resistance(ni, ix, iy, -mx, -my, mask_i);
                            const auto cost_j = resistance(nj, jx, jy, mx, my, mask_j);
                            for (const int a : {2, 1, 3, 0, 4}) {
                                if (!(mask_i & (1u<<a))) continue;
                                const double fi=shares[a], fj=1.0-fi;
                                const double cost=cost_i[a]+cost_j[4-a]
                                    + MOVEMENT_WEIGHT*length_sq*(fi*fi+fj*fj);
                                ++stats.scored_moves;
                                if (cost < best_cost-1e-14) {
                                    best_cost=cost; best_share=a; best_mx=mx; best_my=my;
                                }
                            }
                        };
                        constexpr unsigned ALL_SPLITS=31u;
                        test_direction(0,ALL_SPLITS);
                        if (best_cost > axial_lower_bound+1e-14) {
                            ++stats.angular_searches;
                            const double axial_cost=best_cost;
                            const unsigned probe=1u<<best_share;
                            int preferred = 1;
                            if (gradient_search) {
                                // Derivative of squared penetration energy at
                                // the best axial endpoints along the tangent.
                                // At angle zero, length'(theta)=0, so only the
                                // tangential endpoint derivatives contribute.
                                const double fi=shares[best_share], fj=1.0-fi;
                                const double tx=-unit_y, ty=unit_x;
                                auto tangent_gradient = [&](const std::vector<ResistanceNeighbor>& neighbors, double x, double y) {
                                    double g=0.0;
                                    for (const auto& nb : neighbors) {
                                        const double dx=x-nb.x, dy=y-nb.y;
                                        const double d2=dx*dx+dy*dy;
                                        if (d2 >= nb.allowed2 || d2 <= EPS_D2) continue;
                                        const double d=std::sqrt(d2);
                                        g -= 2.0*(nb.allowed-d)*(dx*tx+dy*ty)/d;
                                    }
                                    return g;
                                };
                                const double g = fj*tangent_gradient(nj,jx+fj*best_mx,jy+fj*best_my)
                                               - fi*tangent_gradient(ni,ix-fi*best_mx,iy-fi*best_my);
                                preferred = g > 0.0 ? 2 : 1;
                                // Score true finite-angle costs: derivative only
                                // predicts a direction, never accepts a move.
                                test_direction(preferred,ALL_SPLITS);
                                if (best_cost >= axial_cost-1e-14) {
                                    const double previous=best_cost;
                                    test_direction(3-preferred,ALL_SPLITS);
                                    if (best_cost < previous-1e-14) preferred=3-preferred;
                                }
                            } else {
                                test_direction(1,probe);
                                const double plus_cost=best_cost;
                                test_direction(2,probe);
                                preferred=(best_cost < plus_cost-1e-14)?2:1;
                            }
                            // If neither probe improved, refine both nearby directions
                            // because a different split can open a local vacancy.
                            if (!gradient_search && best_cost >= axial_cost-1e-14) {
                                test_direction(1,ALL_SPLITS);
                                const double after_plus=best_cost;
                                test_direction(2,ALL_SPLITS);
                                preferred=(best_cost < after_plus-1e-14)?2:1;
                            } else if (!gradient_search) {
                                test_direction(preferred,ALL_SPLITS);
                            }
                            // Follow improving directions; also probe both wider
                            // directions when the remaining penalty is large.
                            const bool difficult=best_cost > 4.0*axial_lower_bound+1e-14;
                            if (difficult || best_cost < axial_cost-1e-14) {
                                ++stats.expanded_searches;
                                const double before=best_cost;
                                test_direction(preferred+2,1u<<best_share);
                                if (best_cost < before-1e-14) {
                                    test_direction(preferred+2,ALL_SPLITS);
                                    const double before_wide=best_cost;
                                    test_direction(preferred+4,1u<<best_share);
                                    if (best_cost < before_wide-1e-14) test_direction(preferred+4,ALL_SPLITS);
                                }
                                if (difficult) {
                                    const int opposite=3-preferred;
                                    const double before_other=best_cost;
                                    test_direction(opposite+2,1u<<best_share);
                                    if (best_cost < before_other-1e-14) test_direction(opposite+2,ALL_SPLITS);
                                    // Perpendicular candidates can be useful in dense
                                    // pockets even when a 60-degree probe fails.
                                    for (int d : {preferred+4,opposite+4}) {
                                        const double prev=best_cost;
                                        test_direction(d,1u<<best_share);
                                        if (best_cost < prev-1e-14) test_direction(d,ALL_SPLITS);
                                    }
                                }
                            }
                        }
                    }
#endif
                    const double fraction_i = shares[best_share];
                    const double fraction_j = 1.0 - fraction_i;
                    if (collective_angular) {
                        proposed_x[i] -= fraction_i * best_mx;
                        proposed_y[i] -= fraction_i * best_my;
                        proposed_x[j] += fraction_j * best_mx;
                        proposed_y[j] += fraction_j * best_my;
                        ++proposal_count[i]; ++proposal_count[j];
                        ++overlaps_this_pass;
                        max_penetration_this_pass = std::max(max_penetration_this_pass, penetration);
                        return;
                    }
                    tillers[i].translate(-fraction_i * best_mx, -fraction_i * best_my);
                    tillers[j].translate(fraction_j * best_mx, fraction_j * best_my);
                    for (int moved : {i, j}) {
                        const double new_x = tillers[moved].getX();
                        const double new_y = tillers[moved].getY();
                        live_x[moved] = new_x;
                        live_y[moved] = new_y;
                        update_contact_bounds(moved);
                        max_drift_x = std::max(max_drift_x, std::abs(live_x[moved] - ws.pass_x[moved]));
                        max_drift_y = std::max(max_drift_y, std::abs(live_y[moved] - ws.pass_y[moved]));
                    }
                    overlaps_this_pass++;
                    max_penetration_this_pass = std::max(max_penetration_this_pass, penetration);
                };
                auto visit_pairs = [&](auto&& self, int id) -> void {
                    const auto& nd = nodes[id];
                    if (order[nd.begin] <= i) return;
                    // Re-evaluate with the current focal position after every
                    // prior correction, including corrections in sibling nodes.
                    if (!possibly_reachable(nd, live_x[i], live_y[i],
                                            radii[i], 0.0)) return;
                    if (nd.left != -1) {
                        self(self, nd.left); self(self, nd.right);
                        return;
                    }
                    for (int pos = nd.begin; pos < nd.end && order[pos] > i; ++pos)
                        resolve_pair(order[pos]);
                };
                const int root = cells[ws.cell_id[cell.neighbor_heads[k]]].tree_root;
                visit_pairs(visit_pairs, root);
            }
        }
        if (collective_angular) {
            // Damped Jacobi: cap normalization at two proposals to avoid
            // large combined moves, but do not suppress isolated contacts.
            for (int i = 0; i < n; ++i) {
                const double scale = 0.9 / std::max(1.0, 0.5 * proposal_count[i]);
                tillers[i].translate(scale * proposed_x[i], scale * proposed_y[i]);
                live_x[i] = tillers[i].getX(); live_y[i] = tillers[i].getY();
            }
        }
        stats.passes = pass + 1;
        stats.overlapped += overlaps_this_pass;
        stats.max_penetration = std::max(stats.max_penetration, max_penetration_this_pass);
        // Compare pass-start and pass-end centers; do not average signed
        // components or include retired records. Include unmoved active
        // tillers in the denominator, as well as active dead footprints.
        double displacement_sum = 0.0;
        std::size_t active_count = 0;
        for (int i = 0; i < n; ++i) {
            if (radii[i] <= 0.0) continue;
            const double dx = live_x[i] - ws.pass_x[i];
            const double dy = live_y[i] - ws.pass_y[i];
            displacement_sum += std::sqrt(dx * dx + dy * dy);
            ++active_count;
        }
        stats.mean_net_displacement_cm = active_count > 0
            ? displacement_sum / static_cast<double>(active_count) : 0.0;
        if (overlaps_this_pass == 0) break;
        if (use_mean_stop &&
            stats.mean_net_displacement_cm <= MEAN_DISPLACEMENT_TOLERANCE_CM) {
            stats.stopped_by_mean_displacement = true;
            break;
        }
    }
    stats.ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t0).count();
}

static int count_alive_neighbors_at_position(const std::vector<Tiller>& tillers,
                                             double x,
                                             double y,
                                             double R,
                                             int excluded_tiller_id = -1) {
    const double R2 = R * R;
    int count = 0;
    for (const auto& other : tillers) {
        if (other.getStatus() != 1) continue;
        if (other.getTillerId() == excluded_tiller_id) continue;
        const double dx = x - other.getX();
        const double dy = y - other.getY();
        if (dx * dx + dy * dy <= R2) count++;
    }
    return count;
}

static std::vector<int> compute_local_crowding_alive(const std::vector<Tiller>& tillers, double R) {
    const double R2 = R * R;
    const double CELL = R;
    std::vector<int> crowd(tillers.size(), 0);
    if (tillers.size() < 2) return crowd;
    std::unordered_map<std::int64_t, std::vector<int>> grid;
    grid.reserve(tillers.size() * 2);
    auto cell_of = [&](double x, double y) -> std::pair<int, int> {
        return {static_cast<int>(std::floor(x / CELL)), static_cast<int>(std::floor(y / CELL))};
    };
    for (int i = 0; i < static_cast<int>(tillers.size()); ++i) {
        if (tillers[i].getStatus() != 1) continue;
        auto [cx, cy] = cell_of(tillers[i].getX(), tillers[i].getY());
        grid[cell_key(cx, cy)].push_back(i);
    }
    for (int i = 0; i < static_cast<int>(tillers.size()); ++i) {
        if (tillers[i].getStatus() != 1) continue;
        auto [cx, cy] = cell_of(tillers[i].getX(), tillers[i].getY());
        int count = 0;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                auto it = grid.find(cell_key(cx + dx, cy + dy));
                if (it == grid.end()) continue;
                for (int j : it->second) {
                    if (j == i) continue;
                    double ddx = tillers[i].getX() - tillers[j].getX();
                    double ddy = tillers[i].getY() - tillers[j].getY();
                    if (ddx * ddx + ddy * ddy <= R2) count++;
                }
            }
        }
        crowd[i] = count;
    }
    return crowd;
}

void readFromFile(const std::string& filename, ModelParams& p) {
    std::ifstream inputFile(filename);
    if (!inputFile.is_open()) {
        std::lock_guard<std::mutex> lk(g_print_mutex);
        std::cerr << "Unable to open file: " << filename << "\n";
        return;
    }
    std::unordered_map<std::string, double> kv;
    std::string line;
    while (std::getline(inputFile, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#' || line[0] == ';') continue;
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        try {
            kv[trim(line.substr(0, eq))] = std::stod(trim(line.substr(eq + 1)));
        } catch (...) {}
    }
    auto set_if = [&](const char* key, double& ref) {
        if (kv.count(key)) ref = kv[key];
    };
    set_if("beta_survival", p.beta_survival);
    set_if("beta2_survival", p.beta2_survival);
    set_if("h_survival", p.h_survival);
    set_if("beta_reproduction", p.beta_reproduction);
    set_if("beta2_reproduction", p.beta2_reproduction);
    set_if("h_reproduction", p.h_reproduction);
    set_if("k_crowd_survival", p.k_crowd_survival);
    set_if("k_crowd_reproduction", p.k_crowd_reproduction);
    set_if("crowd_threshold_survival", p.crowd_threshold_survival);
    set_if("crowd_threshold_reproduction", p.crowd_threshold_reproduction);
    set_if("crowd_half_survival", p.crowd_half_survival);
    set_if("crowd_half_reproduction", p.crowd_half_reproduction);
    set_if("crowd_hill_survival", p.crowd_hill_survival);
    set_if("crowd_hill_reproduction", p.crowd_hill_reproduction);
    set_if("leaf_offset", p.leaf_offset);
    set_if("reproduction_cost", p.reproduction_cost);
    if (!std::isfinite(p.reproduction_cost) || p.reproduction_cost < 0.0) {
        throw std::runtime_error("reproduction_cost must be finite and nonnegative");
    }
}

enum class OutputMode : int { FULL = 0, SUMMARY = 1 };

void input(int& sim_time, int& num_sims, std::string& outdir, unsigned long int& num_threads, OutputMode& mode) {
    std::cout << "Enter Simulation time in Years: ";
    std::cin >> sim_time;
    std::cout << "Enter Number of Simulations: ";
    std::cin >> num_sims;
    std::cout << "Enter output directory: ";
    std::cin >> outdir;
    std::filesystem::create_directories(outdir);
    std::cout << "Enter the number of threads: ";
    std::cin >> num_threads;
    int m = 1;
    std::cout << "Enter output mode (0=full CSV, 1=summary only): ";
    std::cin >> m;
    mode = (m == 0) ? OutputMode::FULL : OutputMode::SUMMARY;
}

static inline double leaf_ipm_next_mean(double A, double leaf_offset) {
    const double b0 = 34.56271744473715;
    const double b1 = 1.043331450132405;
    const double b2 = -0.00030329319726520824;
    return (b0 + b1 * A + b2 * A * A) + leaf_offset;
}

static inline double survival_ipm_logit(const Tiller& t) {
    const double s0 = -0.4759392738089253;
    const double s1 = 0.010061994950699203;
    const double A = std::max(0.0, static_cast<double>(t.getLeafArea()));
    return s0 + s1 * A;
}

static inline double reproduction_ipm_logit(const Tiller& t) {
    const double A = clamp(static_cast<double>(t.getLeafArea()), 0.0, 2000.0);
    const double b0 = -4.23966202048902;
    const double b1 = 0.01478880984282271;
    const double b2 = -1.334715680346952e-05;
    return b0 + b1 * A + b2 * A * A;
}

static inline std::string canonical_radial_form(std::string form) {
    form = trim(form);
    std::transform(form.begin(), form.end(), form.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (form == "log" || form == "logarithmic") return "logarithmic";
    if (form == "sat" || form == "saturating" || form == "hyperbolic") return "saturating";
    if (form == "exp" || form == "exponential") return "exponential";
    if (form.empty()) return "none";
    return form;
}

static inline bool is_valid_radial_form(const std::string& form) {
    const std::string f = canonical_radial_form(form);
    return f == "none"
        || f == "linear"
        || f == "quadratic"
        || f == "logarithmic"
        || f == "saturating"
        || f == "exponential"
        || f == "full_quadratic"
        || f == "centered_gaussian"
        || f == "radial_hinge";
}

// Additive radial effect on the logit scale. Radius r is always in raw cm.
// beta is signed; monotonic forms follow its sign. Nonmonotonic forms
// may change direction with radius. beta2 is the signed quadratic coefficient.
// All non-null forms satisfy g(0) = 0, so the empirical IPM baseline is
// unchanged at the origin. h is fitted rather than tied to a target tussock size.
static inline double radial_logit_effect(const std::string& form,
                                         double beta,
                                         double h,
                                         double r,
                                         double beta2 = 0.0) {
    const std::string f = canonical_radial_form(form);
    const double rr = std::max(0.0, r);
    if (f == "none") return 0.0;
    if (f == "linear") return beta * rr;
    if (f == "quadratic") return beta * rr * rr;
    if (f == "full_quadratic") return beta * rr + beta2 * rr * rr;
    const double hh = std::max(1e-6, std::abs(h));
    if (f == "centered_gaussian") {
        const double x = (rr - hh) / hh;
        return beta * (std::exp(-x * x) - std::exp(-1.0));
    }
    if (f == "radial_hinge") return beta * std::max(0.0, rr - hh);
    if (f == "logarithmic") {
        return beta * std::log1p(rr / hh);
    }
    if (f == "saturating") {
        return beta * rr / (hh + rr);
    }
    if (f == "exponential") {
        // Limit the exponent for numerical safety. Values this large already
        // correspond to effectively deterministic probabilities after logistic().
        const double x = std::min(rr / hh, 40.0);
        return beta * std::expm1(x);
    }
    // Invalid forms are rejected while reading the config; this is defensive.
    return 0.0;
}

// -------------------------------------------------------------------------
// H3 crowding functional forms
// -------------------------------------------------------------------------
// Raw crowding effects are additive penalties on the IPM logit scale.
// The centered wrapper subtracts the raw effect at reference crowding.
// Both use the number of living neighbors inside crowding_radius_cm.
//
// linear:    -k * N
// quadratic: -k * N^2
// hinge:     -k * max(0, N - threshold)
// hill:      -k * N^h / (K^h + N^h)
//
// For Hill crowding, k is the maximum logit penalty, K is the neighbor count
// giving half of that maximum penalty, and h controls transition steepness.
static inline std::string canonical_crowding_form(std::string form) {
    form = trim(form);
    std::transform(form.begin(), form.end(), form.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (form.empty()) return "linear";
    if (form == "threshold") return "hinge";
    if (form == "sigmoid" || form == "sigmoidal") return "hill";
    return form;
}

static inline bool is_valid_crowding_form(const std::string& form) {
    const std::string f = canonical_crowding_form(form);
    return f == "none"
        || f == "linear"
        || f == "quadratic"
        || f == "hinge"
        || f == "hill";
}

static inline double raw_crowding_logit_effect(
    const std::string& form,
    double nnbr,
    double k_crowd,
    double threshold,
    double half_saturation,
    double hill_exponent
) {
    if (nnbr <= 0 || !std::isfinite(k_crowd) || k_crowd <= 0.0) {
        return 0.0;
    }
    const std::string f = canonical_crowding_form(form);
    if (f == "none") return 0.0;
    const double n = static_cast<double>(nnbr);
    if (f == "linear") {
        return -k_crowd * n;
    }
    if (f == "quadratic") {
        return -k_crowd * n * n;
    }
    if (f == "hinge") {
        const double t = std::max(0.0, threshold);
        return -k_crowd * std::max(0.0, n - t);
    }
    if (f == "hill") {
        const double K = std::max(1e-9, half_saturation);
        const double h = std::max(1e-6, hill_exponent);
        // Stable Hill fraction: 1 / (1 + (K/N)^h).  Use logs and clamp the
        // exponent so very steep fitted curves cannot overflow.
        const double log_ratio = h * (std::log(K) - std::log(n));
        double frac = 0.0;
        if (log_ratio >= 40.0) {
            frac = 0.0;
        } else if (log_ratio <= -40.0) {
            frac = 1.0;
        } else {
            frac = 1.0 / (1.0 + std::exp(log_ratio));
        }
        return -k_crowd * frac;
    }
    return 0.0;
}

// Reference density estimated from Curasi et al.'s ideal packing model
// and living tiller fraction: 11 living neighbors within a 2 cm radius.
// Scale with neighborhood area, not radius.
static inline double reference_crowding(double radius_cm) {
    return 11.0 * std::pow(radius_cm / 2.0, 2.0);
}

static inline double crowding_logit_effect(
    const std::string& form,
    int nnbr,
    double k_crowd,
    double threshold,
    double half_saturation,
    double hill_exponent,
    double radius_cm
) {
    return raw_crowding_logit_effect(
        form, nnbr, k_crowd, threshold, half_saturation, hill_exponent
    ) - raw_crowding_logit_effect(
        form, reference_crowding(radius_cm), k_crowd,
        threshold, half_saturation, hill_exponent
    );
}

// Fetcher, N. (1983). Optimal life-history characteristics and vegetative demography in Eriophorum vaginatum. Journal of Ecology 71(2):561-570. DOI: 10.2307/2259734.
// Estimated survival costs of daughter production increased with age; the causal mechanism was not established. These alternative survival multipliers are hypotheses, not empirically fitted cost functions.
// The reference age (4 years) is a numerical normalization, not an estimated cost parameter.
// Apply once at the next annual survival step, after the existing IPM/radial/crowding effects.
static inline double reproductive_cost_multiplier(const Tiller& t,
                                                  const std::string& form,
                                                  double cost) {
    if (cost == 0.0 || form == "none") return 1.0;
    if (form == "immediate")
        return std::exp(-cost * t.getPreviousYearDaughters());
    if (form == "cumulative")
        return std::exp(-cost * t.getLifetimeDaughters());
    if (form == "age_dependent")
        return std::exp(-cost * t.getPreviousYearDaughters() * (t.getAge() / 4.0));
    throw std::runtime_error("Unknown reproduction_cost_form: " + form);
}

static inline double survival_probability(const Tiller& t,
                                           const ModelParams& p,
                                           const std::string& radial_form,
                                           bool use_crowding,
                                           const std::string& crowding_form,
                                           int local_crowding,
                                           double radius_cm) {
    double eta =
        survival_ipm_logit(t)
        + radial_logit_effect(
            radial_form,
            p.beta_survival,
            p.h_survival,
            calculater0(t),
            p.beta2_survival
        );
    if (use_crowding) {
        eta += crowding_logit_effect(
            crowding_form,
            local_crowding,
            p.k_crowd_survival,
            p.crowd_threshold_survival,
            p.crowd_half_survival,
            p.crowd_hill_survival,
            radius_cm
        );
    }
    return clamp01(logistic(eta));
}

static inline double reproduction_probability(const Tiller& t,
                                               const ModelParams& p,
                                               const std::string& radial_form,
                                               bool use_crowding,
                                               const std::string& crowding_form,
                                               int local_crowding,
                                               double radius_cm) {
    double eta =
        reproduction_ipm_logit(t)
        + radial_logit_effect(
            radial_form,
            p.beta_reproduction,
            p.h_reproduction,
            calculater0(t),
            p.beta2_reproduction
        );
    if (use_crowding) {
        eta += crowding_logit_effect(
            crowding_form,
            local_crowding,
            p.k_crowd_reproduction,
            p.crowd_threshold_reproduction,
            p.crowd_half_reproduction,
            p.crowd_hill_reproduction,
            radius_cm
        );
    }
    return clamp01(logistic(eta));
}

static MechanismConfig read_mechanisms(const std::string& combined_ini_path) {
    MechanismConfig cfg;
    cfg.use_crowding_survival = ini_get_bool(
        combined_ini_path, "Mechanisms", "use_crowding_survival", false
    );
    cfg.use_crowding_reproduction = ini_get_bool(
        combined_ini_path, "Mechanisms", "use_crowding_reproduction", false
    );
    cfg.crowding_radius_cm = std::stod(
        ini_get(combined_ini_path, "Mechanisms", "crowding_radius_cm", "2.0")
    );
    cfg.spatial_survival_form = canonical_radial_form(
        ini_get(combined_ini_path, "Mechanisms", "spatial_survival_form", "none")
    );
    cfg.spatial_reproduction_form = canonical_radial_form(
        ini_get(combined_ini_path, "Mechanisms", "spatial_reproduction_form", "none")
    );
    cfg.crowding_survival_form = canonical_crowding_form(
        ini_get(combined_ini_path, "Mechanisms", "crowding_survival_form", "linear")
    );
    cfg.crowding_reproduction_form = canonical_crowding_form(
        ini_get(combined_ini_path, "Mechanisms", "crowding_reproduction_form", "linear")
    );
    cfg.reproduction_cost_form = ini_get(
        combined_ini_path, "Mechanisms", "reproduction_cost_form", "none");
    if (cfg.reproduction_cost_form != "none" &&
        cfg.reproduction_cost_form != "immediate" &&
        cfg.reproduction_cost_form != "cumulative" &&
        cfg.reproduction_cost_form != "age_dependent") {
        throw std::runtime_error("Unknown reproduction_cost_form: " + cfg.reproduction_cost_form);
    }
    if (!is_valid_radial_form(cfg.spatial_survival_form)) {
        throw std::runtime_error(
            "Unknown spatial_survival_form: " + cfg.spatial_survival_form
        );
    }
    if (!is_valid_radial_form(cfg.spatial_reproduction_form)) {
        throw std::runtime_error(
            "Unknown spatial_reproduction_form: " + cfg.spatial_reproduction_form
        );
    }
    if (!is_valid_crowding_form(cfg.crowding_survival_form)) {
        throw std::runtime_error(
            "Unknown crowding_survival_form: " + cfg.crowding_survival_form
        );
    }
    if (!is_valid_crowding_form(cfg.crowding_reproduction_form)) {
        throw std::runtime_error(
            "Unknown crowding_reproduction_form: " + cfg.crowding_reproduction_form
        );
    }
    if (!std::isfinite(cfg.crowding_radius_cm) || cfg.crowding_radius_cm <= 0.0) {
        throw std::runtime_error("crowding_radius_cm must be finite and > 0");
    }
    return cfg;
}

void simulate(const int max_sim_time,
              const int sim_id,
              const std::uint64_t base_seed,
              const std::string& outdir,
              const std::string& combined_ini_path,
              const std::string& param_file_path,
              const OutputMode mode,
              const int constraint_year,
              const int alive_overflow_threshold,
              const bool write_yearly) {
    ModelParams params;
    readFromFile(param_file_path, params);
    MechanismConfig cfg = read_mechanisms(combined_ini_path);
    const std::uint64_t seed64 = splitmix64(
        base_seed + static_cast<std::uint64_t>(sim_id)
    );
    std::seed_seq seed_words{
        static_cast<std::uint32_t>(seed64),
        static_cast<std::uint32_t>(seed64 >> 32),
        static_cast<std::uint32_t>(sim_id),
        static_cast<std::uint32_t>(base_seed),
        static_cast<std::uint32_t>(base_seed >> 32)
    };
    std::mt19937 gen(seed_words);
    std::uniform_real_distribution<double> dis(0.0, 1.0);
    std::uniform_int_distribution<int> root_num_dis(1, 4);
    std::uniform_real_distribution<double> root_diam_dis(0.2, 1.5);
    std::normal_distribution<double> leafNoise(
        0.0,
        147.74558691423508
    );
    std::string summary_dir = outdir + "/summaries";
    std::ofstream summary(
        summary_dir + "/summary_" + std::to_string(sim_id) + ".csv",
        std::ios::trunc
    );
    summary
        << "sim_id,final_t,final_diameter,alive_y,rmax_y,"
        << "overflow_t,extinct_t,missing_year,alive_final,LeafArea,"
        << "cumulative_births,cumulative_deaths,"
        << "cumulative_tillers_created,mean_reproduction_probability,"
        << "mean_birth_radial_percentile,mean_death_radial_percentile,"
        << "n_birth_events,n_death_events,n_mechanical,n_retired,"
        << "total_dead_leaf_mass,total_root_necro_mass,total_root_necro_mass_cum\n";
    // Final simulations always retain yearly summaries. Optimization can
    // opt in, but normally only writes the terminal summary used by the loss.
    std::ofstream yearly;
    if (write_yearly) {
        yearly.open(outdir + "/yearly_summaries/yearly_summary_"
                    + std::to_string(sim_id) + ".csv", std::ios::trunc);
        yearly
            << "sim_id,time_step,n_total,n_alive,n_dead,"
            << "births,mean_reproduction_probability,"
            << "cumulative_births,cumulative_deaths,"
            << "cumulative_tillers_created,diameter,radius,"
            << "leaf_area_mean,overflow,n_mechanical,n_retired\n";
    }
    std::ofstream outputFile;
    std::ofstream simlog;
    std::vector<char> filebuf;
    if (mode == OutputMode::FULL) {
        outputFile.open(
            outdir
                + "/tiller_data_sim_num_"
                + std::to_string(sim_id)
                + ".csv",
            std::ios::trunc
        );
        filebuf.resize(8 * 1024 * 1024);
        outputFile.rdbuf()->pubsetbuf(
            filebuf.data(),
            static_cast<std::streamsize>(filebuf.size())
        );
        outputFile
            << "TimeStep,TillerID,ParentTillerID,Age,"
            << "ReferenceFootprintRadius,EffectiveFootprintRadius,"
            << "LeafArea,DeadLeafArea,DeadLeafMass,"
            << "RootNecroVol,RootNecroVolCum,"
            << "RootNecroMass,RootNecroMassCum,"
            << "X,Y,Z,NumRoots,RootDiamMM,Status\n";
        simlog.open(
            outdir
                + "/sim_logs/sim_"
                + std::to_string(sim_id)
                + ".log",
            std::ios::trunc
        );
        simlog
            << "TimeStep\tN_total\tN_alive\tN_dead\t"
            << "Births\tMeanPRepro\tCumulativeBirths\t"
            << "CumulativeDeaths\tCumulativeTillersCreated\t"
            << "Diameter\tOverlap_passes\tCandidates\t"
            << "Overlapped\tZ_adjusts\tMaxPen\tOverlap_ms\tScored_moves\tAngular_searches\tExpanded_searches\tMean_net_displacement_mm\tStopped_by_mean_displacement\n";
    }
    // ---------------------------------------------------------------------
    // Initial established juvenile tussock
    // ---------------------------------------------------------------------
    constexpr int INITIAL_TILLER_COUNT = 5;
    int next_tiller_id = 1;
    const double founder_reference_radius =
        Tiller::sampleReferenceFootprintRadius(gen);
    Tiller first_tiller(
        1,
        founder_reference_radius,
        0.0,
        0.0,
        0.0,
        3,
        true,
        50.0f,
        0.0f,
        0.0f,
        0.0f,
        1.0f,
        next_tiller_id++,
        -1
    );
    std::vector<Tiller> previous_step;
    previous_step.reserve(1024);
    previous_step.push_back(first_tiller);
    // Generate four daughter tillers from the founder. These daughters are
    // part of the initial juvenile tussock and are therefore not counted as
    // reproductive events during the simulation.
    for (int i = 1; i < INITIAL_TILLER_COUNT; ++i) {
        Tiller daughter =
            previous_step.front().makeDaughter(next_tiller_id++, gen);
        previous_step.push_back(std::move(daughter));
    }
    // Daughter placement intentionally introduces overlap. Resolve that
    // overlap once before the first demographic time step.
    OverlapStats initialization_overlap_stats;
    resolveOverlaps(previous_step, initialization_overlap_stats);
    // Radial spatial effects are calculated relative to the fixed origin.
    // Recenter the initialized cluster so that random daughter placement does
    // not create a systematic initial offset from the origin.
    double initial_center_x = 0.0;
    double initial_center_y = 0.0;
    for (const auto& tiller : previous_step) {
        initial_center_x += tiller.getX();
        initial_center_y += tiller.getY();
    }
    initial_center_x /= static_cast<double>(previous_step.size());
    initial_center_y /= static_cast<double>(previous_step.size());
    for (auto& tiller : previous_step) {
        tiller.translate(
            -initial_center_x,
            -initial_center_y
        );
    }
    // ---------------------------------------------------------------------
    // Simulation bookkeeping
    // ---------------------------------------------------------------------
    SimSummary ss;
    ss.sim_id = sim_id;
    int final_t = -1;
    const double LEAFAREA_MIN = 0.0;
    const double LEAFAREA_MAX = 2500.0;
    // The initial four daughters are part of the initial condition and are
    // not counted as births during the modeled period.
    long long cumulative_births = 0;
    long long cumulative_deaths = 0;
    // All five initialized tillers count as tillers already created before
    // the modeled period begins.
    long long cumulative_tillers_created =
        static_cast<long long>(previous_step.size());
    double cumulative_repro_probability_sum = 0.0;
    long long cumulative_repro_probability_n = 0;
    RadialEventSummary birth_radial, death_radial;
    // Reuse buffers each year. Mortality risk set: all previously live tillers.
    // Birth risk set: survivors eligible to reproduce, after growth.
    std::vector<RadialEvent> birth_risk, death_risk;
    std::vector<Tiller> step_data, newTillers;
    // Retired records keep mass and IDs but never enter geometry or demographics.
    std::vector<Tiller> retired;
    // ---------------------------------------------------------------------
    // Annual simulation
    // ---------------------------------------------------------------------
    for (int time_step = 0;
         time_step <= max_sim_time;
         ++time_step) {
        final_t = time_step;
        // Previously retired necromass continues to decay once per year.
        for (auto& t : retired) t.decay();
        const bool need_existing_tiller_crowding =
            cfg.use_crowding_survival
            || cfg.use_crowding_reproduction;
        std::vector<int> crowd_prev;
        if (need_existing_tiller_crowding) {
            crowd_prev = compute_local_crowding_alive(
                previous_step,
                cfg.crowding_radius_cm
            );
        }
        step_data.clear();
        newTillers.clear();
        step_data.reserve(previous_step.size() + 256);
        newTillers.reserve(256);
        birth_risk.clear();
        death_risk.clear();
        int births_this_step = 0;
        int deaths_this_step = 0;
        double repro_probability_sum = 0.0;
        int repro_probability_n = 0;
        for (int idx = 0;
             idx < static_cast<int>(previous_step.size());
             ++idx) {
            Tiller& tiller = previous_step[idx];
            int local_crowding = 0;
            if (need_existing_tiller_crowding) {
                local_crowding =
                    crowd_prev[static_cast<std::size_t>(idx)];
            }
            if (tiller.getStatus() == 1) {
                const double prev_area = std::max(
                    0.0,
                    static_cast<double>(tiller.getLeafArea())
                );
                const int prev_roots = tiller.getNumRoots();
                const float prev_root_diam_mm =
                    tiller.getRootDiamMM();
                const double p_survive = survival_probability(
                    tiller,
                    params,
                    cfg.spatial_survival_form,
                    cfg.use_crowding_survival,
                    cfg.crowding_survival_form,
                    local_crowding,
                    cfg.crowding_radius_cm
                );
                const double p_survive_with_cost = p_survive * reproductive_cost_multiplier(
                    tiller, cfg.reproduction_cost_form, params.reproduction_cost);
                // Consume last year's effort before growth/reproduction. Lifetime count persists.
                tiller.resetPreviousYearDaughters();
                const bool survived = dis(gen) < p_survive_with_cost;
                death_risk.emplace_back(calculater0(tiller), !survived);
                if (survived) {
                    tiller.accumulateDeadLeafArea(
                        static_cast<float>(prev_area)
                    );
                    tiller.accumulateRootNecroFromPrevRoots(
                        prev_roots,
                        prev_root_diam_mm
                    );
                    // Update growth first, then evaluate reproduction from
                    // the current year's updated tiller size.
                    tiller.mature(1);
                    const double Aclamp = clamp(
                        prev_area,
                        0.0,
                        2000.0
                    );
                    double A_next =
                        leaf_ipm_next_mean(
                            Aclamp,
                            params.leaf_offset
                        )
                        + leafNoise(gen);
                    if (!std::isfinite(A_next)) {
                        A_next = 0.0;
                    }
                    tiller.setLeafArea(
                        static_cast<float>(
                            clamp(
                                A_next,
                                LEAFAREA_MIN,
                                LEAFAREA_MAX
                            )
                        )
                    );
                    tiller.setRoots(
                        root_num_dis(gen),
                        static_cast<float>(root_diam_dis(gen))
                    );
                    double p_repro = 0.0;
                    if (!DISABLE_REPRO) {
                        p_repro = reproduction_probability(
                            tiller,
                            params,
                            cfg.spatial_reproduction_form,
                            cfg.use_crowding_reproduction,
                            cfg.crowding_reproduction_form,
                            local_crowding,
                            cfg.crowding_radius_cm
                        );
                        repro_probability_sum += p_repro;
                        repro_probability_n++;
                    }
                    const bool reproduced = !DISABLE_REPRO && dis(gen) < p_repro;
                    if (!DISABLE_REPRO) {
                        // Parent position at reproduction, before daughter placement
                        // or overlap resolution; compare only eligible survivors.
                        birth_risk.emplace_back(calculater0(tiller), reproduced);
                    }
                    if (reproduced) {
                        births_this_step++;
                        cumulative_births++;
                        tiller.recordDaughter();
                        Tiller daughter =
                            tiller.makeDaughter(
                                next_tiller_id++,
                                gen
                            );
                        newTillers.push_back(std::move(daughter));
                        cumulative_tillers_created++;
                    }
                } else {
                    tiller.accumulateDeadLeafArea(
                        static_cast<float>(prev_area)
                    );
                    tiller.accumulateRootNecroFromPrevRoots(
                        prev_roots,
                        prev_root_diam_mm
                    );
                    tiller.setStatus(0);
                    deaths_this_step++;
                    cumulative_deaths++;
                }
                step_data.push_back(tiller);
            } else {
                tiller.decay();
                tiller.setRoots(
                    0,
                    tiller.getRootDiamMM()
                );
                if (tiller.eligibleForMechanicalRemoval()) {
                    tiller.retireFootprint();
                    retired.push_back(tiller);
                } else {
                    step_data.push_back(tiller);
                }
            }
        }
        birth_radial.accumulate(birth_risk);
        death_radial.accumulate(death_risk);
        const double mean_p_repro =
            (repro_probability_n > 0)
                ? repro_probability_sum
                    / static_cast<double>(repro_probability_n)
                : std::nan("");
        cumulative_repro_probability_sum +=
            repro_probability_sum;
        cumulative_repro_probability_n +=
            repro_probability_n;
        step_data.insert(
            step_data.end(),
            newTillers.begin(),
            newTillers.end()
        );
        int n_total = static_cast<int>(step_data.size() + retired.size());
        int n_alive = 0;
        for (const auto& tt : step_data) {
            n_alive += (tt.getStatus() == 1);
        }
        int n_dead = n_total - n_alive;
        if (ss.extinct_t < 0 && n_alive == 0) {
            ss.extinct_t = time_step;
        }
        if (ss.overflow_t < 0
            && n_alive > alive_overflow_threshold) {
            ss.overflow_t = time_step;
        }
        const bool stop_due_to_overflow =
            n_alive > alive_overflow_threshold;
        OverlapStats ostats;
        resolveOverlaps(step_data, ostats);
        // Skip the expensive edge sorting and yearly I/O in summary-only
        // optimization mode. Neither is used by the terminal objective.
        double yearly_diam = 0.0;
        if (write_yearly) {
            yearly_diam = calculate_robust_tussock_diameter(step_data);
            const double yearly_radius =
                0.5 * yearly_diam;
            double yearly_leaf_sum = 0.0;
            int yearly_leaf_n = 0;
            for (const auto& tt : step_data) {
                if (tt.getStatus() == 1) {
                    const double la = tt.getLeafArea();
                    if (std::isfinite(la)) {
                        yearly_leaf_sum += la;
                        yearly_leaf_n++;
                    }
                }
            }
            const double yearly_leaf_mean =
                (yearly_leaf_n > 0)
                    ? yearly_leaf_sum
                        / static_cast<double>(yearly_leaf_n)
                    : std::nan("");
            const int overflow_now =
                (ss.overflow_t >= 0) ? 1 : 0;
            yearly
                << sim_id << ','
                << time_step << ','
                << n_total << ','
                << n_alive << ','
                << n_dead << ','
                << births_this_step << ',';
            if (std::isfinite(mean_p_repro)) {
                yearly << mean_p_repro;
            }
            yearly
                << ','
                << cumulative_births << ','
                << cumulative_deaths << ','
                << cumulative_tillers_created << ','
                << yearly_diam << ','
                << yearly_radius << ',';
            if (std::isfinite(yearly_leaf_mean)) {
                yearly << yearly_leaf_mean;
            }
            yearly
                << ','
                << overflow_now
                << ',' << step_data.size() << ',' << retired.size()
                << '\n';
        }
        if (time_step == constraint_year) {
            ss.missing_year = 0;
            ss.alive_y = n_alive;
            double rmax = 0.0;
            double leaf_sum = 0.0;
            int leaf_n = 0;
            for (const auto& tt : step_data) {
                if (tt.getStatus() == 1) {
                    rmax = std::max(
                        rmax,
                        tt.getEffectiveFootprintRadius()
                    );
                    const double la = tt.getLeafArea();
                    if (std::isfinite(la)) {
                        leaf_sum += la;
                        leaf_n++;
                    }
                }
            }
            ss.rmax_y = rmax;
            ss.leafarea_mean_y =
                (leaf_n > 0)
                    ? leaf_sum / static_cast<double>(leaf_n)
                    : std::nan("");
        }
        if (mode == OutputMode::FULL) {
            // FULL mode always computes yearly_diam above. Reuse it.
            const double diam = yearly_diam;
            simlog
                << time_step << '\t'
                << n_total << '\t'
                << n_alive << '\t'
                << n_dead << '\t'
                << births_this_step << '\t';
            if (std::isfinite(mean_p_repro)) {
                simlog << mean_p_repro;
            }
            simlog
                << '\t'
                << cumulative_births
                << '\t'
                << cumulative_deaths
                << '\t'
                << cumulative_tillers_created
                << '\t'
                << diam
                << '\t'
                << ostats.passes
                << '\t'
                << ostats.candidates
                << '\t'
                << ostats.overlapped
                << '\t'
                << ostats.z_adjusts
                << '\t'
                << ostats.max_penetration
                << '\t'
                << ostats.ms
                << '\t' << ostats.scored_moves
                << '\t' << ostats.angular_searches
                << '\t' << ostats.expanded_searches
                << '\t' << 10.0 * ostats.mean_net_displacement_cm
                << '\t' << ostats.stopped_by_mean_displacement
                << '\n';
            auto write_tiller = [&](const Tiller& data) {
                outputFile
                    << time_step << ','
                    << data.getTillerId() << ','
                    << data.getParentTillerId() << ','
                    << data.getAge() << ','
                    << data.getReferenceFootprintRadius()
                    << ','
                    << data.getEffectiveFootprintRadius()
                    << ','
                    << data.getLeafArea() << ','
                    << data.getDeadLeafArea() << ','
                    << data.getDeadLeafMass() << ','
                    << data.getRootNecroVol() << ','
                    << data.getRootNecroVolCum() << ','
                    << data.getRootNecroMass() << ','
                    << data.getRootNecroMassCum() << ','
                    << data.getX() << ','
                    << data.getY() << ','
                    << data.getZ() << ','
                    << data.getNumRoots() << ','
                    << data.getRootDiamMM() << ','
                    << data.getStatus()
                    << '\n';
            };
            for (const auto& data : step_data) write_tiller(data);
            for (const auto& data : retired) write_tiller(data);
        }
        previous_step.swap(step_data);
        if (stop_due_to_overflow) {
            break;
        }
    }
    // ---------------------------------------------------------------------
    // Final summary
    // ---------------------------------------------------------------------
    ss.final_t = final_t;
    int alive_final = 0;
    for (const auto& tt : previous_step) {
        alive_final += (tt.getStatus() == 1);
    }
    ss.alive_final = alive_final;
    ss.final_diameter =
        calculate_robust_tussock_diameter(previous_step);
    ss.cumulative_births = cumulative_births;
    ss.cumulative_deaths =
        cumulative_deaths;
    ss.cumulative_tillers_created =
        cumulative_tillers_created;
    ss.mean_reproduction_probability =
        (cumulative_repro_probability_n > 0)
            ? cumulative_repro_probability_sum
                / static_cast<double>(
                    cumulative_repro_probability_n
                )
            : std::nan("");
    summary
        << ss.sim_id << ','
        << ss.final_t << ','
        << ss.final_diameter << ','
        << ss.alive_y << ','
        << ss.rmax_y << ','
        << ss.overflow_t << ','
        << ss.extinct_t << ','
        << ss.missing_year << ','
        << ss.alive_final << ',';
    if (std::isfinite(ss.leafarea_mean_y)) {
        summary << ss.leafarea_mean_y;
    }
    summary
        << ','
        << ss.cumulative_births
        << ','
        << ss.cumulative_deaths
        << ','
        << ss.cumulative_tillers_created
        << ',';
    if (std::isfinite(ss.mean_reproduction_probability)) {
        summary << ss.mean_reproduction_probability;
    }
    summary << ',';
    if (birth_radial.n_events > 0) summary << birth_radial.mean();
    summary << ',';
    if (death_radial.n_events > 0) summary << death_radial.mean();
    double dead_leaf_mass = 0.0, root_mass = 0.0, root_mass_cum = 0.0;
    auto accumulate_mass = [&](const Tiller& t) {
        dead_leaf_mass += t.getDeadLeafMass();
        root_mass += t.getRootNecroMass();
        root_mass_cum += t.getRootNecroMassCum();
    };
    for (const auto& t : previous_step) accumulate_mass(t);
    for (const auto& t : retired) accumulate_mass(t);
    summary << ',' << birth_radial.n_events << ',' << death_radial.n_events
            << ',' << previous_step.size() << ',' << retired.size()
            << ',' << dead_leaf_mass << ',' << root_mass << ',' << root_mass_cum << '\n';
}

static std::string get_arg_value(int argc, char** argv, const std::string& name) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == name && i + 1 < argc) return argv[i + 1];
        const std::string prefix = name + "=";
        if (a.rfind(prefix, 0) == 0) return a.substr(prefix.size());
    }
    return "";
}

int main(int argc, char** argv) {
    std::string config_arg = get_arg_value(argc, argv, "--config");
    if (config_arg.empty()) {
        std::cerr << "Usage: tussock_model --config path/to/config.ini\n";
        return 1;
    }
    RuntimeConfig runtime = load_runtime_config(config_arg);
    const std::uint64_t base_seed = read_base_seed();
    if (!std::filesystem::exists(runtime.config_path)) {
        std::cerr << "Config file does not exist: " << runtime.config_path << "\n";
        return 1;
    }
    int max_sim_time, num_sims;
    std::string outdir;
    unsigned long int num_threads;
    OutputMode mode = OutputMode::SUMMARY;
    input(max_sim_time, num_sims, outdir, num_threads, mode);
    std::filesystem::path outdir_path = std::filesystem::path(outdir);
    if (outdir_path.is_relative()) outdir_path = runtime.project_root / outdir_path;
    outdir = outdir_path.string();
    std::filesystem::create_directories(outdir);
    std::filesystem::create_directories(outdir + "/summaries");
    const bool write_yearly = mode == OutputMode::FULL || ini_get_bool(
        runtime.config_path.string(), "Tussock Model",
        "write_yearly_during_optimization", false);
    if (write_yearly) {
        std::filesystem::create_directories(outdir + "/yearly_summaries");
    }
    if (mode == OutputMode::FULL) {
        std::filesystem::create_directories(outdir + "/sim_logs");
    }
    const unsigned long int worker_count =
        std::max<unsigned long int>(
            1,
            std::min<unsigned long int>(
                num_threads,
                static_cast<unsigned long int>(std::max(0, num_sims))
            )
        );
    // Workers dynamically claim simulations so short/extinct runs do not leave
    // CPUs idle while waiting for a long, densely populated run in the same batch.
    std::atomic<int> next_sim_id{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(worker_count));
    for (unsigned long int worker_id = 0;
         worker_id < worker_count;
         ++worker_id) {
        workers.emplace_back([&]() {
            while (true) {
                const int sim_id = next_sim_id.fetch_add(
                    1,
                    std::memory_order_relaxed
                );
                if (sim_id >= num_sims) break;
                simulate(
                    max_sim_time,
                    sim_id,
                    base_seed,
                    outdir,
                    runtime.config_path.string(),
                    runtime.param_file_path.string(),
                    mode,
                    runtime.constraint_year,
                    runtime.alive_overflow_threshold,
                    write_yearly
                );
            }
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    return 0;
}
