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
    long long z_adjusts = 0;
    double max_penetration = 0.0;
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

static inline bool should_prune_dead(const Tiller& t) {
    constexpr double EPS_R = 1e-6;
    constexpr double EPS_A = 1e-6;
    constexpr double EPS_M = 1e-8;
    if (t.getStatus() == 1) return false;
    const double r = t.getEffectiveFootprintRadius();
    const double la = t.getLeafArea();
    const double dla = t.getDeadLeafArea();
    const double dlm = t.getDeadLeafMass();
    const double rnv = t.getRootNecroVol();
    const double rnvc = t.getRootNecroVolCum();
    const double rnm = t.getRootNecroMass();
    const double rnmc = t.getRootNecroMassCum();
    return (std::abs(r) <= EPS_R)
        && (std::abs(la) <= EPS_A)
        && (std::abs(dla) <= EPS_M)
        && (std::abs(dlm) <= EPS_M)
        && (std::abs(rnv) <= EPS_M)
        && (std::abs(rnm) <= EPS_M)
        && (std::abs(rnvc) <= EPS_M)
        && (std::abs(rnmc) <= EPS_M);
}

// One reusable workspace per worker thread. The spatial grid is a snapshot
// of positions at the start of each pass, exactly as in the original solver.
struct OverlapCell {
    int x, y;
    int head = -1;
    int neighbor_heads[9];
    int neighbor_count = 0;
};

struct OverlapWorkspace {
    std::vector<double> radii, pass_x, pass_y;
    std::vector<int> next_in_cell, cell_x, cell_y, cell_id, dense_grid;
    std::vector<OverlapCell> cells;
    std::unordered_map<std::uint64_t, int> sparse_grid;
};

void resolveOverlaps(std::vector<Tiller>& tillers, OverlapStats& stats) {
    const auto t0 = std::chrono::high_resolution_clock::now();
    stats = OverlapStats{};
    const int n = static_cast<int>(tillers.size());
    if (n < 2) {
        stats.ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t0).count();
        return;
    }
    constexpr int MAX_PASSES = 40;
    constexpr double SLOP_CM = 0.001;
    constexpr double STIFFNESS = 0.90;
    constexpr double EPS_D2 = 1e-24;
    // Bound dense allocation; sparse or unusually wide grids use hashing.
    constexpr std::size_t MAX_DENSE_CELLS = 1024 * 1024;
    static thread_local OverlapWorkspace ws;
    const auto count = static_cast<std::size_t>(n);
    ws.radii.resize(count);
    ws.pass_x.resize(count);
    ws.pass_y.resize(count);
    ws.next_in_cell.resize(count);
    ws.cell_x.resize(count);
    ws.cell_y.resize(count);
    ws.cell_id.resize(count);
    ws.cells.reserve(count);
    auto& radii = ws.radii;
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
    for (int pass = 0; pass < MAX_PASSES; ++pass) {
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
        // Evaluate five displacement distances along the collision normal.
        // Scores are the sum of squared residual penetrations with third
        // parties (living and dead). The focal pair is excluded because its
        // separation is the same for every split of the correction.
        //
        // The grid is frozen for each pass, but scores use current positions.
        // Expand queries by the largest displacement from the pass-start
        // positions, so moved neighbors cannot disappear from the score.
        constexpr std::array<double, 5> shares{{0.0, 0.25, 0.5, 0.75, 1.0}};
        auto resistance = [&](int moving, int partner, double mx, double my) {
            std::array<double, 5> score{};
            const double x = tillers[moving].getX();
            const double y = tillers[moving].getY();
            const double reach = radii[moving] + 0.5 * max_interaction_distance;
            const double left = std::min(x, x + mx) - reach;
            const double right = std::max(x, x + mx) + reach;
            const double bottom = std::min(y, y + my) - reach;
            const double top = std::max(y, y + my) + reach;
            const auto cell_bound = [&](double pos, int lo, int hi) {
                return static_cast<std::int64_t>(std::clamp(
                    std::floor(pos / cell_size), static_cast<double>(lo), static_cast<double>(hi)));
            };
            const auto x0 = cell_bound(left - max_drift_x, min_x, max_x);
            const auto x1 = cell_bound(right + max_drift_x, min_x, max_x);
            const auto y0 = cell_bound(bottom - max_drift_y, min_y, max_y);
            const auto y1 = cell_bound(top + max_drift_y, min_y, max_y);
            std::array<double, 5> px{}, py{};
            for (std::size_t a = 0; a < shares.size(); ++a) {
                px[a] = x + shares[a] * mx;
                py[a] = y + shares[a] * my;
            }
            auto visit = [&](int head) {
                for (int k = head; k != -1; k = next_in_cell[k]) {
                    if (k == moving || k == partner) continue;
                    const double kx = tillers[k].getX();
                    const double ky = tillers[k].getY();
                    if (kx < left || kx > right || ky < bottom || ky > top) continue;
                    const double allowed = radii[moving] + radii[k] - SLOP_CM;
                    if (allowed <= 0.0) continue;
                    const double allowed2 = allowed * allowed;
                    // Reject neighbors outside the swept segment before
                    // considering any of the five trial locations.
                    const double sx = std::max({std::min(x, x + mx) - kx,
                                                kx - std::max(x, x + mx), 0.0});
                    const double sy = std::max({std::min(y, y + my) - ky,
                                                ky - std::max(y, y + my), 0.0});
                    if (sx * sx + sy * sy >= allowed2) continue;
                    for (std::size_t a = 0; a < shares.size(); ++a) {
                        const double dx = px[a] - kx, dy = py[a] - ky;
                        const double d2 = dx * dx + dy * dy;
                        if (d2 < allowed2) {
                            const double p = allowed - std::sqrt(d2);
                            score[a] += p * p;
                        }
                    }
                }
            };
            // Avoid enumerating vast empty rectangles for unusually sparse
            // geometries. Both branches visit each relevant cell once.
            const long double area = static_cast<long double>(x1 - x0 + 1)
                                   * static_cast<long double>(y1 - y0 + 1);
            if (area > static_cast<long double>(cells.size()) * 2.0L) {
                for (const auto& cell : cells) {
                    if (cell.x >= x0 && cell.x <= x1 && cell.y >= y0 && cell.y <= y1)
                        visit(cell.head);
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
                        if (id != -1) visit(cells[id].head);
                    }
                }
            }
            return score;
        };
        long long overlaps_this_pass = 0;
        double max_penetration_this_pass = 0.0;
        for (int i = 0; i < n; ++i) {
            const auto& cell = cells[ws.cell_id[i]];
            for (int k = 0; k < cell.neighbor_count; ++k) {
                // Lists are descending. Once j <= i, no later member can
                // qualify. Original candidate counts are preserved.
                for (int j = cell.neighbor_heads[k]; j > i; j = next_in_cell[j]) {
                    stats.candidates++;
                    const double radius_sum = radii[i] + radii[j];
                    if (radius_sum <= SLOP_CM) continue;
                    // Read live positions: previous corrections can move i or j.
                    const double dx = tillers[j].getX() - tillers[i].getX();
                    const double dy = tillers[j].getY() - tillers[i].getY();
                    const double distance_squared = dx * dx + dy * dy;
                    if (distance_squared >= radius_sum * radius_sum) continue;
                    const bool coincident = distance_squared <= EPS_D2;
                    const double distance = coincident ? 0.0 : std::sqrt(distance_squared);
                    const double penetration = radius_sum - distance;
                    // Avoid normalization/trigonometry for tolerated overlaps;
                    // retain the exact original penetration comparison.
                    if (penetration <= SLOP_CM) continue;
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
                    const double correction = STIFFNESS * (penetration - SLOP_CM);
                    const double mx = correction * unit_x;
                    const double my = correction * unit_y;
                    const auto cost_i = resistance(i, j, -mx, -my);
                    const auto cost_j = resistance(j, i, mx, my);
                    // Start at 50:50; prefer the least asymmetric split on
                    // ties. This minimizes squared pair displacement among
                    // the tied alternatives and avoids gratuitous translation.
                    int best = 2;
                    double best_cost = cost_i[2] + cost_j[2];
                    for (const int a : {1, 3, 0, 4}) {
                        const double cost = cost_i[a] + cost_j[4 - a];
                        if (cost < best_cost - 1e-14) {
                            best = a;
                            best_cost = cost;
                        }
                    }
                    const double fraction_i = shares[best];
                    const double fraction_j = 1.0 - fraction_i;
                    tillers[i].translate(-fraction_i * mx, -fraction_i * my);
                    tillers[j].translate(fraction_j * mx, fraction_j * my);
                    for (int moved : {i, j}) {
                        max_drift_x = std::max(max_drift_x, std::abs(tillers[moved].getX() - ws.pass_x[moved]));
                        max_drift_y = std::max(max_drift_y, std::abs(tillers[moved].getY() - ws.pass_y[moved]));
                    }
                    overlaps_this_pass++;
                    max_penetration_this_pass = std::max(max_penetration_this_pass, penetration);
                }
            }
        }
        stats.passes = pass + 1;
        stats.overlapped += overlaps_this_pass;
        stats.max_penetration = std::max(stats.max_penetration, max_penetration_this_pass);
        if (overlaps_this_pass == 0) break;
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
        << "n_birth_events,n_death_events\n";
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
            << "leaf_area_mean,overflow\n";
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
            << "Overlapped\tZ_adjusts\tMaxPen\tOverlap_ms\n";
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
    // ---------------------------------------------------------------------
    // Annual simulation
    // ---------------------------------------------------------------------
    for (int time_step = 0;
         time_step <= max_sim_time;
         ++time_step) {
        final_t = time_step;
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
        std::vector<Tiller> step_data;
        std::vector<Tiller> newTillers;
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
                const bool survived = dis(gen) < p_survive;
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
                if (!should_prune_dead(tiller)) {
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
        int n_total = static_cast<int>(step_data.size());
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
        step_data.erase(
            std::remove_if(
                step_data.begin(),
                step_data.end(),
                [](const Tiller& t) {
                    return
                        t.getEffectiveFootprintRadius()
                        <= 1e-6;
                }
            ),
            step_data.end()
        );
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
                << '\n';
            for (const Tiller& data : step_data) {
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
            }
        }
        previous_step = std::move(step_data);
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
    summary << ',' << birth_radial.n_events << ',' << death_radial.n_events << '\n';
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
