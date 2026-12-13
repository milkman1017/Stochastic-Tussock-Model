#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>

class Tiller {
public:
    static constexpr float SLA_CM2_PER_G = 98.0f;
    // IPM leaf area remains in mm^2, the units of the 2016/2017 fitted data.
    // Convert to cm^2 only for physical density and biomass calculations.
    static constexpr double MM2_PER_CM2 = 100.0;
    // Curasi SR, Fetcher N, Wright KS, Weldon DP, Rocha AV (2023).
    // Insights into the tussock growth form with model-data fusion.
    // New Phytologist 239:562-575. doi:10.1111/nph.18751.
    // Data archive: doi:10.5281/zenodo.6896732.
    // Power-law allocation fitted by nonlinear least squares to per-tiller
    // means from 35 matched AK harvests (all_data.xlsx/pluck and
    // tussock_allometry.csv): A=9800*green_leaf_mass/N_alive (mm2),
    // R=live_root_mass/N_alive (g). This replaces the fixed root:leaf ratio
    // to allow size-dependent allocation and emergent tussock productivity.
    // Transfer of tussock-average allometry/residual CV to individual tillers
    // is a model assumption, NOT measured individual-tiller allometry.
    // See scripts/fit_root_allocation.py for the reproducible calibration.
    static constexpr double ROOT_REFERENCE_LEAF_AREA_MM2 = 330.3580097344618;
    static constexpr double ROOT_REFERENCE_MASS_G = 0.052502677157650342;
    static constexpr double ROOT_ALLOCATION_EXPONENT = 1.6947739802113035;
    static constexpr double ROOT_ALLOCATION_CV = 0.65247075246656416;
    // Gallois et al. (2025), doi:10.1111/gcb.70153; data doi:10.5281/zenodo.15024475.
    // Default seasonal correction: ratio of mean whole-core root dry mass /
    // sampled volume at P3 vs P2 in 5 paired Toolik graminoid plots (2022).
    // Corrects peak-season standing root biomass for late-season accumulation;
    // not a species-specific measurement of gross production or turnover.
    // Fixed, externally derived; never optimized against tussock morphology.
    static constexpr double ROOT_SEASONAL_MULTIPLIER_DEFAULT = 2.4621363636089337;
    static double leafMassG(double leaf_area_mm2) {
        return std::max(0.0, leaf_area_mm2) / (MM2_PER_CM2 * SLA_CM2_PER_G);
    }
    static double sampleRootMassG(double leaf_area_mm2, std::mt19937& rng) {
        const double cv2 = ROOT_ALLOCATION_CV * ROOT_ALLOCATION_CV;
        std::gamma_distribution<double> multiplier(1.0 / cv2, cv2);
        return ROOT_REFERENCE_MASS_G * std::pow(std::max(0.0, leaf_area_mm2) /
            ROOT_REFERENCE_LEAF_AREA_MM2, ROOT_ALLOCATION_EXPONENT) * multiplier(rng);
    }
    // Pooled positive median of the 2016 and 2017 Leaf Area columns.
    // Radius prior bounds: Curasi et al. (2023), doi:10.1111/nph.18751;
    // archived model/data doi:10.5281/zenodo.6896732.
    static constexpr double FOOTPRINT_REFERENCE_LEAF_AREA_MM2 = 310.3036469;
    static constexpr double FOOTPRINT_REFERENCE_RADIUS_MIN_CM = 0.125;
    static constexpr double FOOTPRINT_REFERENCE_RADIUS_MAX_CM = 0.765;
    static constexpr double FOOTPRINT_DECAY_RATE = 0.08;
    static constexpr double ROOT_NECRO_DECAY_RATE = 0.07;
    static constexpr float LEAF_NECRO_RETENTION = 0.75f;
    // Radius, not diameter. Only dead tillers are eligible.
    static constexpr double MECHANICAL_REMOVAL_RADIUS_CM = 0.10;

    Tiller(int age, double reference_footprint_radius_cm, double x, double y,
           double z, bool status, float leaf_area,
           float dead_leaf_area = 0.0f,
           int tiller_id = -1, int parent_tiller_id = -1)
        : age(age), reference_footprint_radius(std::clamp(reference_footprint_radius_cm,
              FOOTPRINT_REFERENCE_RADIUS_MIN_CM, FOOTPRINT_REFERENCE_RADIUS_MAX_CM)),
          effective_footprint_radius(0.0), x(x), y(y), z(z),
          status(status), leaf_area(leaf_area), dead_leaf_area(dead_leaf_area),
          tiller_id(tiller_id), parent_tiller_id(parent_tiller_id) {
        if (status) updateEffectiveFootprintRadiusFromLeafArea();
    }
    double getReferenceFootprintRadius() const { return reference_footprint_radius; }
    double getEffectiveFootprintRadius() const { return effective_footprint_radius; }
    double getRadius() const { return getEffectiveFootprintRadius(); }
    double getX() const { return x; }
    double getY() const { return y; }
    double getZ() const { return z; }
    bool getStatus() const { return status; }
    int getAge() const { return age; }
    int getLifetimeDaughters() const { return lifetime_daughters; }
    int getPreviousYearDaughters() const { return previous_year_daughters; }
    void resetPreviousYearDaughters() { previous_year_daughters = 0; }
    void recordDaughter() { ++lifetime_daughters; ++previous_year_daughters; }
    float getLeafArea() const { return leaf_area; }
    float getDeadLeafArea() const { return dead_leaf_area; }
    int getTillerId() const { return tiller_id; }
    int getParentTillerId() const { return parent_tiller_id; }
    void setTillerId(int id) { tiller_id = id; }
    void setParentTillerId(int id) { parent_tiller_id = id; }
    double getDeadLeafMass() const { return leafMassG(dead_leaf_area); }
    double getLiveLeafMass() const { return status ? leafMassG(leaf_area) : 0.0; }
    double getLiveRootMass() const { return live_root_mass_g; }
    void sampleLiveRootMass(std::mt19937& rng) {
        live_root_mass_g = status ? sampleRootMassG(leaf_area, rng) : 0.0;
    }
    void clearLiveRootMass() { live_root_mass_g = 0.0; }

    bool eligibleForMechanicalRemoval() const {
        return !status && effective_footprint_radius <= MECHANICAL_REMOVAL_RADIUS_CM;
    }
    void retireFootprint() {
        if (!status) effective_footprint_radius = 0.0;
    }
    static double sampleReferenceFootprintRadius(std::mt19937& gen) {
        std::uniform_real_distribution<double> radius_prior(
            FOOTPRINT_REFERENCE_RADIUS_MIN_CM, FOOTPRINT_REFERENCE_RADIUS_MAX_CM);
        return radius_prior(gen);
    }
    static double effectiveFootprintRadiusFromLeafArea(float area_mm2, double reference_radius_cm) {
        const double area = std::max(0.0, static_cast<double>(area_mm2));
        const double reference_radius = std::clamp(reference_radius_cm,
            FOOTPRINT_REFERENCE_RADIUS_MIN_CM, FOOTPRINT_REFERENCE_RADIUS_MAX_CM);
        const double raw_radius = reference_radius * std::sqrt(area / FOOTPRINT_REFERENCE_LEAF_AREA_MM2);
        return std::clamp(raw_radius, FOOTPRINT_REFERENCE_RADIUS_MIN_CM, FOOTPRINT_REFERENCE_RADIUS_MAX_CM);
    }
    void updateEffectiveFootprintRadiusFromLeafArea() {
        const double next = effectiveFootprintRadiusFromLeafArea(leaf_area, reference_footprint_radius);
        effective_footprint_radius = next;
    }
    void setStatus(bool new_status) { status = new_status; }
    void addZ(double dz) { z += dz; }
    void mature(int age_growth) { age += age_growth; z += 0.2; }
    void setLeafArea(float new_leaf_area) {
        leaf_area = std::max(0.0f, new_leaf_area);
        if (status) updateEffectiveFootprintRadiusFromLeafArea();
    }
    void grow_leaves(float area_change) {
        leaf_area = std::max(0.0f, leaf_area + area_change);
        if (status) updateEffectiveFootprintRadiusFromLeafArea();
    }
    bool isOverlapping(const Tiller& other) const {
        const double dx = x - other.getX(), dy = y - other.getY();
        const double distance_squared = dx * dx + dy * dy;
        const double combined_footprint_radius = getEffectiveFootprintRadius() + other.getEffectiveFootprintRadius();
        return distance_squared <= combined_footprint_radius * combined_footprint_radius;
    }
    void move(double move_angle, double move_distance) {
        translate(move_distance * std::cos(move_angle), move_distance * std::sin(move_angle));
    }
    void translate(double dx, double dy) {
        x += dx; y += dy;
    }
    void accumulateDeadLeafArea(float prev_leaf_area) {
        dead_leaf_area = std::max(0.0f, LEAF_NECRO_RETENTION * dead_leaf_area + prev_leaf_area);
    }
    void decay() {
        leaf_area = 0.0f;
        effective_footprint_radius *= std::exp(-FOOTPRINT_DECAY_RATE / 2.0);
        dead_leaf_area *= LEAF_NECRO_RETENTION;
        clearLiveRootMass();
        if (effective_footprint_radius < 0.0) effective_footprint_radius = 0.0;
        if (dead_leaf_area < 0.0f) dead_leaf_area = 0.0f;
    }
    Tiller makeDaughter(int new_id, std::mt19937& gen) const {
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        std::uniform_real_distribution<double> insertion_fraction(0.35, 0.65);
        static constexpr double PI = 3.14159265358979323846;
        static constexpr float DAUGHTER_LEAF_AREA_MM2 = 50.0f;
        const double daughter_reference_radius = sampleReferenceFootprintRadius(gen);
        const double daughter_effective_radius = effectiveFootprintRadiusFromLeafArea(
            DAUGHTER_LEAF_AREA_MM2, daughter_reference_radius);
        const double combined_radius = getEffectiveFootprintRadius() + daughter_effective_radius;
        const double daughter_distance = combined_radius * insertion_fraction(gen);
        const double daughter_angle = 2.0 * PI * unit(gen);
        const double x_offset = daughter_distance * std::cos(daughter_angle);
        const double y_offset = daughter_distance * std::sin(daughter_angle);
        const double z_offset = 0.1 * unit(gen);
        return Tiller(1, daughter_reference_radius, x + x_offset, y + y_offset,
            z + z_offset, true, DAUGHTER_LEAF_AREA_MM2, 0.0f, new_id, tiller_id);
    }
private:
    int age;
    // Reproductive history starts at zero for every new tiller, including founders.
    int lifetime_daughters = 0;
    int previous_year_daughters = 0;
    double reference_footprint_radius;
    double effective_footprint_radius;
    double x, y, z;
    bool status;
    float leaf_area, dead_leaf_area; // mm^2
    double live_root_mass_g = 0.0;
    int tiller_id, parent_tiller_id;
};
