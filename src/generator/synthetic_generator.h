#pragma once
#include <cstddef>
#include <random>
#include <cmath>
#include <vector>

enum class DataDistribution {
    UNIFORM,      // Uniform random distribution
    GAUSSIAN,     // Normal/Gaussian distribution
    SKEWED,       // Skewed distribution (more values on one side)
    CLUSTERED,    // Clustered values
    LINEAR,       // Linear trend
    SINUSOIDAL    // Sinusoidal pattern
};

template<typename Dtype>
class SyntheticDataCubeGenerator {
private:
    std::mt19937_64 rng;
    
public:
    SyntheticDataCubeGenerator(uint64_t seed = 42) : rng(seed) {}
    
    // Generate uniform random values
    template<typename Container>
    void fill_uniform(Container& cube, Dtype min_val, Dtype max_val) {
        std::uniform_real_distribution<Dtype> dist(min_val, max_val);
        for (auto& val : cube) {
            val = dist(rng);
        }
    }
    
    // Generate Gaussian distribution
    template<typename Container>
    void fill_gaussian(Container& cube, Dtype mean, Dtype stddev) {
        std::normal_distribution<Dtype> dist(mean, stddev);
        for (auto& val : cube) {
            val = dist(rng);
        }
    }
    
    // Generate skewed distribution (positive skew - more small values)
    template<typename Container>
    void fill_skewed(Container& cube, Dtype scale = 1.0) {
        std::exponential_distribution<Dtype> dist(1.0 / scale);
        for (auto& val : cube) {
            val = dist(rng);
        }
    }
    
    // Generate clustered data (multiple Gaussian clusters)
    template<typename Container>
    void fill_clustered(Container& cube, size_t num_clusters, Dtype cluster_spread) {
        std::uniform_int_distribution<size_t> cluster_dist(0, num_clusters - 1);
        std::normal_distribution<Dtype> offset_dist(0, cluster_spread);
        
        // Generate cluster centers
        std::vector<Dtype> centers(num_clusters);
        std::uniform_real_distribution<Dtype> center_dist(0.0, 100.0);
        for (auto& c : centers) {
            c = center_dist(rng);
        }
        
        // Assign values to clusters
        for (auto& val : cube) {
            size_t cluster_id = cluster_dist(rng);
            val = centers[cluster_id] + offset_dist(rng);
            val = std::max(Dtype(0), val); // Keep non-negative
        }
    }
    
    // Generate linear trend
    template<typename Container>
    void fill_linear_trend(Container& cube, size_t total_size) {
        std::uniform_real_distribution<Dtype> noise_dist(-1.0, 1.0);
        for (size_t i = 0; i < total_size; ++i) {
            Dtype trend = (i / static_cast<Dtype>(total_size)) * 100.0;
            Dtype noise = noise_dist(rng);
            cube[i] = trend + noise;
        }
    }
    
    // Generate sinusoidal pattern
    template<typename Container>
    void fill_sinusoidal(Container& cube, size_t total_size, Dtype frequency = 0.01) {
        std::uniform_real_distribution<Dtype> noise_dist(-1.0, 1.0);
        for (size_t i = 0; i < total_size; ++i) {
            Dtype sine_val = 50.0 + 50.0 * std::sin(2.0 * M_PI * frequency * i);
            Dtype noise = noise_dist(rng);
            cube[i] = sine_val + noise;
        }
    }
};
