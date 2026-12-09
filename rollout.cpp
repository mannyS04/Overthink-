// One imagined mission. Navigation can read only the simulated camera history.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <random>
#include <tuple>
#include <vector>

namespace {
constexpr int side = 25, cells = side * side, horizon = 20;
enum Feature : uint8_t { unseen, empty, sample, hazard, collected };
using Grid = std::array<uint8_t, cells>;

int distance(int a, int b) {
    return std::abs(a / side - b / side) + std::abs(a % side - b % side);
}

struct Geometry {
    std::array<std::vector<int>, cells> neighbors, footprint, nearest;
    Geometry() {
        for (int a = 0; a < cells; ++a) {
            for (int b = 0; b < cells; ++b) {
                int d = distance(a, b);
                if (d == 1) neighbors[a].push_back(b);
                if (d <= 2) footprint[a].push_back(b);
                nearest[a].push_back(b);
            }
            std::stable_sort(nearest[a].begin(), nearest[a].end(),
                [a](int b, int c) { return distance(a, b) < distance(a, c); });
        }
    }
};
const Geometry geometry;

struct Route {
    int cost = std::numeric_limits<int>::max();
    int goal = cells;
    bool sample_target = false;
    std::vector<int> path;
};

// For tied minimum-weight paths, match Week 1 A*'s queue order and step limit.
Route astar(const Grid& seen, int start, int goal, int battery) {
    auto weight = [&](int cell) { return seen[cell] == hazard ? 3 : 1; };
    if (start == goal) {
        if (battery < 2) return {};
        auto& near = geometry.neighbors[start];
        int via = *std::min_element(near.begin(), near.end(),
            [&](int a, int b) { return weight(a) < weight(b); });
        return {weight(via) + weight(start), goal, true, {via, start}};
    }
    if (distance(start, goal) > battery) return {};
    // A Manhattan path through normal cells attains the A* lower bound.
    // Reconstruct from the lowest-index predecessor, as in the A* queue.
    std::vector<int> reverse;
    int current = goal;
    while (current != start && weight(current) == 1) {
        reverse.push_back(current);
        for (int p : geometry.neighbors[current]) {
            if (distance(p, start) < distance(current, start)) {
                current = p;
                break;
            }
        }
    }
    if (current == start) {
        std::reverse(reverse.begin(), reverse.end());
        return {int(reverse.size()), goal, false, std::move(reverse)};
    }
    struct Node { int cell, steps, cost, parent; };
    std::vector<Node> nodes{{start, 0, 0, -1}};
    using Entry = std::tuple<int, int, int, int, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    queue.emplace(distance(start, goal), 0, 0, start, 0);
    std::array<std::vector<int>, cells> labels;
    labels[start].push_back(0);
    while (!queue.empty()) {
        auto [f, cost, steps, cell, id] = queue.top();
        queue.pop();
        if (nodes[id].cost < 0) continue;
        if (cell == goal) {
            std::vector<int> path;
            for (int i = id; nodes[i].parent >= 0; i = nodes[i].parent)
                path.push_back(nodes[i].cell);
            std::reverse(path.begin(), path.end());
            return {cost, goal, false, std::move(path)};
        }
        for (int other : geometry.neighbors[cell]) {
            int h = distance(other, goal), s = steps + 1, c = cost + weight(other);
            if (s + h > battery) continue;
            auto& ids = labels[other];
            if (std::any_of(ids.begin(), ids.end(), [&](int i) {
                return nodes[i].steps <= s && nodes[i].cost <= c;
            })) continue;
            ids.erase(std::remove_if(ids.begin(), ids.end(), [&](int i) {
                if (nodes[i].steps < s || nodes[i].cost < c) return false;
                nodes[i].cost = -1;
                return true;
            }), ids.end());
            int next = int(nodes.size());
            nodes.push_back({other, s, c, id});
            ids.push_back(next);
            queue.emplace(c + h, c, s, other, next);
        }
    }
    return {};
}

Route greedy_route(const Grid& seen, const std::vector<int>& samples, int pos, int battery) {
    Route best;
    auto consider = [&](int goal, bool target) {
        int lower = distance(pos, goal);
        if (lower > battery || std::tie(lower, goal) >= std::tie(best.cost, best.goal)) return;
        Route route = astar(seen, pos, goal, battery);
        if (std::tie(route.cost, route.goal) < std::tie(best.cost, best.goal)) {
            best = std::move(route);
            best.sample_target = target;
        }
    };
    // A global minimum survives the four-sample or per-sector frontier filter.
    for (int cell : samples) if (seen[cell] == sample) consider(cell, true);
    if (!best.path.empty()) return best;
    for (int cell : geometry.nearest[pos]) {
        if (distance(pos, cell) > std::min(best.cost, battery)) break;
        if (seen[cell] == unseen) continue;
        auto& near = geometry.neighbors[cell];
        if (std::any_of(near.begin(), near.end(), [&](int p) { return seen[p] == unseen; }))
            consider(cell, false);
    }
    return best;
}

struct Posterior {
    const uint8_t* terrain;
    std::array<int, 4> alpha{}, beta{};
    std::array<double, 4> rates{};
    bool flat;
    double hazard_rate;
    std::mt19937_64 rng;
    Posterior(const uint8_t* zones, const int* counts, bool pooled, bool posterior_mean,
              double risk, uint64_t seed)
        : terrain(zones), flat(pooled), hazard_rate(risk), rng(seed) {
        for (int i = 0; i < (flat ? 1 : 4); ++i) {
            alpha[i] = counts[2*i];
            beta[i] = counts[2*i+1];
            if (posterior_mean) {
                rates[i] = double(alpha[i]) / (alpha[i] + beta[i]);
                continue;
            }
            double a = std::gamma_distribution<double>(alpha[i])(rng);
            double b = std::gamma_distribution<double>(beta[i])(rng);
            rates[i] = a / (a + b);
        }
    }
    // Conditional independent cell draws can be deferred until first camera contact.
    Feature reveal(int cell) {
        int z = flat ? 0 : terrain[cell];
        if (std::generate_canonical<double, 53>(rng) < hazard_rate) return hazard;
        bool present = std::generate_canonical<double, 53>(rng) < rates[z];
        if (present) ++alpha[z]; else ++beta[z];
        return present ? sample : empty;
    }
};
} // namespace

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

// Optional trace buffers record the path, cumulative scores and final camera memory.
EXPORT int simulate_with_belief_mode(const uint8_t* terrain, const uint8_t* history, const int* counts,
        int flat, int posterior_mean, double risk, uint64_t seed, int pos, int battery, const int* root_path,
        int length, int target, int* positions, int* scores, uint8_t* final_memory, int* moves) {
    Posterior world(terrain, counts, flat, posterior_mean, risk, seed);
    Grid seen;
    std::copy_n(history, cells, seen.begin());
    std::vector<int> samples;
    for (int i = 0; i < cells; ++i) if (seen[i] == sample) samples.push_back(i);
    Route route{0, root_path[length-1], bool(target), {root_path, root_path + length}};
    int steps = 0, score = 0;
    while (!route.path.empty() && battery > 0 && steps < horizon) {
        for (auto it = route.path.begin(); it != route.path.end(); ++it) {
            pos = *it;
            --battery;
            if (seen[pos] == sample) {
                score += 10;
                seen[pos] = collected;
            } else if (seen[pos] == hazard) score -= 2;

            bool replan = false;
            for (int cell : geometry.footprint[pos]) {
                if (seen[cell] != unseen) continue;
                seen[cell] = world.reveal(cell);
                if (seen[cell] == sample) {
                    samples.push_back(cell);
                    if (!route.sample_target) replan = true;
                } else if (seen[cell] == hazard &&
                           std::find(it + 1, route.path.end(), cell) != route.path.end())
                    replan = true;
            }
            if (positions) {
                positions[steps] = pos;
                scores[steps] = score;
            }
            ++steps;
            if (replan || steps == horizon || battery == 0) break;
        }
        if (steps < horizon && battery > 0)
            route = greedy_route(seen, samples, pos, battery);
    }
    if (final_memory) std::copy(seen.begin(), seen.end(), final_memory);
    if (moves) *moves = steps;
    return score;
}
