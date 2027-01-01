#pragma once
#include <string>
#include <unordered_map>
#include <vector>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <cctype>
#include <cstdlib>

namespace sxpl {

// Minimal self-contained TOML reader (sections, key=value, strings, ints, floats, bools, [arrays], # comments).
class TomlConfig {
public:
    std::unordered_map<std::string, std::string> kv;

    static std::string trim(const std::string& s) {
        size_t a = 0, b = s.size();
        while (a < b && std::isspace((unsigned char)s[a])) ++a;
        while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
        return s.substr(a, b - a);
    }

    void load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("Cannot open config TOML: " + path);
        std::string line, sec;
        while (std::getline(f, line)) {
            // strip comments outside quotes
            bool in_q = false;
            std::string clean;
            for (char c : line) {
                if (c == '"' || c == '\'') in_q = !in_q;
                if (c == '#' && !in_q) break;
                clean.push_back(c);
            }
            clean = trim(clean);
            if (clean.empty()) continue;
            if (clean.front() == '[' && clean.back() == ']') {
                sec = trim(clean.substr(1, clean.size() - 2));
                continue;
            }
            size_t eq = clean.find('=');
            if (eq == std::string::npos) continue;
            std::string k = trim(clean.substr(0, eq));
            std::string v = trim(clean.substr(eq + 1));
            std::string full = sec.empty() ? k : (sec + "." + k);
            kv[full] = v;
        }
    }

    bool has(const std::string& k) const { return kv.find(k) != kv.end(); }
    std::string get_str(const std::string& k, const std::string& def = "") const {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        std::string v = trim(it->second);
        if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') || (v.front() == '\'' && v.back() == '\'')))
            return v.substr(1, v.size() - 2);
        return v;
    }
    int get_int(const std::string& k, int def) const {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        return std::stoi(trim(it->second));
    }
    float get_float(const std::string& k, float def) const {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        return std::stof(trim(it->second));
    }
    bool get_bool(const std::string& k, bool def) const {
        std::string v = get_str(k, def ? "true" : "false");
        std::transform(v.begin(), v.end(), v.begin(), ::tolower);
        return (v == "true" || v == "1" || v == "yes");
    }
    std::vector<float> get_floats(const std::string& k, const std::vector<float>& def = {}) const {
        if (!has(k)) return def;
        std::string s = get_str(k);
        if (!s.empty() && s.front() == '[') s = s.substr(1, s.size() - 2);
        std::stringstream ss(s);
        std::vector<float> out; std::string item;
        while (std::getline(ss, item, ',')) {
            item = trim(item);
            if (!item.empty()) out.push_back(std::stof(item));
        }
        return out;
    }
    std::vector<int> get_ints(const std::string& k, const std::vector<int>& def = {}) const {
        auto fs = get_floats(k, {});
        if (fs.empty()) return def;
        std::vector<int> out; for (float x : fs) out.push_back((int)x);
        return out;
    }
};

struct ModelConfig {
    // Hard architecture dims (Gate B specs)
    int vocab = 24000;
    int token_width = 1024;    // d = 1024
    int state_width = 768;     // d_s = 768
    int fiber_dim = 4;         // 4D hidden fiber z
    int n_base = 512;          // base manifold nodes
    int n_max = 2048;          // max nodes capacity (ACF can expand without new weights)
    int active_nodes = 128;    // AGE active nodes per chunk (must be in [128, 256])
    int k_geom = 8;            // AST-G neighbors
    int k_struct = 4;          // AST-S learnable structural neighbors
    int k_cross = 24;          // AST-X cross-region neighbors in [16,32]
    int k_cand_s = 64;         // candidate pool size for AST-S selection
    int k_cand_x = 48;         // candidate pool size for AST-X selection
    int n_anchors = 32;        // FCPE folding anchors (overlap groups)
    int max_group_size = 8;    // OASP overlap group size cap (2..8)
    int cheb_order = 4;        // rational Chebyshev order K=4
    int prop_iters = 4;        // Rational SXPL propagation iterations in [4,8]
    int chunk_size = 32;       // chunk length 16 or 32 per doc 8.5
    int max_context = 2048;    // max context supported

    // Sub-dimensions (internal feature widths)
    int d_ev = 640;            // Event Encoder internal channels (multiple of 32)
    int d_state_scan = 256;    // parallel causal scan state width m_t
    int d_rel_emb = 32;        // structural embedding width
    int d_xq = 64;             // cross-region context query width
    int d_edge_in = 16;        // AST edge feature count
    int d_edge_hid = 64;       // AST edge net hidden
    int d_age_hid = 256;       // AGE controller hidden
    int d_slp_q = 256;         // SLP node-query dim
    int d_slp_hid = 1536;      // SLP rational trunk hidden
    int rat_groups_u = 24;     // groups for 768 main Chebyshev (32 ch/group)
    int rat_groups_ev = 20;    // groups for 640 event Chebyshev (32 ch/group)
    int rat_groups_f1 = 16;    // groups for 512 FCPE1 (32 ch/group)
    int rat_groups_f2 = 8;     // groups for 256 FCPE2 (32 ch/group)
    int rat_groups_oa = 24;    // groups for 768 OASP (32 ch/group)
    int rat_groups_sxA = 64;   // groups for 2048 branch A (32 ch/group)
    int rat_groups_sxB = 64;   // groups for 2048 branch B (32 ch/group)
    int sx_wide = 2048;        // wide rational branch width (multiple of 32)
    int rat_groups_slp = 48;   // groups for 1536 SLP (32 ch/group)
    float rat_den_floor = 0.05f; // denominator >= floor, strictly positive and away from 0

    bool unit_test_mode = false; // if true, small test dims allowed (for gradcheck), still non-transformer

    void validate_hard_spec() const {
        if (!unit_test_mode) {
            if (vocab != 24000 || token_width != 1024 || state_width != 768) {
                throw std::runtime_error("Gate B hard spec violation: V=24000, token_width=1024, state_width=768 required");
            }
        }
        if (n_base != 512 && !unit_test_mode) throw std::runtime_error("Base nodes must be 512 in prototype_64m");
        if (n_max > 2048 || n_base < 1) throw std::runtime_error("Invalid node capacity");
        if (active_nodes < 128 || active_nodes > 256) {
            if (!unit_test_mode) throw std::runtime_error("Active nodes must be in [128,256]");
        }
        if (active_nodes > n_base) throw std::runtime_error("active_nodes must be <= n_base");
        if (k_geom != 8) throw std::runtime_error("AST-G geometric neighbors must be 8");
        if (k_cross < 16 || k_cross > 32) throw std::runtime_error("AST-X cross-region neighbors must be in [16,32]");
        if (cheb_order != 4) throw std::runtime_error("Chebyshev order K must be 4");
        if (prop_iters < 4 || prop_iters > 8) throw std::runtime_error("Propagation iterations must be in [4,8]");
        if (chunk_size != 16 && chunk_size != 32) throw std::runtime_error("Chunk size must be 16 or 32 (doc 8.5)");
        if (max_group_size < 2 || max_group_size > 8) throw std::runtime_error("Overlap group max size must be 2..8");
        if (state_width % rat_groups_u != 0 || d_ev % rat_groups_ev != 0 || sx_wide % rat_groups_sxA != 0 ||
            sx_wide % rat_groups_sxB != 0 || d_slp_hid % rat_groups_slp != 0 || d_slp_hid % 32 != 0)
            throw std::runtime_error("Chebyshev group widths must divide channel counts evenly");
        if (k_geom + k_struct + k_cross != 36 && !unit_test_mode) {
            // Allow general K via runtime k_neigh = sum; this check only informational in prototype
        }
    }

    int k_neigh() const { return k_geom + k_struct + k_cross; }
    static ModelConfig prototype_64m() { return ModelConfig{}; }
};

} // namespace sxpl
