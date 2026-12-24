#include "live.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>

namespace m5 {

namespace {

constexpr int CELLS = 576;  // the console's expert map: every (layer, expert) in this many slices

std::string program_name() {
    std::ifstream f("/proc/self/comm");
    std::string s;
    std::getline(f, s);
    return s.empty() ? "m5" : s;
}

template <class T>
void list(std::string& o, const std::vector<T>& v) {
    o += '[';
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) o += ',';
        o += std::to_string(v[i]);
    }
    o += ']';
}

// each slice's routes and the slowest tier (0 VRAM, 2 RAM, 3 the checkpoint) holding a quarter or more of them,
// counting each expert's routes plus one
void cells(std::string& o, const LiveState& s) {
    const size_t n = std::min(s.uses.size(), s.tiers.size());
    std::vector<uint64_t> uses(n ? CELLS : 0, 0);
    std::vector<int> tier(n ? CELLS : 0, 0);
    for (size_t c = 0; n && c < CELLS; ++c) {
        const size_t a = c * n / CELLS, b = std::min(n, std::max((c + 1) * n / CELLS, a + 1));
        uint64_t w[4] = {0, 0, 0, 0};
        for (size_t k = a; k < b; ++k) {
            uses[c] += s.uses[k];
            w[s.tiers[k] <= 1 ? 0 : s.tiers[k] == 2 ? 2 : 3] += uint64_t(s.uses[k]) + 1;
        }
        const uint64_t all = w[0] + w[1] + w[2] + w[3];
        for (int t = 3; t >= 0; --t)
            if (w[t] * 4 >= all) {
                tier[c] = t;
                break;
            }
    }
    o += "\"expert_cells\":{\"total\":" + std::to_string(n) + ",\"uses\":";
    list(o, uses);
    o += ",\"tier\":";
    list(o, tier);
    o += '}';
}

std::string quoted(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        if (static_cast<unsigned char>(c) >= 0x20) o += c;
    }
    return o + '"';
}

}  // namespace

std::string live_json(const LiveState& s, const std::string& program, int pid) {
    uint64_t t[4] = {0, 0, 0, 0};  // VRAM, RAM alone, the checkpoint alone, in RAM
    for (uint8_t x : s.tiers) {
        ++t[x <= 1 ? 0 : x == 2 ? 1 : 2];
        t[3] += x == 1 || x == 2;
    }
    const std::string busy = s.busy ? "true" : "false";
    std::string o = "{\"service\":" + quoted(s.service) + ",\"program\":" + quoted(program) +
                    ",\"pid\":" + std::to_string(pid) + ",\"model\":" + quoted(program + " " + s.model) +
                    ",\"max_context\":" + std::to_string(s.max_ctx);
    char up[32];
    std::snprintf(up, sizeof up, "%.1f", s.uptime_s);
    o += ",\"uptime_s\":" + std::string(up) + ",\"generated\":" + std::to_string(s.generated) +
         ",\"read\":" + std::to_string(s.read) +
         ",\"concurrency\":{\"serving\":1,\"busy\":" + std::to_string(int(s.busy)) + ",\"queued\":0},\"budget\":0";
    o += ",\"sessions\":[{\"busy\":" + busy + ",\"position\":" + std::to_string(s.pos) +
         ",\"reading\":" + std::to_string(s.reading) + ",\"generated\":" + std::to_string(s.since_prompt) +
         ",\"tok_s\":0,\"cells\":" + std::to_string(s.max_ctx) + ",\"vram_cells\":" + std::to_string(s.max_ctx) + "}],";
    cells(o, s);
    o += ",\"expert_tiers\":{\"vram\":" + std::to_string(t[0]) + ",\"ram\":" + std::to_string(t[1]) +
         ",\"file\":" + std::to_string(t[2]) + ",\"in_ram\":" + std::to_string(t[3]) + "}";
    o += ",\"expert_bytes\":" + std::to_string(s.expert_bytes) +
         ",\"lookups\":{\"vram\":" + std::to_string(s.lookups[0]) + ",\"ram\":" + std::to_string(s.lookups[1]) +
         ",\"file\":" + std::to_string(s.lookups[2]) + "}";
    o += ",\"requests\":[],\"lines\":[],\"totals\":{\"requests\":0,\"input\":" + std::to_string(s.read) +
         ",\"cached\":0,\"output\":" + std::to_string(s.generated) + ",\"prefill_s\":0,\"decode_s\":0}}";
    return o;
}

Live::Live() : program_(program_name()) {
    std::string dir;
    if (const char* d = std::getenv("Q4_LIVE_DIR"))
        dir = d;
    else if (const char* r = std::getenv("XDG_RUNTIME_DIR"))
        dir = std::string(r) + "/q4-live";
    if (dir.empty()) return;
    mkdir(dir.c_str(), 0700);
    path_ = dir + "/" + std::to_string(getpid()) + ".json";
    tmp_ = path_ + ".tmp";
}

Live::~Live() {
    if (!path_.empty()) std::remove(path_.c_str());
}

void Live::write(const LiveState& s, double now) {
    last_ = now;
    const std::string doc = live_json(s, program_, int(getpid()));
    {
        std::ofstream f(tmp_, std::ios::trunc);
        if (!f || !(f << doc)) return;  // the console misses one beat; the engine goes on
    }
    std::rename(tmp_.c_str(), path_.c_str());
}

}  // namespace m5
