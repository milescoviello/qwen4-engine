#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace m5 {

struct LiveState {
    std::string service = "m5";
    std::string model;
    int max_ctx = 0, pos = 0, reading = 0;
    bool busy = false;
    double uptime_s = 0;
    uint64_t read = 0, generated = 0, since_prompt = 0;
    std::vector<uint32_t> uses;
    std::vector<uint8_t> tiers;
    uint64_t expert_bytes = 0, lookups[3] = {0, 0, 0};
};

class Live {
public:
    Live();
    ~Live();
    Live(const Live&) = delete;
    Live& operator=(const Live&) = delete;
    bool due(double now) const { return !path_.empty() && now - last_ >= 0.5; }
    void write(const LiveState& s, double now);

private:
    std::string path_, tmp_, program_;
    double last_ = -1;
};

std::string live_json(const LiveState& s, const std::string& program, int pid);

}  // namespace m5
