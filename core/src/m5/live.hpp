// live.hpp - the engine's live state for the console, whatever program drives it: a JSON document in the shape of
// q4serve's /v1/status, written whole and renamed into Q4_LIVE_DIR (default $XDG_RUNTIME_DIR/q4-live) about twice a
// second from the thread that runs the engine, and removed when the engine closes.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace m5 {

/// what a live document says (the engine fills it when one is due)
struct LiveState {
    std::string service = "m5";  // the engine, as the console names it
    std::string model;
    int max_ctx = 0, pos = 0, reading = 0;  // reading: prompt tokens of the current call not read yet
    bool busy = false;
    double uptime_s = 0;
    uint64_t read = 0, generated = 0, since_prompt = 0;  // tokens read and decoded since the start; decoded since the
                                                         // last prompt read
    std::vector<uint32_t> uses;                          // tokens routed to each expert
    std::vector<uint8_t> tiers;                          // where each expert is (Store::tiers)
    uint64_t expert_bytes = 0, lookups[3] = {0, 0, 0};   // lookups from VRAM, RAM, the checkpoint
};

class Live {
public:
    /// the document's place from Q4_LIVE_DIR, else $XDG_RUNTIME_DIR/q4-live; none (nothing written) when neither is set
    Live();
    ~Live();
    Live(const Live&) = delete;
    Live& operator=(const Live&) = delete;
    /// a document is due (half a second since the last one)
    bool due(double now) const { return !path_.empty() && now - last_ >= 0.5; }
    /// writes the document (whole, then renamed over the last one)
    void write(const LiveState& s, double now);

private:
    std::string path_, tmp_, program_;
    double last_ = -1;
};

/// the document's JSON (exposed for the test)
std::string live_json(const LiveState& s, const std::string& program, int pid);

}  // namespace m5
