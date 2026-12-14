// Drafts copied from a session's own context: where the 4 tokens ending at the newest token appeared before, the
// tokens that followed them there. Agent sessions repeat file contents, tool output and code, so a copy often runs far
// past what the drafter predicts; verification keeps the output exact either way.
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace q4 {

class Lookup {
public:
    void push(int32_t t) {
        h_.push_back(t);
        if (h_.size() >= 5) last_[key(h_.data() + h_.size() - 5)] = (int)h_.size() - 2;  // the 4-gram before the newest
    }
    size_t size() const { return h_.size(); }
    const std::vector<int32_t>& tokens() const { return h_; }
    /// Back to the first n tokens (a checkpoint restored); entries past them are skipped when looked up.
    void truncate(size_t n) {
        if (n < h_.size()) h_.resize(n);
    }
    /// Up to max tokens that followed the newest earlier occurrence of the context's last 4 tokens, if that occurrence
    /// matches at least min_match tokens back; their count (0: none).
    int drafts(int min_match, int max, int32_t* out) const {
        const int n = (int)h_.size();
        if (n < 4 || max < 1) return 0;
        const auto it = last_.find(key(h_.data() + n - 4));
        if (it == last_.end() || it->second > n - 2) return 0;
        const int p = it->second;
        int len = 0;
        while (len < min_match && p - len >= 0 && h_[p - len] == h_[n - 1 - len]) ++len;
        if (len < min_match) return 0;
        const int k = std::min(max, n - 1 - p);
        std::copy(h_.begin() + p + 1, h_.begin() + p + 1 + k, out);
        return k;
    }
    /// The rate a copied token is kept, updated from a round that kept m of its k copied drafts.
    static double rate_after(double rate, int m, int k) {
        return 0.8 * rate + 0.2 * (m < k ? (double)m / (m + 1) : (k + 1.0) / (k + 2.0));
    }

private:
    static uint64_t key(const int32_t* t) {
        return ((uint64_t)(uint32_t)t[0] * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)(uint32_t)t[1] << 21) ^
               ((uint64_t)(uint32_t)t[2] << 42) ^ ((uint64_t)(uint32_t)t[3] * 0xC2B2AE3D27D4EB4Full);
    }
    std::vector<int32_t> h_;
    std::unordered_map<uint64_t, int> last_;  // a 4-gram's hash -> the position of its last token, the newest
};

}  // namespace q4
