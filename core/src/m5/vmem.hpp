// vmem.hpp - device memory that grows and shrinks in place: an address range reserved once for its largest size,
// physical memory mapped into it a granule at a time, so pointers into it (and captured graphs) stay valid
#pragma once
#include <cuda.h>

#include <cstdint>
#include <vector>

namespace m5 {

class Vmem {
public:
    /// reserves room for `most` bytes on the current device, none of it mapped
    explicit Vmem(uint64_t most);
    ~Vmem();
    Vmem(const Vmem&) = delete;
    Vmem& operator=(const Vmem&) = delete;

    uint8_t* ptr() const { return reinterpret_cast<uint8_t*>(base_); }
    /// bytes mapped from the start (a whole number of granules)
    uint64_t mapped() const { return uint64_t(h_.size()) * gran_; }
    uint64_t most() const { return most_; }
    /// maps or unmaps granules at the end so that the first `bytes` are mapped (at most most()); false when the device
    /// has no memory for more (what was mapped before stays)
    bool resize(uint64_t bytes);
    /// the mapping granule of the device
    static uint64_t granule();

private:
    CUdeviceptr base_ = 0;
    uint64_t most_ = 0, gran_ = 0;
    int dev_ = 0;
    std::vector<CUmemGenericAllocationHandle> h_;
};

}  // namespace m5
