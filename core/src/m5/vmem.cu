// vmem.cu - see vmem.hpp
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "m5/vmem.hpp"

namespace m5 {

static void ck(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    throw std::runtime_error(std::string(what) + ": " + (s ? s : "CUDA driver error"));
}

static CUmemAllocationProp prop(int dev) {
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = dev;
    return p;
}

uint64_t Vmem::granule() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) throw std::runtime_error("vmem: no CUDA device");
    CUmemAllocationProp p = prop(dev);
    size_t g = 0;
    ck(cuMemGetAllocationGranularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "vmem granularity");
    return g;
}

Vmem::Vmem(uint64_t most) {
    if (cudaFree(nullptr) != cudaSuccess || cudaGetDevice(&dev_) != cudaSuccess)
        throw std::runtime_error("vmem: no CUDA context");
    gran_ = granule();
    most_ = (most + gran_ - 1) / gran_ * gran_;
    ck(cuMemAddressReserve(&base_, most_, 0, 0, 0), "vmem reserve");
}

Vmem::~Vmem() {
    cudaDeviceSynchronize();
    while (!h_.empty()) {
        cuMemUnmap(base_ + (h_.size() - 1) * gran_, gran_);
        cuMemRelease(h_.back());
        h_.pop_back();
    }
    if (base_) cuMemAddressFree(base_, most_);
}

bool Vmem::resize(uint64_t bytes) {
    if (bytes > most_) throw std::runtime_error("vmem: more than was reserved");
    const size_t want = (bytes + gran_ - 1) / gran_;
    if (h_.size() > want && cudaDeviceSynchronize() != cudaSuccess)  // nothing in flight may touch what goes
        throw std::runtime_error("vmem: the device failed before an unmap");
    while (h_.size() > want) {
        const CUdeviceptr at = base_ + (h_.size() - 1) * gran_;
        ck(cuMemUnmap(at, gran_), "vmem unmap");
        ck(cuMemRelease(h_.back()), "vmem release");
        h_.pop_back();
    }
    const CUmemAllocationProp p = prop(dev_);
    CUmemAccessDesc a = {};
    a.location = p.location;
    a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    while (h_.size() < want) {
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, gran_, &p, 0) != CUDA_SUCCESS) return false;
        const CUdeviceptr at = base_ + h_.size() * gran_;
        ck(cuMemMap(at, gran_, 0, h, 0), "vmem map");
        ck(cuMemSetAccess(at, gran_, &a, 1), "vmem access");
        h_.push_back(h);
    }
    return true;
}

}  // namespace m5
