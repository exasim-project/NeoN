// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#if NF_WITH_UMPIRE
#include "umpire/Allocator.hpp"
#include "umpire/strategy/QuickPool.hpp"
#include "umpire/ResourceManager.hpp"
#include "umpire/util/wrap_allocator.hpp"
#endif

#include <string>
#include <vector>

#include "NeoN/core/memory/umpire.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/logging.hpp"
#include "NeoN/core/memory/allocator.hpp"
#include "NeoN/core/primitives/label.hpp"


namespace NeoN
{

#if NF_WITH_UMPIRE

bool UmpireMempoolHandler::hasPool(MemorySpace memSpace)
{
    auto& rm = umpire::ResourceManager::getInstance();
    auto names = rm.getAllocatorNames();
    auto name = (memSpace == MemorySpace::GPU) ? "DEVICE_POOL" : "HOST_POOL";

    for (auto& n : names)
    {
        if (name == n)
        {
            return true;
        }
    }
    return false;
}

void UmpireMempoolHandler::setupUmpirePool(MemorySpace memSpace, sizeType size)
{
    auto& rm = umpire::ResourceManager::getInstance();

    // do nothing if pool already exists
    if (hasPool(memSpace)) return;

    switch (memSpace)
    {
    case MemorySpace::GPU:
    {
        auto allocator = rm.getAllocator("DEVICE");
        // 256-byte alignment matches cudaMalloc/hipMalloc; Ginkgo shares this pool (see
        // createGkoExecutor) and expects device-allocator alignment, not Umpire's 16-byte default
        rm.makeAllocator<umpire::strategy::QuickPool>(
            "DEVICE_POOL",
            allocator,
            size,
            umpire::strategy::QuickPool::s_default_next_block_size,
            256
        );
        break;
    }
    case MemorySpace::CPU:
    {
        auto allocator = rm.getAllocator("HOST");
        rm.makeAllocator<umpire::strategy::QuickPool>("HOST_POOL", allocator, size);
        break;
    }
    default:
        NF_ERROR_EXIT("Unknown memory space");
    }
}

void UmpireMempoolHandler::logStatistics(MemorySpace memSpace)
{
    if (!hasPool(memSpace)) return;
    auto allocator = getUmpirePool(memSpace);
    auto* pool = umpire::util::unwrap_allocator<umpire::strategy::QuickPool>(allocator);
    constexpr double GB = 1e9;
    Logging::info(
        "Umpire {}: peak in use {:.3f} GB, peak reserved {:.3f} GB; at exit in use {:.3f} GB "
        "in {} allocations, reserved {:.3f} GB in {} blocks",
        allocator.getName(),
        static_cast<double>(allocator.getHighWatermark()) / GB,
        static_cast<double>(pool->getActualHighwaterMark()) / GB,
        static_cast<double>(allocator.getCurrentSize()) / GB,
        allocator.getAllocationCount(),
        static_cast<double>(allocator.getActualSize()) / GB,
        pool->getBlocksInPool()
    );
}

void UmpireMempoolHandler::destroyUmpirePool(MemorySpace memSpace)
{
    if (!hasPool(memSpace)) return;
    logStatistics(memSpace);
    getUmpirePool(memSpace).release();
}

void* UmpireAllocator::alloc(sizeType size)
{
    auto& rm = umpire::ResourceManager::getInstance();
    switch (memSpace_)
    {
    case MemorySpace::GPU:
    {
        auto allocator = rm.getAllocator("DEVICE");
        return allocator.allocate(size);
    }
    case MemorySpace::CPU:
    {
        auto allocator = rm.getAllocator("HOST");
        return allocator.allocate(size);
    }
    default:
        NF_ERROR_EXIT("Unknown memory space");
    }
    return nullptr;
}

void* UmpireAllocator::realloc(void* ptr, sizeType size)
{
    auto& rm = umpire::ResourceManager::getInstance();
    return rm.reallocate(ptr, size);
}

void UmpireAllocator::free(void* ptr)
{
    auto& rm = umpire::ResourceManager::getInstance();

    if (memSpace_ == MemorySpace::GPU)
    {
        auto allocator = rm.getAllocator("DEVICE");
        allocator.deallocate(ptr);
    }
    else if (memSpace_ == MemorySpace::CPU)
    {
        auto allocator = rm.getAllocator("HOST");
        allocator.deallocate(ptr);
    }
}

void* UmpirePoolAllocator::alloc(sizeType size)
{
    auto allocator = UmpireMempoolHandler::getUmpirePool(memSpace_);
    return allocator.allocate(size);
}

void* UmpirePoolAllocator::realloc(void* ptr, sizeType size)
{
    auto& rm = umpire::ResourceManager::getInstance();
    return rm.reallocate(ptr, size);
}

void UmpirePoolAllocator::free(void* ptr)
{
    auto allocator = UmpireMempoolHandler::getUmpirePool(memSpace_);
    allocator.deallocate(ptr);
}

#else

void* UmpireAllocator::alloc(sizeType size)
{
    NF_ERROR_EXIT("Not implemented. Build NeoN with -DNeoN_WITH_UMPIRE");
    return nullptr;
}

void* UmpireAllocator::realloc(void* ptr, sizeType size)
{
    NF_ERROR_EXIT("Not implemented. Build NeoN with -DNeoN_WITH_UMPIRE");
    return nullptr;
}

void UmpireAllocator::free(void* ptr)
{
    NF_ERROR_EXIT("Not implemented. Build NeoN with -DNeoN_WITH_UMPIRE");
}

void* UmpirePoolAllocator::alloc(sizeType size)
{
    NF_ERROR_EXIT("Not implemented. Build NeoN with -DNeoN_WITH_UMPIRE");
}

void* UmpirePoolAllocator::realloc(void* ptr, sizeType size)
{
    NF_ERROR_EXIT("Not implemented. Build NeoN with -DNeoN_WITH_UMPIRE");
    return nullptr;
}

void UmpirePoolAllocator::free(void* ptr)
{
    NF_ERROR_EXIT("Not implemented. Build NeoN with -DNeoN_WITH_UMPIRE");
}
#endif

}
