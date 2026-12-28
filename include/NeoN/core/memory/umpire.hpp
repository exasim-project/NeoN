// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/memory/allocator.hpp"

#if NF_WITH_UMPIRE
#include "umpire/strategy/QuickPool.hpp"
#include "umpire/ResourceManager.hpp"
#endif

namespace NeoN
{

#if NF_WITH_UMPIRE
class UmpireMempoolHandler
{
public:

    static bool hasPool(MemorySpace memSpace);

    static void setupUmpirePool(MemorySpace memSpace, sizeType size);

    static auto getUmpirePool(MemorySpace memSpace)
    {
        auto& rm = umpire::ResourceManager::getInstance();
        if (memSpace == MemorySpace::GPU)
        {
            return rm.getAllocator("DEVICE_POOL");
        }
        return rm.getAllocator("HOST_POOL");
    }

    /** @brief Log the statistics of the pool in memSpace (peak and current size, live
     * allocations), if it exists.
     *
     * The peak in use is the high-water mark of the bytes handed out by the pool, i.e. the memory
     * the application actually needed, which a fixed-size pool hides from nvidia-smi.
     */
    static void logStatistics(MemorySpace memSpace);

    /** @brief Log the statistics of the pool in memSpace, then release its unused blocks. */
    static void destroyUmpirePool(MemorySpace memSpace);
};
#endif


class UmpireAllocator : public AllocatorStrategy
{

public:

    void* alloc(sizeType size) override;

    void* realloc(void* ptr, sizeType size) override;

    void free(void* ptr) override;

    ~UmpireAllocator() override {}
};


class UmpirePoolAllocator : public AllocatorStrategy
{

public:

    void* alloc(sizeType size) override;

    void* realloc(void* ptr, sizeType size) override;

    void free(void* ptr) override;

    ~UmpirePoolAllocator() override {}
};


}
