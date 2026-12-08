// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <utility>
#include <vector>

#include "NeoN/core/macros.hpp"
#include "NeoN/linearAlgebra/cooSparsityPattern.hpp"
#include "NeoN/linearAlgebra/utilities.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/linearAlgebra/sparsityView.hpp"

namespace NeoN::la
{

namespace
{

/* @brief Stable counting sort of the entries by row: the entries of row r end up at
 * [rowOffs[r], rowOffs[r + 1]) in storage order.
 */
template<typename IndexType>
Vector<IndexType> rowsToRowPerm(const Vector<IndexType>& rows, const Vector<IndexType>& rowOffs)
{
    const auto rowsHost = rows.copyToHost();
    const auto rowOffsHost = rowOffs.copyToHost();
    const auto rowsV = rowsHost.view();
    std::vector<IndexType> next(rowOffsHost.begin(), rowOffsHost.end());
    Vector<IndexType> perm(SerialExecutor {}, rowsV.size(), IndexType(0));
    auto permV = perm.view();
    for (localIdx i = 0; i < toLocalIdx(rowsV.size()); ++i)
    {
        permV[next[static_cast<sizeType>(rowsV[i])]++] = static_cast<IndexType>(i);
    }
    return perm.copyToExecutor(rows.exec());
}

}

template<typename IndexType>
void CooSparsityPattern<IndexType>::validate() const
{
    NF_ASSERT(rowIdxs_.exec() == colIdxs_.exec(), "Executors are not the same");
    NF_ASSERT(rowIdxs_.size() == colIdxs_.size(), "COO size mismatch");
}

template<typename IndexType>
CooSparsityPattern<IndexType>::CooSparsityPattern(
    Vector<IndexType>&& colIdx, Vector<IndexType>&& rowIdx, Dimensions dim
)
    : dimensions_(dim), rowIdxs_(std::move(rowIdx)), colIdxs_(std::move(colIdx)),
      rowOffs_(rowsToRowOffs(rowIdxs_)), rowPerm_(rowsToRowPerm(rowIdxs_, rowOffs_))
{
    validate();
}

template<typename IndexType>
CooSparsityPattern<IndexType>::CooSparsityPattern(const CooSparsityPattern& sp)
    : dimensions_(sp.dimensions_), rowIdxs_(sp.rowIdxs_), rowOffs_(sp.rowOffs_),
      colIdxs_(sp.colIdxs_), rowPerm_(sp.rowPerm_)
{}

#define NN_DECLARE_SPARSITY(TYPENAME) template class CooSparsityPattern<TYPENAME>

NN_FOR_ALL_INTEGER_TYPES(NN_DECLARE_SPARSITY);

} // namespace NeoN::la
