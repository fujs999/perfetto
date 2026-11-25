/*
 * Copyright (C) 2026 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef SRC_TRACE_PROCESSOR_PERFETTO_SQL_PIPELINE_ITERATOR_H_
#define SRC_TRACE_PROCESSOR_PERFETTO_SQL_PIPELINE_ITERATOR_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "perfetto/base/compiler.h"
#include "perfetto/base/logging.h"
#include "perfetto/base/status.h"
#include "perfetto/ext/base/span.h"
#include "src/trace_processor/containers/null_term_string_view.h"
#include "src/trace_processor/containers/string_pool.h"
#include "src/trace_processor/core/common/filter_kernels.h"
#include "src/trace_processor/core/common/null_types.h"
#include "src/trace_processor/core/common/op_types.h"
#include "src/trace_processor/core/common/storage_types.h"
#include "src/trace_processor/core/exec/column_view.h"
#include "src/trace_processor/core/exec/context.h"
#include "src/trace_processor/core/exec/operator.h"
#include "src/trace_processor/core/exec/param_value.h"
#include "src/trace_processor/core/exec/row_batch.h"
#include "src/trace_processor/core/exec/row_store.h"
#include "src/trace_processor/core/exec/selection.h"
#include "src/trace_processor/core/exec/variant.h"

namespace perfetto::trace_processor::pipeline {

class BatchIterator;
class PhysicalPlan;
class PreparedStatement;
class RowIterator;

namespace internal {

// Owns the PhysicalPlan, executor Context, OperatorState, and scratch RowBatch
// behind one stable heap allocation so iterators can use `= default` moves
// without invalidating internal pointers or violating destruction order.
struct ExecutionState;

// Pre-resolved dispatch tag for reading one cell from a core::exec::ColumnView.
// Computed once per batch boundary (or once across an in-place sort's batches)
// so per-cell reads switch on a single byte without re-inspecting view metadata
// or checking nullability on non-null columns.
enum class CellKind : uint8_t {
  kFlatUint32NonNull,
  kFlatInt32NonNull,
  kFlatInt64NonNull,
  kFlatDoubleNonNull,
  kFlatStringNonNull,
  kFlatUint32,
  kFlatInt32,
  kFlatInt64,
  kFlatDouble,
  kFlatString,
  kSequenceNonNull,
  kSequence,
  kSparseSlot,
  kSparseUint32,
  kSparseInt32,
  kSparseInt64,
  kSparseDouble,
  kSparseString,
  kVariant,
  // Fallback when an in-place sort combines batches whose view kinds or storage
  // types differ; inspects the ColumnView on each read.
  kDynamic,
};

inline CellKind CellKindFor(const core::exec::ColumnView& view) {
  using core::exec::ColumnView;
  if (view.kind() == ColumnView::Kind::kVariant) {
    return CellKind::kVariant;
  }
  bool non_null = view.validity() == nullptr;
  if (view.kind() == ColumnView::Kind::kSequence) {
    return non_null ? CellKind::kSequenceNonNull : CellKind::kSequence;
  }
  core::StorageType type = view.type();
  if (view.kind() == ColumnView::Kind::kSparse) {
    if (!view.sparse_data()) {
      return CellKind::kSparseSlot;
    }
    if (type.Is<core::Uint32>()) {
      return CellKind::kSparseUint32;
    }
    if (type.Is<core::Int32>()) {
      return CellKind::kSparseInt32;
    }
    if (type.Is<core::Int64>()) {
      return CellKind::kSparseInt64;
    }
    if (type.Is<core::Double>()) {
      return CellKind::kSparseDouble;
    }
    if (type.Is<core::String>()) {
      return CellKind::kSparseString;
    }
    PERFETTO_FATAL("Unexpected sparse column type");
  }
  if (non_null) {
    if (type.Is<core::Uint32>()) {
      return CellKind::kFlatUint32NonNull;
    }
    if (type.Is<core::Int32>()) {
      return CellKind::kFlatInt32NonNull;
    }
    if (type.Is<core::Int64>()) {
      return CellKind::kFlatInt64NonNull;
    }
    if (type.Is<core::Double>()) {
      return CellKind::kFlatDoubleNonNull;
    }
    if (type.Is<core::String>()) {
      return CellKind::kFlatStringNonNull;
    }
  } else {
    if (type.Is<core::Uint32>()) {
      return CellKind::kFlatUint32;
    }
    if (type.Is<core::Int32>()) {
      return CellKind::kFlatInt32;
    }
    if (type.Is<core::Int64>()) {
      return CellKind::kFlatInt64;
    }
    if (type.Is<core::Double>()) {
      return CellKind::kFlatDouble;
    }
    if (type.Is<core::String>()) {
      return CellKind::kFlatString;
    }
  }
  PERFETTO_FATAL("Unexpected flat column type");
}

template <typename Callback>
PERFETTO_ALWAYS_INLINE void EmitString(const StringPool* pool,
                                       StringPool::Id id,
                                       Callback& cb) {
  if (id.is_null()) {
    cb.OnCell(nullptr);
    return;
  }
  cb.OnCell(pool->Get(id));
}

template <typename T, typename Callback>
PERFETTO_ALWAYS_INLINE void EmitValue(const StringPool* pool,
                                      T value,
                                      Callback& cb) {
  if constexpr (std::is_same_v<T, StringPool::Id>) {
    EmitString(pool, value, cb);
  } else {
    cb.OnCell(value);
  }
}

template <typename T, typename Callback>
PERFETTO_ALWAYS_INLINE void EmitFlatNullable(const StringPool* pool,
                                             const core::exec::ColumnView& view,
                                             uint32_t row,
                                             Callback& cb) {
  uint32_t index = view.Index(row);
  if (!view.IsValid(row)) {
    cb.OnCell(nullptr);
    return;
  }
  EmitValue(pool, static_cast<const T*>(view.data())[index], cb);
}

inline uint32_t SparseSlot(const core::exec::ColumnView& view, uint32_t row) {
  return core::filter::IndexToStorageIndex<core::SparseNull>(
      view.Index(row), view.validity(), view.popcount());
}

template <typename T, typename Callback>
PERFETTO_ALWAYS_INLINE void EmitSparse(const StringPool* pool,
                                       const core::exec::ColumnView& view,
                                       uint32_t row,
                                       Callback& cb) {
  uint32_t slot = SparseSlot(view, row);
  if (slot == std::numeric_limits<uint32_t>::max()) {
    cb.OnCell(nullptr);
    return;
  }
  EmitValue(pool, static_cast<const T*>(view.sparse_data())[slot], cb);
}

template <typename Callback>
PERFETTO_ALWAYS_INLINE void EmitVariant(const StringPool* pool,
                                        const core::exec::ColumnView& view,
                                        uint32_t row,
                                        Callback& cb) {
  using core::exec::Variant;
  Variant cell = view.At<Variant>(row);
  switch (cell.type) {
    case Variant::Type::kNull:
      cb.OnCell(nullptr);
      return;
    case Variant::Type::kInt64:
      cb.OnCell(cell.AsInt64());
      return;
    case Variant::Type::kDouble:
      cb.OnCell(cell.AsDouble());
      return;
    case Variant::Type::kString:
      EmitString(pool, cell.AsString(), cb);
      return;
  }
  PERFETTO_FATAL("Unexpected variant type");
}

template <typename Callback>
PERFETTO_ALWAYS_INLINE void DispatchKnownCell(
    CellKind kind,
    const StringPool* pool,
    const core::exec::ColumnView& view,
    uint32_t row,
    Callback& cb) {
  switch (kind) {
    case CellKind::kFlatUint32NonNull:
      cb.OnCell(static_cast<const uint32_t*>(view.data())[view.Index(row)]);
      return;
    case CellKind::kFlatInt32NonNull:
      cb.OnCell(static_cast<const int32_t*>(view.data())[view.Index(row)]);
      return;
    case CellKind::kFlatInt64NonNull:
      cb.OnCell(static_cast<const int64_t*>(view.data())[view.Index(row)]);
      return;
    case CellKind::kFlatDoubleNonNull:
      cb.OnCell(static_cast<const double*>(view.data())[view.Index(row)]);
      return;
    case CellKind::kFlatStringNonNull:
      EmitString(
          pool,
          static_cast<const StringPool::Id*>(view.data())[view.Index(row)], cb);
      return;
    case CellKind::kSequenceNonNull:
      cb.OnCell(view.Index(row));
      return;
    case CellKind::kFlatUint32:
      EmitFlatNullable<uint32_t>(pool, view, row, cb);
      return;
    case CellKind::kFlatInt32:
      EmitFlatNullable<int32_t>(pool, view, row, cb);
      return;
    case CellKind::kFlatInt64:
      EmitFlatNullable<int64_t>(pool, view, row, cb);
      return;
    case CellKind::kFlatDouble:
      EmitFlatNullable<double>(pool, view, row, cb);
      return;
    case CellKind::kFlatString:
      EmitFlatNullable<StringPool::Id>(pool, view, row, cb);
      return;
    case CellKind::kSequence: {
      uint32_t index = view.Index(row);
      if (!view.IsValid(row)) {
        cb.OnCell(nullptr);
        return;
      }
      cb.OnCell(index);
      return;
    }
    case CellKind::kSparseSlot: {
      uint32_t slot = SparseSlot(view, row);
      if (slot == std::numeric_limits<uint32_t>::max()) {
        cb.OnCell(nullptr);
        return;
      }
      cb.OnCell(slot);
      return;
    }
    case CellKind::kSparseUint32:
      EmitSparse<uint32_t>(pool, view, row, cb);
      return;
    case CellKind::kSparseInt32:
      EmitSparse<int32_t>(pool, view, row, cb);
      return;
    case CellKind::kSparseInt64:
      EmitSparse<int64_t>(pool, view, row, cb);
      return;
    case CellKind::kSparseDouble:
      EmitSparse<double>(pool, view, row, cb);
      return;
    case CellKind::kSparseString:
      EmitSparse<StringPool::Id>(pool, view, row, cb);
      return;
    case CellKind::kVariant:
      EmitVariant(pool, view, row, cb);
      return;
    case CellKind::kDynamic:
      PERFETTO_FATAL("Unexpected CellKind::kDynamic");
  }
}

template <typename Callback>
PERFETTO_NO_INLINE void DispatchCellDynamicRef(
    const StringPool* pool,
    const core::exec::ColumnView& view,
    uint32_t row,
    Callback& cb) {
  DispatchKnownCell(CellKindFor(view), pool, view, row, cb);
}

template <typename Callback>
PERFETTO_NO_INLINE void DispatchCellDynamicVal(
    const StringPool* pool,
    const core::exec::ColumnView& view,
    uint32_t row,
    Callback cb) {
  DispatchKnownCell(CellKindFor(view), pool, view, row, cb);
}

template <typename Callback>
PERFETTO_ALWAYS_INLINE void DispatchCell(CellKind kind,
                                         const StringPool* pool,
                                         const core::exec::ColumnView& view,
                                         uint32_t row,
                                         Callback&& cb) {
  if (PERFETTO_UNLIKELY(kind == CellKind::kDynamic)) {
    // Pass small rvalue callbacks by value so taking their address does not
    // trigger stack-protector canaries on the fast path.
    if constexpr (std::is_rvalue_reference_v<Callback&&>) {
      DispatchCellDynamicVal(pool, view, row, std::forward<Callback>(cb));
    } else {
      DispatchCellDynamicRef(pool, view, row, cb);
    }
    return;
  }
  DispatchKnownCell(kind, pool, view, row, cb);
}

// Describes how an iterator's internal parameter slots map to external literals
// and per-run bound parameters, without exposing PhysicalPlan in public
// headers.
struct BoundParamSpec {
  core::StorageType type;
  core::Op op;
  uint32_t value_index;
  uint32_t param_index;
  bool is_external;
};

struct ParamBindingLayout {
  const StringPool* pool = nullptr;
  std::vector<core::exec::ParamValue> initial_params;
  std::vector<BoundParamSpec> specs;
};

ParamBindingLayout DescribeParams(const ExecutionState& state);

}  // namespace internal

// -----------------------------------------------------------------------------
// Parameter binding
// -----------------------------------------------------------------------------

// Parameter values produced by ParamBindings::Bind() for Open().
// Valid until the next Bind() call on the owning ParamBindings.
class BoundParams {
 public:
  BoundParams() = default;

 private:
  template <typename Fetcher>
  friend class ParamBindings;
  friend class BatchIterator;
  friend class RowIterator;

  explicit BoundParams(base::Span<const core::exec::ParamValue> params)
      : params_(params) {}

  base::Span<const core::exec::ParamValue> params_;
};

// Reusable parameter binder for re-running an iterator with different bound
// values. Created via `iter.MakeBindings<Fetcher>()`.
template <typename Fetcher>
class ParamBindings {
 public:
  ParamBindings(ParamBindings&&) noexcept = default;
  ParamBindings& operator=(ParamBindings&&) noexcept = default;
  ParamBindings(const ParamBindings&) = delete;
  ParamBindings& operator=(const ParamBindings&) = delete;
  ~ParamBindings() = default;

  // Casts statement-wide external literals (`Literal::External`) once.
  void SetExternalLiterals(Fetcher& fetcher) {
    for (const Binding& b : external_literals_) {
      b.cast(fetcher, b.value_index, *pool_, &params_[b.param_index]);
      if (b.glob) {
        core::exec::AttachGlob(&params_[b.param_index]);
      }
    }
  }

  // Casts per-run bound parameters (`Literal::Bound`) for the next Open().
  BoundParams Bind(Fetcher& fetcher) {
    for (const Binding& b : bindings_) {
      b.cast(fetcher, b.value_index, *pool_, &params_[b.param_index]);
    }
    return BoundParams(params_);
  }

 private:
  friend class BatchIterator;
  friend class RowIterator;

  explicit ParamBindings(internal::ParamBindingLayout layout)
      : pool_(layout.pool), params_(std::move(layout.initial_params)) {
    for (const internal::BoundParamSpec& s : layout.specs) {
      Binding binding{s.op.Is<core::In>()
                          ? core::exec::GetParamListCaster<Fetcher>(s.type)
                          : core::exec::GetParamCaster<Fetcher>(s.type, s.op),
                      s.value_index, s.param_index, s.op.Is<core::Glob>()};
      if (s.is_external) {
        external_literals_.push_back(binding);
      } else {
        bindings_.push_back(binding);
      }
    }
  }

  struct Binding {
    core::exec::ParamCaster<Fetcher> cast;
    uint32_t value_index;
    uint32_t param_index;
    bool glob;
  };

  const StringPool* pool_ = nullptr;
  std::vector<core::exec::ParamValue> params_;
  std::vector<Binding> bindings_;
  std::vector<Binding> external_literals_;
};

// -----------------------------------------------------------------------------
// Batch-based execution API (default)
// -----------------------------------------------------------------------------

// Zero-copy view of one output batch from BatchIterator::Next().
// Valid only until the next Next(), Open(), or destruction of the iterator.
class Batch {
 public:
  uint32_t row_count() const { return batch_->size(); }
  uint32_t column_count() const { return column_count_; }

  // Maps logical row `r` in `[0, row_count())` to its index in column views.
  const core::exec::Selection& selection() const { return batch_->selection(); }

  const core::exec::ColumnView& column(uint32_t output_col) const {
    PERFETTO_DCHECK(output_col < column_count_);
    return batch_->column(column_indices_[output_col]);
  }

  PERFETTO_ALWAYS_INLINE bool IsValid(uint32_t output_col, uint32_t row) const {
    PERFETTO_DCHECK(output_col < column_count_);
    return batch_->IsValid(column_indices_[output_col], row);
  }

  template <typename T>
  PERFETTO_ALWAYS_INLINE T Value(uint32_t output_col, uint32_t row) const {
    PERFETTO_DCHECK(output_col < column_count_);
    return batch_->Value<T>(column_indices_[output_col], row);
  }

  // Invokes `callback.OnCell(...)` with the value (or nullptr) at `(col, row)`.
  template <typename Callback>
  PERFETTO_ALWAYS_INLINE void Cell(uint32_t output_col,
                                   uint32_t row,
                                   Callback&& callback) const {
    PERFETTO_DCHECK(output_col < column_count_);
    const core::exec::ColumnView& view =
        batch_->column(column_indices_[output_col]);
    uint32_t batch_row = batch_->selection()[row];
    internal::DispatchCell(internal::CellKindFor(view), pool_, view, batch_row,
                           std::forward<Callback>(callback));
  }

 private:
  friend class BatchIterator;

  Batch(const core::exec::RowBatch* batch,
        const uint32_t* column_indices,
        uint32_t column_count,
        const StringPool* pool)
      : batch_(batch),
        column_indices_(column_indices),
        column_count_(column_count),
        pool_(pool) {}

  const core::exec::RowBatch* batch_ = nullptr;
  const uint32_t* column_indices_ = nullptr;
  uint32_t column_count_ = 0;
  const StringPool* pool_ = nullptr;
};

// Executes a PreparedStatement and yields zero-copy batches.
//
// Created via `PreparedStatement::Execute(ctx)`. Statements without bound
// parameters can call `Next()` immediately; call `Open()` / `Open(params)` to
// rewind or supply bound parameters. Check `status()` after `Next()` returns
// `std::nullopt`.
class BatchIterator {
 public:
  BatchIterator(BatchIterator&&) noexcept;
  BatchIterator& operator=(BatchIterator&&) noexcept;
  BatchIterator(const BatchIterator&) = delete;
  BatchIterator& operator=(const BatchIterator&) = delete;
  ~BatchIterator();

  void Open();
  void Open(BoundParams params);

  // Returns the next non-empty Batch, or `std::nullopt` on EOF or error.
  std::optional<Batch> Next();

  PERFETTO_ALWAYS_INLINE base::Status status() const {
    if (PERFETTO_LIKELY(exhausted_)) {
      return base::OkStatus();
    }
    return StatusSlow();
  }

  uint32_t column_count() const {
    return static_cast<uint32_t>(column_indices_.size());
  }
  const std::string& column_name(uint32_t output_col) const;

  template <typename Fetcher>
  ParamBindings<Fetcher> MakeBindings() const {
    return ParamBindings<Fetcher>(internal::DescribeParams(*owned_));
  }

 private:
  friend class PreparedStatement;

  explicit BatchIterator(std::unique_ptr<PhysicalPlan> plan);
  PERFETTO_NO_INLINE base::Status StatusSlow() const;

  std::unique_ptr<internal::ExecutionState> owned_;
  const core::exec::Source* source_ = nullptr;
  const StringPool* pool_ = nullptr;
  std::vector<uint32_t> column_indices_;
  bool exhausted_ = false;
};

// -----------------------------------------------------------------------------
// Row-based execution API
// -----------------------------------------------------------------------------

// Executes a PreparedStatement one row at a time.
//
// Created via `PreparedStatement::ExecuteRows(ctx)`. Call `Open()` (or
// `Open(params)`) to position on the first row, `Next()` to advance, `Cell()`
// to read columns, and `status()` after `Open()`/`Next()` returns false.
class RowIterator {
 public:
  RowIterator(RowIterator&&) noexcept;
  RowIterator& operator=(RowIterator&&) noexcept;
  RowIterator(const RowIterator&) = delete;
  RowIterator& operator=(const RowIterator&) = delete;
  ~RowIterator();

  // Rewinds and moves to the first row. Returns false on EOF or error.
  bool Open();
  PERFETTO_ALWAYS_INLINE bool Open(BoundParams params) {
    context_->SetParams(params.params_);
    core::exec::Restart(*source_, *op_state_);
    index_ = 0;
    size_ = 0;
    placed_ = 0;
    in_place_ = nullptr;
    in_place_resolved_ = false;
    exhausted_ = false;
    if (PERFETTO_LIKELY(stable_views_ && columns_resolved_)) {
      core::exec::RowBatch* batch = source_->Next(*scratch_, *op_state_);
      if (PERFETTO_UNLIKELY(batch == nullptr)) {
        batch_ = nullptr;
        current_ = nullptr;
        return false;
      }
      batch_ = batch;
      exhausted_ = batch->last();
      if (PERFETTO_LIKELY(batch->size() > 0)) {
        size_ = batch->size();
        current_ = batch;
        current_row_ = batch->selection()[0];
        return true;
      }
      if (PERFETTO_LIKELY(exhausted_)) {
        current_ = nullptr;
        return false;
      }
    }
    return Pull();
  }

  // Moves to the next row. Returns false on EOF or error.
  PERFETTO_ALWAYS_INLINE bool Next() {
    if (PERFETTO_UNLIKELY(index_ == size_)) {
      return false;
    }
    if (++index_ != size_) {
      Locate();
      return true;
    }
    if (PERFETTO_LIKELY(exhausted_)) {
      return false;
    }
    return Pull();
  }

  PERFETTO_ALWAYS_INLINE bool eof() const { return index_ == size_; }

  PERFETTO_ALWAYS_INLINE base::Status status() const {
    if (PERFETTO_LIKELY(exhausted_)) {
      return base::OkStatus();
    }
    return StatusSlow();
  }

  uint32_t column_count() const {
    return static_cast<uint32_t>(columns_.size());
  }
  const std::string& column_name(uint32_t output_col) const;

  // Invokes `callback.OnCell(...)` with the value (or nullptr) of `output_col`
  // at the current row. Requires `!eof()`.
  template <typename Callback>
  PERFETTO_ALWAYS_INLINE void Cell(uint32_t output_col,
                                   Callback&& callback) const {
    PERFETTO_DCHECK(index_ < size_);
    PERFETTO_DCHECK(output_col < columns_.size());
    const ColumnSlot& col = columns_[output_col];
    const core::exec::ColumnView& view = current_->column(col.batch_index);
    internal::DispatchCell(col.cell_kind, pool_, view, current_row_,
                           std::forward<Callback>(callback));
  }

  template <typename Fetcher>
  ParamBindings<Fetcher> MakeBindings() const {
    return ParamBindings<Fetcher>(internal::DescribeParams(*owned_));
  }

 private:
  friend class PreparedStatement;

  static constexpr uint8_t kInvalidSignature = 0xFF;

  struct ColumnSlot {
    uint32_t batch_index = 0;
    internal::CellKind cell_kind = internal::CellKind::kDynamic;
    uint8_t signature = kInvalidSignature;
  };

  explicit RowIterator(std::unique_ptr<PhysicalPlan> plan);

  bool OpenWithParams(base::Span<const core::exec::ParamValue> params);
  bool Pull();
  void ResolveBatchColumns();
  void ResolveInPlaceColumns();
  PERFETTO_NO_INLINE base::Status StatusSlow() const;

  PERFETTO_ALWAYS_INLINE void Locate() {
    if (PERFETTO_UNLIKELY(in_place_ != nullptr)) {
      uint32_t at = placed_ + index_;
      current_ = in_place_->batches[in_place_->batch[at]];
      current_row_ = in_place_->row[at];
    } else {
      current_ = batch_;
      current_row_ = batch_->selection()[index_];
    }
  }

  std::unique_ptr<internal::ExecutionState> owned_;
  // Non-owning shortcuts into `owned_` to avoid pointer chasing in Open/Pull.
  const core::exec::Source* source_ = nullptr;
  core::exec::Context* context_ = nullptr;
  core::exec::OperatorState* op_state_ = nullptr;
  core::exec::RowBatch* scratch_ = nullptr;
  const StringPool* pool_ = nullptr;
  std::vector<ColumnSlot> columns_;

  // Hot iteration state kept inline to avoid pointer chasing in Next()/Cell().
  const core::exec::RowBatch* batch_ = nullptr;
  uint32_t index_ = 0;
  uint32_t size_ = 0;
  const core::exec::RowsInPlace* in_place_ = nullptr;
  uint32_t placed_ = 0;
  const core::exec::RowBatch* current_ = nullptr;
  uint32_t current_row_ = 0;
  bool may_be_in_place_ = false;
  bool stable_views_ = false;
  bool columns_resolved_ = false;
  bool in_place_resolved_ = false;
  bool exhausted_ = false;
};

}  // namespace perfetto::trace_processor::pipeline

#endif  // SRC_TRACE_PROCESSOR_PERFETTO_SQL_PIPELINE_ITERATOR_H_
