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

#include "src/trace_processor/perfetto_sql/pipeline/iterator.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "perfetto/base/compiler.h"
#include "perfetto/base/logging.h"
#include "perfetto/base/status.h"
#include "perfetto/ext/base/span.h"
#include "src/trace_processor/core/common/op_types.h"
#include "src/trace_processor/core/exec/column_view.h"
#include "src/trace_processor/core/exec/context.h"
#include "src/trace_processor/core/exec/operator.h"
#include "src/trace_processor/core/exec/param_value.h"
#include "src/trace_processor/core/exec/row_batch.h"
#include "src/trace_processor/perfetto_sql/pipeline/literal.h"
#include "src/trace_processor/perfetto_sql/pipeline/logical_plan.h"
#include "src/trace_processor/perfetto_sql/pipeline/physical_plan.h"

namespace perfetto::trace_processor::pipeline {
namespace {

using internal::CellKind;
using internal::CellKindFor;

PERFETTO_ALWAYS_INLINE uint8_t ViewSignature(const core::exec::ColumnView& v) {
  auto kind = static_cast<uint8_t>(v.kind());
  auto type = static_cast<uint8_t>(v.type().index());
  uint8_t nullable = v.validity() != nullptr ? 1u : 0u;
  uint8_t sparse_slot = (v.kind() == core::exec::ColumnView::Kind::kSparse &&
                         v.sparse_data() == nullptr)
                            ? 1u
                            : 0u;
  return static_cast<uint8_t>((kind << 5) | (type << 2) | (nullable << 1) |
                              sparse_slot);
}

CellKind MakeNullable(CellKind kind) {
  switch (kind) {
    case CellKind::kFlatUint32NonNull:
      return CellKind::kFlatUint32;
    case CellKind::kFlatInt32NonNull:
      return CellKind::kFlatInt32;
    case CellKind::kFlatInt64NonNull:
      return CellKind::kFlatInt64;
    case CellKind::kFlatDoubleNonNull:
      return CellKind::kFlatDouble;
    case CellKind::kFlatStringNonNull:
      return CellKind::kFlatString;
    case CellKind::kSequenceNonNull:
      return CellKind::kSequence;
    case CellKind::kFlatUint32:
    case CellKind::kFlatInt32:
    case CellKind::kFlatInt64:
    case CellKind::kFlatDouble:
    case CellKind::kFlatString:
    case CellKind::kSequence:
    case CellKind::kSparseSlot:
    case CellKind::kSparseUint32:
    case CellKind::kSparseInt32:
    case CellKind::kSparseInt64:
    case CellKind::kSparseDouble:
    case CellKind::kSparseString:
    case CellKind::kVariant:
    case CellKind::kDynamic:
      return kind;
  }
  PERFETTO_FATAL("Unexpected CellKind");
}

CellKind MergeCellKind(CellKind a, CellKind b) {
  if (a == b) {
    return a;
  }
  CellKind na = MakeNullable(a);
  if (na == MakeNullable(b)) {
    return na;
  }
  return CellKind::kDynamic;
}

}  // namespace

namespace internal {

// Owns all execution objects behind one heap allocation.
// Declared in dependency order so ~ExecutionState destroys:
//   scratch -> op_state -> context -> plan
struct ExecutionState {
  explicit ExecutionState(std::unique_ptr<PhysicalPlan> p)
      : plan(std::move(p)), op_state(plan->source().MakeState(context)) {}

  std::unique_ptr<PhysicalPlan> plan;
  core::exec::Context context;
  std::unique_ptr<core::exec::OperatorState> op_state;
  core::exec::RowBatch scratch;
};

ParamBindingLayout DescribeParams(const PhysicalPlan& plan) {
  ParamBindingLayout layout;
  layout.pool = plan.pool_;
  layout.initial_params.resize(plan.param_sources_.size());
  for (uint32_t i = 0; i < plan.param_sources_.size(); ++i) {
    const PhysicalPlan::ParamSource& s = plan.param_sources_[i];
    if (s.state == PlannedParam::State::kBound ||
        s.state == PlannedParam::State::kExternal) {
      layout.specs.push_back(
          BoundParamSpec{s.type, s.op, s.literals[0].bound, i,
                         s.state == PlannedParam::State::kExternal});
    } else if (!s.literals.empty()) {
      layout.initial_params[i] = CastLiterals(
          s.op, s.literals.data(), static_cast<uint32_t>(s.literals.size()),
          s.type, *plan.pool_);
      if (s.op.Is<core::Glob>()) {
        core::exec::AttachGlob(&layout.initial_params[i]);
      }
    }
  }
  return layout;
}

ParamBindingLayout DescribeParams(const ExecutionState& state) {
  return DescribeParams(*state.plan);
}

}  // namespace internal

// -----------------------------------------------------------------------------
// BatchIterator
// -----------------------------------------------------------------------------

BatchIterator::BatchIterator(std::unique_ptr<PhysicalPlan> plan)
    : owned_(std::make_unique<internal::ExecutionState>(std::move(plan))),
      source_(&owned_->plan->source()),
      pool_(owned_->plan->pool()) {
  owned_->context.SetParams(owned_->plan->params());
  const auto& cols = owned_->plan->columns();
  column_indices_.reserve(cols.size());
  for (const PhysicalPlan::Column& col : cols) {
    column_indices_.push_back(col.index);
  }
}

BatchIterator::BatchIterator(BatchIterator&&) noexcept = default;
BatchIterator& BatchIterator::operator=(BatchIterator&&) noexcept = default;
BatchIterator::~BatchIterator() = default;

void BatchIterator::Open() {
  owned_->context.SetParams(owned_->plan->params());
  core::exec::Restart(*source_, *owned_->op_state);
  exhausted_ = false;
}

void BatchIterator::Open(BoundParams params) {
  owned_->context.SetParams(params.params_);
  core::exec::Restart(*source_, *owned_->op_state);
  exhausted_ = false;
}

std::optional<Batch> BatchIterator::Next() {
  if (PERFETTO_UNLIKELY(exhausted_)) {
    return std::nullopt;
  }
  for (;;) {
    core::exec::RowBatch* batch =
        source_->Next(owned_->scratch, *owned_->op_state);
    if (!batch) {
      return std::nullopt;
    }
    exhausted_ = batch->last();
    if (batch->size() > 0) {
      return Batch(batch, column_indices_.data(),
                   static_cast<uint32_t>(column_indices_.size()), pool_);
    }
    if (exhausted_) {
      return std::nullopt;
    }
  }
}

base::Status BatchIterator::StatusSlow() const {
  return source_->status(*owned_->op_state);
}

const std::string& BatchIterator::column_name(uint32_t output_col) const {
  return owned_->plan->columns()[output_col].name;
}

// -----------------------------------------------------------------------------
// RowIterator
// -----------------------------------------------------------------------------

RowIterator::RowIterator(std::unique_ptr<PhysicalPlan> plan)
    : owned_(std::make_unique<internal::ExecutionState>(std::move(plan))),
      source_(&owned_->plan->source()),
      context_(&owned_->context),
      op_state_(owned_->op_state.get()),
      scratch_(&owned_->scratch),
      pool_(owned_->plan->pool()),
      may_be_in_place_(source_->HasInPlace()),
      stable_views_(owned_->plan->stable_views()) {
  const auto& cols = owned_->plan->columns();
  columns_.reserve(cols.size());
  for (const PhysicalPlan::Column& col : cols) {
    columns_.push_back(
        ColumnSlot{col.index, CellKind::kDynamic, kInvalidSignature});
  }
}

RowIterator::RowIterator(RowIterator&&) noexcept = default;
RowIterator& RowIterator::operator=(RowIterator&&) noexcept = default;
RowIterator::~RowIterator() = default;

bool RowIterator::Open() {
  return OpenWithParams(owned_->plan->params());
}

bool RowIterator::OpenWithParams(
    base::Span<const core::exec::ParamValue> params) {
  context_->SetParams(params);
  core::exec::Restart(*source_, *op_state_);
  batch_ = nullptr;
  index_ = 0;
  size_ = 0;
  placed_ = 0;
  in_place_ = nullptr;
  in_place_resolved_ = false;
  current_ = nullptr;
  current_row_ = 0;
  exhausted_ = false;
  return Pull();
}

bool RowIterator::Pull() {
  placed_ += size_;
  for (;;) {
    core::exec::RowBatch* batch = source_->Next(*scratch_, *op_state_);
    if (!batch) {
      batch_ = nullptr;
      index_ = 0;
      size_ = 0;
      current_ = nullptr;
      return false;
    }
    batch_ = batch;
    exhausted_ = batch->last();
    if (batch->size() > 0) {
      index_ = 0;
      size_ = batch->size();
      if (PERFETTO_UNLIKELY(may_be_in_place_)) {
        in_place_ = source_->InPlace(*op_state_);
      }
      if (PERFETTO_UNLIKELY(in_place_ != nullptr)) {
        if (!in_place_resolved_) {
          ResolveInPlaceColumns();
        }
      } else if (PERFETTO_UNLIKELY(!stable_views_ || !columns_resolved_)) {
        ResolveBatchColumns();
      }
      Locate();
      return true;
    }
    if (exhausted_) {
      index_ = 0;
      size_ = 0;
      current_ = nullptr;
      return false;
    }
  }
}

void RowIterator::ResolveBatchColumns() {
  for (ColumnSlot& col : columns_) {
    const core::exec::ColumnView& view = batch_->column(col.batch_index);
    uint8_t sig = ViewSignature(view);
    if (PERFETTO_UNLIKELY(sig != col.signature)) {
      col.signature = sig;
      col.cell_kind = CellKindFor(view);
    }
  }
  columns_resolved_ = true;
}

void RowIterator::ResolveInPlaceColumns() {
  PERFETTO_DCHECK(in_place_ && !in_place_->batches.empty());
  for (ColumnSlot& col : columns_) {
    CellKind unified =
        CellKindFor(in_place_->batches[0]->column(col.batch_index));
    for (size_t i = 1; i < in_place_->batches.size(); ++i) {
      unified = MergeCellKind(
          unified, CellKindFor(in_place_->batches[i]->column(col.batch_index)));
    }
    col.cell_kind = unified;
    col.signature = kInvalidSignature;
  }
  in_place_resolved_ = true;
}

base::Status RowIterator::StatusSlow() const {
  return source_->status(*owned_->op_state);
}

const std::string& RowIterator::column_name(uint32_t output_col) const {
  return owned_->plan->columns()[output_col].name;
}

}  // namespace perfetto::trace_processor::pipeline
