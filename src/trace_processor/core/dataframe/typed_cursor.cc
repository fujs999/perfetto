/*
 * Copyright (C) 2025 The Android Open Source Project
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

#include "src/trace_processor/core/dataframe/typed_cursor.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "perfetto/base/logging.h"
#include "perfetto/public/compiler.h"
#include "src/trace_processor/containers/string_pool.h"
#include "src/trace_processor/core/common/null_types.h"
#include "src/trace_processor/core/common/op_types.h"
#include "src/trace_processor/core/common/sort_types.h"
#include "src/trace_processor/core/common/storage_types.h"
#include "src/trace_processor/core/dataframe/logical_plan.h"
#include "src/trace_processor/core/dataframe/specs.h"
#include "src/trace_processor/core/dataframe/types.h"
#include "src/trace_processor/core/exec/column_view.h"
#include "src/trace_processor/core/exec/context.h"
#include "src/trace_processor/core/exec/dataframe_scan.h"
#include "src/trace_processor/core/exec/dataframe_windows.h"
#include "src/trace_processor/core/exec/empty_source.h"
#include "src/trace_processor/core/exec/filter.h"
#include "src/trace_processor/core/exec/index_scan.h"
#include "src/trace_processor/core/exec/operator.h"
#include "src/trace_processor/core/exec/param_value.h"
#include "src/trace_processor/core/exec/pipeline.h"
#include "src/trace_processor/core/exec/row_batch.h"
#include "src/trace_processor/core/exec/row_store.h"
#include "src/trace_processor/core/exec/selection.h"
#include "src/trace_processor/core/exec/sort.h"
#include "src/trace_processor/core/exec/sorted_scan.h"

namespace perfetto::trace_processor::core::dataframe {
namespace {

PERFETTO_NO_INLINE void AppendRows(std::vector<uint32_t>& rows,
                                   const exec::RowBatch& batch,
                                   const exec::RowsInPlace* in_place,
                                   uint32_t placed) {
  uint32_t n = batch.size();
  size_t old = rows.size();
  rows.resize(old + n);
  uint32_t* dst = rows.data() + old;
  if (in_place) {
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t at = placed + i;
      const exec::RowBatch* b = in_place->batches[in_place->batch[at]];
      dst[i] = b->column(0).At<uint32_t>(in_place->row[at]);
    }
    return;
  }
  const exec::Selection& sel = batch.selection();
  const exec::ColumnView& id_view = batch.column(0);
  if (id_view.kind() == exec::ColumnView::Kind::kSequence) {
    uint32_t base = id_view.start();
    if (sel.prefix()) {
      std::iota(dst, dst + n, base);
    } else {
      const uint16_t* idx = sel.indices();
      for (uint32_t i = 0; i < n; ++i) {
        dst[i] = base + idx[i];
      }
    }
  } else if (id_view.kind() == exec::ColumnView::Kind::kFlat) {
    const auto* data =
        static_cast<const uint32_t*>(id_view.data()) + id_view.start();
    if (sel.prefix()) {
      memcpy(dst, data, uint64_t{n} * sizeof(uint32_t));
    } else {
      const uint16_t* idx = sel.indices();
      for (uint32_t i = 0; i < n; ++i) {
        dst[i] = data[idx[i]];
      }
    }
  } else {
    for (uint32_t i = 0; i < n; ++i) {
      dst[i] = id_view.At<uint32_t>(sel[i]);
    }
  }
}

PERFETTO_NO_INLINE void FlushRangeAndAppend(std::vector<uint32_t>& rows,
                                            uint32_t range_b,
                                            uint32_t range_e,
                                            const exec::RowBatch& batch,
                                            const exec::RowsInPlace* in_place,
                                            uint32_t placed) {
  if (range_b != range_e) {
    rows.resize(range_e - range_b);
    std::iota(rows.begin(), rows.end(), range_b);
  }
  AppendRows(rows, batch, in_place, placed);
}

}  // namespace

struct TypedCursor::ExecState {
  struct Binding {
    exec::ParamCaster<Fetcher> cast;
    uint32_t value;
    uint32_t param;
  };

  exec::Context context;
  const exec::Source* root = nullptr;
  std::unique_ptr<exec::OperatorState> op_state;
  const StringPool* pool = nullptr;
  Fetcher fetcher{{}, nullptr, nullptr};
  std::vector<Binding> bindings;
  std::vector<exec::ParamValue> params;
  std::vector<uint32_t> rows;
  bool may_be_in_place = false;

  std::unique_ptr<exec::Source> source;
  std::unique_ptr<exec::Pipeline> pipeline;
  // Kept last because Selection embeds a 4 KB array; keeping hot fields
  // before it keeps them in the first two cache lines of ExecState.
  exec::RowBatch scratch;
};

TypedCursor::TypedCursor(const Dataframe* dataframe,
                         std::vector<FilterSpec> filter_specs,
                         std::vector<SortSpec> sort_specs,
                         bool mut)
    : dataframe_(dataframe),
      filter_specs_(std::move(filter_specs)),
      sort_specs_(std::move(sort_specs)),
      mutable_(mut) {
  filter_values_.resize(filter_specs_.size());
  filter_value_list_states_.resize(filter_specs_.size());

  std::vector<uint32_t> cols;
  cols.reserve(filter_specs_.size() + sort_specs_.size());
  for (const auto& spec : filter_specs_) {
    cols.push_back(spec.col);
  }
  for (const auto& spec : sort_specs_) {
    cols.push_back(spec.col);
  }
  std::sort(cols.begin(), cols.end());
  cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
  mutation_columns_ = core::Slab<uint32_t>::Alloc(cols.size());
  for (size_t i = 0; i < cols.size(); ++i) {
    mutation_columns_[i] = cols[i];
  }
}

TypedCursor::~TypedCursor() = default;

void TypedCursor::Reset() {
  std::fill(filter_values_.begin(), filter_values_.end(), nullptr);
  std::fill(filter_value_list_states_.begin(), filter_value_list_states_.end(),
            FilterValueListState{});
  PrepareCursorInternal();
}

void TypedCursor::ExecuteUnchecked() {
  if (PERFETTO_UNLIKELY(NeedsPrepareCursor())) {
    PrepareCursorInternal();
  }
  ExecState& e = *exec_;
  for (const ExecState::Binding& b : e.bindings) {
    b.cast(e.fetcher, b.value, *e.pool, &e.params[b.param]);
  }
  exec::Restart(*e.root, *e.op_state);

  exec::RowBatch* batch = e.root->Next(e.scratch, *e.op_state);
  if (PERFETTO_UNLIKELY(!batch)) {
    is_range_ = true;
    row_ = 0;
    row_end_ = 0;
    return;
  }
  if (PERFETTO_LIKELY(batch->last() && !e.may_be_in_place)) {
    uint32_t n = batch->size();
    if (PERFETTO_UNLIKELY(n == 0)) {
      is_range_ = true;
      row_ = 0;
      row_end_ = 0;
      return;
    }
    const exec::Selection& sel = batch->selection();
    const exec::ColumnView& id_view = batch->column(0);
    if (id_view.kind() == exec::ColumnView::Kind::kSequence) {
      if (sel.prefix()) {
        is_range_ = true;
        row_ = id_view.start();
        row_end_ = row_ + n;
        return;
      }
      if (n == 1) {
        uint32_t r = id_view.start() + sel.indices()[0];
        is_range_ = true;
        row_ = r;
        row_end_ = r + 1;
        return;
      }
    } else if (id_view.kind() == exec::ColumnView::Kind::kFlat &&
               sel.prefix()) {
      is_range_ = false;
      pos_ = static_cast<const uint32_t*>(id_view.data()) + id_view.start();
      end_ = pos_ + n;
      return;
    }
  }
  DrainBatches(batch);
}

void TypedCursor::DrainBatches(exec::RowBatch* first) {
  ExecState& e = *exec_;
  e.rows.clear();
  bool coalescing = true;
  uint32_t range_b = 0;
  uint32_t range_e = 0;
  uint32_t placed = 0;

  for (exec::RowBatch* batch = first; batch != nullptr;
       batch = e.root->Next(e.scratch, *e.op_state)) {
    uint32_t n = batch->size();
    if (n != 0) {
      const exec::RowsInPlace* in_place = PERFETTO_UNLIKELY(e.may_be_in_place)
                                              ? e.root->InPlace(*e.op_state)
                                              : nullptr;
      if (PERFETTO_LIKELY(!in_place)) {
        const exec::Selection& sel = batch->selection();
        const exec::ColumnView& id_view = batch->column(0);
        if (id_view.kind() == exec::ColumnView::Kind::kSequence &&
            sel.prefix() && coalescing) {
          uint32_t start = id_view.start();
          if (range_b == range_e) {
            range_b = start;
            range_e = start + n;
          } else if (start == range_e) {
            range_e += n;
          } else {
            coalescing = false;
            FlushRangeAndAppend(e.rows, range_b, range_e, *batch, nullptr, 0);
          }
        } else if (coalescing) {
          coalescing = false;
          FlushRangeAndAppend(e.rows, range_b, range_e, *batch, nullptr, 0);
        } else {
          AppendRows(e.rows, *batch, nullptr, 0);
        }
      } else {
        coalescing = false;
        AppendRows(e.rows, *batch, in_place, placed);
        placed += n;
      }
    }
    if (batch->last()) {
      break;
    }
  }

  if (coalescing) {
    is_range_ = true;
    row_ = range_b;
    row_end_ = range_e;
  } else {
    is_range_ = false;
    pos_ = e.rows.data();
    end_ = e.rows.data() + e.rows.size();
  }
}

void TypedCursor::PrepareCursorInternal() {
  // Reset value_index before planning (re-planning on mutation/replacement).
  for (auto& spec : filter_specs_) {
    spec.value_index = std::nullopt;
  }
  auto plan_or = dataframe_->PlanQueryLogical(filter_specs_, {}, sort_specs_,
                                              {}, /*cols_used=*/0);
  PERFETTO_CHECK(plan_or.ok());
  const LogicalPlan& logical = *plan_or;

  last_execution_generation_ = dataframe_->replacement_generation_;
  last_execution_mutation_count_ = GetMutations();
  prepared_finalized_ = dataframe_->finalized_;

  // Map LogicalPlan's value_index back to the caller's source_index.
  std::vector<uint32_t> source_of_value_index(filter_specs_.size(), 0);
  for (const auto& spec : filter_specs_) {
    if (spec.value_index.has_value()) {
      if (*spec.value_index >= source_of_value_index.size()) {
        source_of_value_index.resize(*spec.value_index + 1, 0);
      }
      source_of_value_index[*spec.value_index] = spec.source_index;
    }
  }

  auto state = std::make_unique<ExecState>();
  state->pool = dataframe_->string_pool_;
  state->fetcher =
      Fetcher{{}, filter_values_.data(), filter_value_list_states_.data()};

  // Column 0 of every batch is always the row index (synthetic Id column).
  std::vector<std::shared_ptr<const Column>> batch_cols;
  batch_cols.push_back(std::make_shared<const Column>(
      Column{Storage{Storage::Id{dataframe_->row_count_}},
             NullStorage{NullStorage::NonNull{}}, IdSorted{}, NoDuplicates{}}));
  std::vector<uint32_t> batch_col_of(dataframe_->columns_.size(),
                                     std::numeric_limits<uint32_t>::max());
  auto ensure_batch_col = [&](uint32_t df_col) -> uint32_t {
    if (batch_col_of[df_col] == std::numeric_limits<uint32_t>::max()) {
      batch_col_of[df_col] = static_cast<uint32_t>(batch_cols.size());
      batch_cols.push_back(dataframe_->columns_[df_col]);
    }
    return batch_col_of[df_col];
  };

  auto add_param = [&](StorageType storage, Op op,
                       uint32_t value_index) -> uint32_t {
    StorageType cast_type = storage.Is<Id>() ? StorageType{Uint32{}} : storage;
    auto param = static_cast<uint32_t>(state->params.size());
    state->params.emplace_back();
    state->bindings.push_back(
        {op.Is<In>() ? exec::GetParamListCaster<Fetcher>(cast_type)
                     : exec::GetParamCaster<Fetcher>(cast_type, op),
         source_of_value_index[value_index], param});
    return param;
  };

  bool is_empty = false;
  std::optional<uint32_t> index_idx;
  std::vector<exec::IndexScan::Equality> index_eqs;
  std::vector<exec::SortedSearches::Search> sorted_searches;
  std::vector<exec::Filter::Condition> filter_conds;
  exec::ReadDirection direction = exec::ReadDirection::kForwards;
  std::vector<SortSpec> sort_keys;

  for (const logical::Operation& op : logical.ops) {
    if (std::holds_alternative<logical::Empty>(op)) {
      is_empty = true;
      break;
    }
    if (const auto* idx = std::get_if<logical::IndexFilter>(&op)) {
      // IndexScan handles leading Eq predicates; any trailing In predicate
      // falls through to a Filter condition.
      for (const auto& p : idx->predicates) {
        PERFETTO_CHECK(p.value_index.has_value());
        uint32_t param = add_param(p.storage, p.op, *p.value_index);
        if (p.op.Is<Eq>() && !p.storage.Is<Id>() &&
            (!index_idx || *index_idx == idx->index)) {
          index_idx = idx->index;
          index_eqs.push_back({dataframe_->columns_[p.col], param});
        } else {
          filter_conds.push_back({ensure_batch_col(p.col), p.op, param});
        }
      }
    } else if (const auto* f = std::get_if<logical::Filter>(&op)) {
      uint32_t param = 0;
      if (f->value_index && !f->op.IsAnyOf<NullOp>()) {
        param = add_param(f->storage, f->op, *f->value_index);
      }
      if (std::holds_alternative<logical::BinarySearch>(f->strategy)) {
        sorted_searches.push_back(
            {dataframe_->columns_[f->col],
             exec::SortedSearches::Search::Kind::kBinarySearch, f->op, param});
      } else if (std::holds_alternative<logical::SetIdSortedSearch>(
                     f->strategy)) {
        sorted_searches.push_back({dataframe_->columns_[f->col],
                                   exec::SortedSearches::Search::Kind::kSetIdEq,
                                   f->op, param});
      } else if (std::holds_alternative<logical::SmallValueLookup>(
                     f->strategy)) {
        sorted_searches.push_back(
            {dataframe_->columns_[f->col],
             exec::SortedSearches::Search::Kind::kSmallValueEq, f->op, param});
      } else {
        filter_conds.push_back({ensure_batch_col(f->col), f->op, param});
      }
    } else if (std::holds_alternative<logical::Reverse>(op)) {
      direction = exec::ReadDirection::kBackwards;
    } else if (const auto* s = std::get_if<logical::Sort>(&op)) {
      sort_keys = s->keys;
    }
  }

  std::vector<exec::Pipeline::Step> steps;
  if (is_empty) {
    state->bindings.clear();
    state->params.clear();
    state->source = std::make_unique<exec::EmptySource>();
  } else {
    bool use_index = index_idx.has_value() && !index_eqs.empty();
    if (use_index && !sort_specs_.empty() && sort_keys.empty() &&
        (direction == exec::ReadDirection::kBackwards ||
         index_eqs.size() <
             dataframe_->indexes_[*index_idx].columns().size())) {
      sort_keys = sort_specs_;
    }
    if (!filter_conds.empty()) {
      steps.emplace_back(
          std::make_unique<exec::Filter>(std::move(filter_conds), state->pool));
    }
    if (!sort_keys.empty()) {
      exec::SortSpec spec;
      spec.pool = state->pool;
      for (const SortSpec& k : sort_keys) {
        spec.keys.push_back({ensure_batch_col(k.col),
                             k.direction == SortDirection::kDescending});
      }
      auto sort = std::make_unique<exec::Sort>(std::move(spec));
      std::vector<bool> unread(batch_cols.size(), true);
      unread[0] = false;
      sort->SetUnreadColumns(std::move(unread));
      sort->ServeInPlace();
      steps.emplace_back(std::move(sort));
    }

    if (use_index) {
      // IndexScan reads in index order (forwards only).
      state->source = std::make_unique<exec::IndexScan>(
          std::move(batch_cols), dataframe_->indexes_[*index_idx],
          std::move(index_eqs), std::move(sorted_searches), state->pool);
    } else if (!sorted_searches.empty()) {
      state->source = std::make_unique<exec::SortedScan>(
          std::move(batch_cols), dataframe_->row_count_,
          std::move(sorted_searches), state->pool, direction);
    } else {
      state->source = std::make_unique<exec::DataframeScan>(
          std::move(batch_cols), dataframe_->row_count_, direction);
    }
  }

  state->root = state->source.get();
  if (!steps.empty()) {
    state->pipeline =
        std::make_unique<exec::Pipeline>(*state->source, std::move(steps));
    state->root = state->pipeline.get();
  }
  state->context.SetParams(state->params);
  state->op_state = state->root->MakeState(state->context);
  state->may_be_in_place = state->root->HasInPlace();
  exec_ = std::move(state);
  is_range_ = true;
  pos_ = nullptr;
  end_ = nullptr;
  row_ = 0;
  row_end_ = 0;
}

}  // namespace perfetto::trace_processor::core::dataframe
