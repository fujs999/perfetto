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

#include "src/trace_processor/perfetto_sql/pipeline/builder.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "perfetto/base/logging.h"
#include "perfetto/ext/base/span.h"
#include "perfetto/ext/base/status_or.h"
#include "src/trace_processor/core/common/storage_types.h"
#include "src/trace_processor/core/dataframe/dataframe.h"
#include "src/trace_processor/core/exec/distinct.h"
#include "src/trace_processor/core/exec/graph_tree.h"
#include "src/trace_processor/perfetto_sql/pipeline/aggregate.h"
#include "src/trace_processor/perfetto_sql/pipeline/column_pruning.h"
#include "src/trace_processor/perfetto_sql/pipeline/expression.h"
#include "src/trace_processor/perfetto_sql/pipeline/literal.h"
#include "src/trace_processor/perfetto_sql/pipeline/logical_plan.h"
#include "src/trace_processor/perfetto_sql/pipeline/operations/aggregate_stage.h"
#include "src/trace_processor/perfetto_sql/pipeline/operations/compute.h"
#include "src/trace_processor/perfetto_sql/pipeline/operations/distinct.h"
#include "src/trace_processor/perfetto_sql/pipeline/operations/graph_tree.h"
#include "src/trace_processor/perfetto_sql/pipeline/operations/interval_fill_gaps.h"
#include "src/trace_processor/perfetto_sql/pipeline/operations/interval_flatten.h"
#include "src/trace_processor/perfetto_sql/pipeline/operations/interval_intersect.h"
#include "src/trace_processor/perfetto_sql/pipeline/operations/limit.h"
#include "src/trace_processor/perfetto_sql/pipeline/operations/order_by.h"
#include "src/trace_processor/perfetto_sql/pipeline/operations/scan.h"
#include "src/trace_processor/perfetto_sql/pipeline/operations/tree_accumulate.h"
#include "src/trace_processor/perfetto_sql/pipeline/operations/tree_key_paths.h"
#include "src/trace_processor/perfetto_sql/pipeline/operations/where.h"
#include "src/trace_processor/perfetto_sql/pipeline/plan_types.h"
#include "src/trace_processor/sqlite/sql_source.h"

namespace perfetto::trace_processor::pipeline {
namespace {

std::vector<ColumnId> ToColumnIds(base::Span<const Builder::Column> cols) {
  std::vector<ColumnId> ids;
  ids.reserve(cols.size());
  for (Builder::Column col : cols) {
    ids.push_back(col.id);
  }
  return ids;
}

std::vector<Builder::Column> AddAggregates(
    LogicalPlan* plan,
    base::Span<const Builder::AggregateItem> items,
    std::vector<Aggregate>* out_aggs) {
  std::vector<Builder::Column> out_cols;
  out_cols.reserve(items.size());
  out_aggs->reserve(items.size());
  for (const Builder::AggregateItem& item : items) {
    NameId name = plan->names().Intern(item.name);
    ColumnId col_id = plan->AddColumn(name, core::Int64{});
    Aggregate agg;
    agg.function = item.function;
    agg.column = item.column.id;
    agg.output = col_id;
    out_aggs->push_back(agg);
    out_cols.push_back(Builder::Column{col_id});
  }
  return out_cols;
}

}  // namespace

Builder::Builder() : plan_(std::make_unique<LogicalPlan>()) {}
Builder::Builder(Builder&&) noexcept = default;
Builder& Builder::operator=(Builder&&) noexcept = default;
Builder::~Builder() = default;

NameId Builder::InternName(std::string_view text) {
  PERFETTO_CHECK(plan_ != nullptr);
  return plan_->names().Intern(text);
}

const std::string& Builder::NameText(NameId name) const {
  PERFETTO_CHECK(plan_ != nullptr);
  return plan_->names().text(name);
}

bool Builder::SameName(NameId a, NameId b) const {
  PERFETTO_CHECK(plan_ != nullptr);
  return plan_->names().Same(a, b);
}

PlanType Builder::ColumnType(Column column) const {
  PERFETTO_CHECK(plan_ != nullptr);
  return plan_->columns()[column.id].type;
}

base::StatusOr<PlanType> Builder::CheckExprType(const Expr& expr) const {
  PERFETTO_CHECK(plan_ != nullptr);
  return pipeline::CheckExprType(*plan_, expr);
}

Builder::RelationWithColumns Builder::Scan(
    const core::dataframe::Dataframe& schema,
    base::Span<const uint32_t> column_indices) {
  PERFETTO_CHECK(plan_ != nullptr);
  pipeline::Scan scan;
  ScanDataframeArg source;
  source.index = next_arg_index_++;
  source.read.reserve(column_indices.size());
  std::vector<Column> out_cols;
  out_cols.reserve(column_indices.size());
  for (uint32_t i : column_indices) {
    NameId name = plan_->names().Intern(schema.column_names()[i]);
    ColumnId col_id = plan_->AddColumn(name, Scan::ColumnTypeFor(schema, i));
    scan.columns_.push_back({name, col_id});
    source.read.push_back(i);
    out_cols.push_back(Column{col_id});
  }
  scan.source_ = std::move(source);
  PlanNodeId node = plan_->AddNode(std::move(scan));
  return {Relation{node}, std::move(out_cols)};
}

Builder::RelationWithColumns Builder::Scan(
    const core::dataframe::Dataframe& schema) {
  std::vector<uint32_t> indices;
  const std::vector<std::string>& names = schema.column_names();
  indices.reserve(names.size());
  for (uint32_t i = 0; i < names.size(); ++i) {
    if (!core::dataframe::IsHiddenColumn(names[i])) {
      indices.push_back(i);
    }
  }
  return Scan(schema, indices);
}

Builder::RelationWithColumns Builder::ScanTable(
    const core::dataframe::Dataframe& schema,
    std::string table_name,
    base::Span<const TableColumn> columns) {
  PERFETTO_CHECK(plan_ != nullptr);
  pipeline::Scan scan;
  ScanDataframe source;
  source.name = std::move(table_name);
  source.read.reserve(columns.size());
  std::vector<Column> out_cols;
  out_cols.reserve(columns.size());
  for (const TableColumn& col : columns) {
    NameId out_name = plan_->names().Intern(col.name);
    NameId df_name = plan_->names().Intern(schema.column_names()[col.index]);
    ColumnId col_id =
        plan_->AddColumn(out_name, Scan::ColumnTypeFor(schema, col.index));
    scan.columns_.push_back({out_name, col_id});
    source.read.push_back({col.index, df_name});
    out_cols.push_back(Column{col_id});
  }
  scan.source_ = std::move(source);
  PlanNodeId node = plan_->AddNode(std::move(scan));
  return {Relation{node}, std::move(out_cols)};
}

Builder::RelationWithColumns Builder::ScanSql(
    SqlSource sql,
    base::Span<const SqlColumn> columns) {
  PERFETTO_CHECK(plan_ != nullptr);
  pipeline::Scan scan;
  scan.source_ = std::move(sql);
  std::vector<Column> out_cols;
  out_cols.reserve(columns.size());
  for (const SqlColumn& col : columns) {
    NameId name = plan_->names().Intern(col.name);
    ColumnId col_id = plan_->AddColumn(name, col.type);
    scan.columns_.push_back({name, col_id});
    out_cols.push_back(Column{col_id});
  }
  PlanNodeId node = plan_->AddNode(std::move(scan));
  return {Relation{node}, std::move(out_cols)};
}

Builder::Relation Builder::Where(Relation input,
                                 std::vector<WhereCondition> conditions) {
  PERFETTO_CHECK(plan_ != nullptr);
  if (conditions.empty()) {
    return input;
  }
  pipeline::Where where;
  where.predicates_.reserve(conditions.size());
  for (WhereCondition& cond : conditions) {
    WherePredicate predicate;
    predicate.column = cond.column.id;
    predicate.op = cond.op;
    predicate.first_literal = static_cast<uint32_t>(where.literals_.size());
    predicate.literal_count = static_cast<uint32_t>(cond.values.size());
    for (Literal& val : cond.values) {
      where.literals_.push_back(std::move(val));
    }
    where.predicates_.push_back(predicate);
  }
  return Relation{plan_->AddNode(std::move(where), {input.id})};
}

Builder::RelationWithColumns Builder::Compute(Relation input,
                                              std::vector<ComputeItem> items) {
  PERFETTO_CHECK(plan_ != nullptr);
  if (items.empty()) {
    return {input, {}};
  }
  std::vector<pipeline::Compute::Item> computed;
  computed.reserve(items.size());
  std::vector<Column> out_cols;
  out_cols.reserve(items.size());
  for (ComputeItem& item : items) {
    NameId name = plan_->names().Intern(item.name);
    ColumnId col_id = plan_->AddColumn(name, item.type);
    computed.push_back({col_id, std::move(item.expr)});
    out_cols.push_back(Column{col_id});
  }
  PlanNodeId node =
      plan_->AddNode(pipeline::Compute(std::move(computed)), {input.id});
  return {Relation{node}, std::move(out_cols)};
}

Builder::Relation Builder::Distinct(Relation input,
                                    base::Span<const Column> keys) {
  PERFETTO_CHECK(plan_ != nullptr);
  if (keys.empty()) {
    return input;
  }
  PERFETTO_CHECK(keys.size() <= core::exec::Distinct::kMaxColumns);
  pipeline::Distinct distinct;
  distinct.columns_ = ToColumnIds(keys);
  return Relation{plan_->AddNode(std::move(distinct), {input.id})};
}

Builder::RelationWithColumns Builder::Aggregate(
    Relation input,
    base::Span<const Column> keys,
    base::Span<const AggregateItem> aggregates) {
  PERFETTO_CHECK(plan_ != nullptr);
  AggregateStage stage;
  stage.keys_ = ToColumnIds(keys);
  std::vector<Column> out_cols =
      AddAggregates(plan_.get(), aggregates, &stage.aggregates_);
  PlanNodeId node = plan_->AddNode(std::move(stage), {input.id});
  return {Relation{node}, std::move(out_cols)};
}

Builder::Relation Builder::OrderBy(Relation input, std::vector<OrderKey> keys) {
  PERFETTO_CHECK(plan_ != nullptr);
  if (keys.empty()) {
    return input;
  }
  pipeline::OrderBy order;
  order.keys_.reserve(keys.size());
  for (const OrderKey& key : keys) {
    order.keys_.push_back(SortKey{key.column.id, key.descending});
  }
  return Relation{plan_->AddNode(std::move(order), {input.id})};
}

Builder::Relation Builder::Limit(Relation input,
                                 int64_t count,
                                 int64_t offset) {
  PERFETTO_CHECK(plan_ != nullptr);
  pipeline::Limit limit;
  limit.count_ = count;
  limit.offset_ = offset;
  return Relation{plan_->AddNode(std::move(limit), {input.id})};
}

Builder::RelationWithColumns Builder::TreeAccumulate(
    Relation input,
    TreeDirection direction,
    Column node,
    Column parent,
    base::Span<const AggregateItem> aggregates) {
  PERFETTO_CHECK(plan_ != nullptr);
  pipeline::TreeAccumulate acc;
  acc.direction_ = direction;
  acc.node_column_ = node.id;
  acc.parent_column_ = parent.id;
  std::vector<Column> out_cols =
      AddAggregates(plan_.get(), aggregates, &acc.aggregates_);
  PlanNodeId node_id = plan_->AddNode(std::move(acc), {input.id});
  return {Relation{node_id}, std::move(out_cols)};
}

Builder::TreeKeyPathsResult Builder::TreeKeyPaths(
    Relation input,
    Column node,
    Column parent,
    base::Span<const Column> keys,
    std::string_view path_name,
    std::string_view parent_path_name) {
  PERFETTO_CHECK(plan_ != nullptr);
  pipeline::TreeKeyPaths paths;
  paths.node_column_ = node.id;
  paths.parent_column_ = parent.id;
  paths.keys_ = ToColumnIds(keys);
  paths.path_ =
      plan_->AddColumn(plan_->names().Intern(path_name), core::Int64{});
  paths.parent_path_ =
      plan_->AddColumn(plan_->names().Intern(parent_path_name), core::Int64{});
  Column path{paths.path_};
  Column parent_path{paths.parent_path_};
  PlanNodeId node_id = plan_->AddNode(std::move(paths), {input.id});
  return {Relation{node_id}, path, parent_path};
}

Builder::GraphTreeResult Builder::GraphTree(
    core::exec::GraphTreeSpec::Kind kind,
    Relation nodes,
    Column node,
    base::Span<const Column> carried,
    Relation edges,
    Column source,
    Column target,
    Relation seeds,
    Column seed,
    std::string_view parent_name) {
  PERFETTO_CHECK(plan_ != nullptr);
  pipeline::GraphTree tree;
  tree.kind_ = kind;
  tree.node_ = node.id;
  tree.carried_ = ToColumnIds(carried);
  tree.source_ = source.id;
  tree.target_ = target.id;
  tree.seed_ = seed.id;
  tree.parent_ =
      plan_->AddColumn(plan_->names().Intern(parent_name), core::Int64{});
  Column parent{tree.parent_};
  PlanNodeId node_id =
      plan_->AddNode(std::move(tree), {nodes.id, edges.id, seeds.id});
  return {Relation{node_id}, parent};
}

Builder::IntervalIntersectResult Builder::IntervalIntersect(
    std::vector<IntervalOperand> operands,
    std::string_view ts_name,
    std::string_view dur_name) {
  PERFETTO_CHECK(plan_ != nullptr);
  pipeline::IntervalIntersect isect;
  isect.ts_ = plan_->AddColumn(plan_->names().Intern(ts_name), core::Int64{});
  isect.dur_ = plan_->AddColumn(plan_->names().Intern(dur_name), core::Int64{});
  std::vector<PlanNodeId> children;
  children.reserve(operands.size());
  isect.operands_.reserve(operands.size());
  for (const IntervalOperand& op : operands) {
    pipeline::IntervalIntersect::Operand converted;
    converted.ts = op.ts.id;
    converted.dur = op.dur.id;
    converted.keys = ToColumnIds(op.keys);
    converted.carried = ToColumnIds(op.carried);
    isect.operands_.push_back(std::move(converted));
    children.push_back(op.relation.id);
  }
  Column ts{isect.ts_};
  Column dur{isect.dur_};
  PlanNodeId node_id = plan_->AddNode(std::move(isect), std::move(children));
  return {Relation{node_id}, ts, dur};
}

Builder::IntervalFlattenResult Builder::IntervalFlatten(
    Relation input,
    Column ts,
    Column dur,
    base::Span<const Column> keys,
    base::Span<const AggregateItem> aggregates,
    std::string_view ts_name,
    std::string_view dur_name) {
  PERFETTO_CHECK(plan_ != nullptr);
  pipeline::IntervalFlatten flatten;
  flatten.ts_ = ts.id;
  flatten.dur_ = dur.id;
  flatten.keys_ = ToColumnIds(keys);
  std::vector<Column> agg_cols =
      AddAggregates(plan_.get(), aggregates, &flatten.aggregates_);
  flatten.out_ts_ =
      plan_->AddColumn(plan_->names().Intern(ts_name), core::Int64{});
  flatten.out_dur_ =
      plan_->AddColumn(plan_->names().Intern(dur_name), core::Int64{});
  Column out_ts{flatten.out_ts_};
  Column out_dur{flatten.out_dur_};
  PlanNodeId node_id = plan_->AddNode(std::move(flatten), {input.id});
  return {Relation{node_id}, out_ts, out_dur, std::move(agg_cols)};
}

Builder::RelationWithColumns Builder::IntervalFillGaps(
    Relation input,
    Column ts,
    Column dur,
    base::Span<const Column> keys,
    Relation background,
    Column bg_ts,
    Column bg_dur,
    base::Span<const Column> bg_keys,
    base::Span<const FillGapsOutput> outputs) {
  PERFETTO_CHECK(plan_ != nullptr);
  pipeline::IntervalFillGaps fill;
  fill.ts_ = ts.id;
  fill.dur_ = dur.id;
  fill.keys_ = ToColumnIds(keys);
  fill.background_ts_ = bg_ts.id;
  fill.background_dur_ = bg_dur.id;
  fill.background_keys_ = ToColumnIds(bg_keys);
  fill.outputs_.reserve(outputs.size());
  std::vector<Column> out_cols;
  out_cols.reserve(outputs.size());
  for (const FillGapsOutput& out : outputs) {
    pipeline::IntervalFillGaps::Output converted;
    converted.input = out.input.id;
    if (out.background) {
      converted.background = out.background->id;
    }
    converted.column =
        plan_->AddColumn(plan_->names().Intern(out.name), out.type);
    out_cols.push_back(Column{converted.column});
    fill.outputs_.push_back(converted);
  }
  PlanNodeId node_id =
      plan_->AddNode(std::move(fill), {input.id, background.id});
  return {Relation{node_id}, std::move(out_cols)};
}

PreparedStatement Builder::Finish(Relation root,
                                  base::Span<const OutputColumn> outputs) {
  PERFETTO_CHECK(plan_ != nullptr);
  plan_->SetRoot(root.id);
  plan_->output().clear();
  plan_->output().reserve(outputs.size());
  for (const OutputColumn& out : outputs) {
    PERFETTO_CHECK(out.column.id < plan_->columns().size());
    plan_->output().push_back(
        NamedColumn{plan_->names().Intern(out.name), out.column.id});
  }
  PruneColumns(*plan_);
  return PreparedStatement(std::move(plan_));
}

PreparedStatement Builder::Finish(Relation root,
                                  base::Span<const Column> outputs) {
  PERFETTO_CHECK(plan_ != nullptr);
  plan_->SetRoot(root.id);
  plan_->output().clear();
  plan_->output().reserve(outputs.size());
  for (Column col : outputs) {
    PERFETTO_CHECK(col.id < plan_->columns().size());
    plan_->output().push_back(
        NamedColumn{plan_->columns()[col.id].name, col.id});
  }
  PruneColumns(*plan_);
  return PreparedStatement(std::move(plan_));
}

}  // namespace perfetto::trace_processor::pipeline
