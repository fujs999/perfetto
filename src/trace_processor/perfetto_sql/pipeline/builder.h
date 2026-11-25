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

#ifndef SRC_TRACE_PROCESSOR_PERFETTO_SQL_PIPELINE_BUILDER_H_
#define SRC_TRACE_PROCESSOR_PERFETTO_SQL_PIPELINE_BUILDER_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "perfetto/ext/base/span.h"
#include "perfetto/ext/base/status_or.h"
#include "src/trace_processor/core/common/op_types.h"
#include "src/trace_processor/core/exec/aggregate_function.h"
#include "src/trace_processor/core/exec/graph_tree.h"
#include "src/trace_processor/perfetto_sql/pipeline/expression.h"
#include "src/trace_processor/perfetto_sql/pipeline/literal.h"
#include "src/trace_processor/perfetto_sql/pipeline/plan_types.h"
#include "src/trace_processor/perfetto_sql/pipeline/prepared_statement.h"
#include "src/trace_processor/sqlite/sql_source.h"

namespace perfetto::trace_processor::core::dataframe {
class Dataframe;
}  // namespace perfetto::trace_processor::core::dataframe

namespace perfetto::trace_processor::pipeline {

class LogicalPlan;

// Constructs a PreparedStatement one relation at a time.
//
// Sources (`Scan`, `ScanTable`, `ScanSql`) produce a `Relation` and `Column`
// handles; each stage consumes one or more `Relation`s and returns the next;
// `Finish()` prunes unused columns and consumes the builder into a
// PreparedStatement.
class Builder {
 public:
  struct Relation {
    uint32_t id = 0;

    bool operator==(const Relation& other) const { return id == other.id; }
    bool operator!=(const Relation& other) const { return id != other.id; }
  };

  struct Column {
    uint32_t id = 0;

    bool operator==(const Column& other) const { return id == other.id; }
    bool operator!=(const Column& other) const { return id != other.id; }
  };

  struct OutputColumn {
    std::string name;
    Column column;
  };

  struct RelationWithColumns {
    Relation relation;
    std::vector<Column> columns;
  };

  struct TableColumn {
    std::string name;
    uint32_t index = 0;
  };

  struct SqlColumn {
    std::string name;
    PlanType type;
  };

  struct WhereCondition {
    Column column;
    core::Op op{core::Eq{}};
    // Empty for IsNull/IsNotNull; 1 value for scalar ops; 1+ values for IN.
    std::vector<Literal> values;
  };

  struct ComputeItem {
    std::string name;
    PlanType type;
    Expr expr;
  };

  struct AggregateItem {
    using Function = core::exec::AggregateCall::Function;
    std::string name;
    Function function = Function::kCountStar;
    // Ignored for kCountStar.
    Column column;
  };

  struct OrderKey {
    Column column;
    bool descending = false;
  };

  struct IntervalOperand {
    Relation relation;
    Column ts;
    Column dur;
    std::vector<Column> keys;
    std::vector<Column> carried;
  };

  struct FillGapsOutput {
    std::string name;
    PlanType type;
    Column input;
    std::optional<Column> background;
  };

  struct TreeKeyPathsResult {
    Relation relation;
    Column path;
    Column parent_path;
  };

  struct GraphTreeResult {
    Relation relation;
    Column parent;
  };

  struct IntervalIntersectResult {
    Relation relation;
    Column ts;
    Column dur;
  };

  struct IntervalFlattenResult {
    Relation relation;
    Column ts;
    Column dur;
    std::vector<Column> aggregates;
  };

  Builder();
  Builder(Builder&&) noexcept;
  Builder& operator=(Builder&&) noexcept;
  Builder(const Builder&) = delete;
  Builder& operator=(const Builder&) = delete;
  ~Builder();

  NameId InternName(std::string_view text);
  const std::string& NameText(NameId name) const;
  bool SameName(NameId a, NameId b) const;

  PlanType ColumnType(Column column) const;
  base::StatusOr<PlanType> CheckExprType(const Expr& expr) const;

  // Scans `column_indices` of the next positional input in
  // `ExecutionContext::args`. `schema` is inspected only during this call.
  RelationWithColumns Scan(const core::dataframe::Dataframe& schema,
                           base::Span<const uint32_t> column_indices);
  // Scans all non-hidden columns of `schema` as the next positional input.
  RelationWithColumns Scan(const core::dataframe::Dataframe& schema);

  // Scans `columns` of a table resolved from `ExecutionContext::catalog`.
  RelationWithColumns ScanTable(const core::dataframe::Dataframe& schema,
                                std::string table_name,
                                base::Span<const TableColumn> columns);

  // Scans a SQL subquery hoisted into an argument by `ToSqliteSql()`.
  RelationWithColumns ScanSql(SqlSource sql,
                              base::Span<const SqlColumn> columns);

  Relation Where(Relation input, std::vector<WhereCondition> conditions);
  RelationWithColumns Compute(Relation input, std::vector<ComputeItem> items);
  Relation Distinct(Relation input, base::Span<const Column> keys);
  RelationWithColumns Aggregate(Relation input,
                                base::Span<const Column> keys,
                                base::Span<const AggregateItem> aggregates);
  Relation OrderBy(Relation input, std::vector<OrderKey> keys);
  // Negative `count` keeps all rows; negative `offset` skips none.
  Relation Limit(Relation input, int64_t count, int64_t offset = 0);

  RelationWithColumns TreeAccumulate(
      Relation input,
      TreeDirection direction,
      Column node,
      Column parent,
      base::Span<const AggregateItem> aggregates);
  TreeKeyPathsResult TreeKeyPaths(Relation input,
                                  Column node,
                                  Column parent,
                                  base::Span<const Column> keys,
                                  std::string_view path_name,
                                  std::string_view parent_path_name);
  GraphTreeResult GraphTree(core::exec::GraphTreeSpec::Kind kind,
                            Relation nodes,
                            Column node,
                            base::Span<const Column> carried,
                            Relation edges,
                            Column source,
                            Column target,
                            Relation seeds,
                            Column seed,
                            std::string_view parent_name);
  IntervalIntersectResult IntervalIntersect(
      std::vector<IntervalOperand> operands,
      std::string_view ts_name = "ts",
      std::string_view dur_name = "dur");
  IntervalFlattenResult IntervalFlatten(
      Relation input,
      Column ts,
      Column dur,
      base::Span<const Column> keys,
      base::Span<const AggregateItem> aggregates,
      std::string_view ts_name = "ts",
      std::string_view dur_name = "dur");
  RelationWithColumns IntervalFillGaps(
      Relation input,
      Column ts,
      Column dur,
      base::Span<const Column> keys,
      Relation background,
      Column bg_ts,
      Column bg_dur,
      base::Span<const Column> bg_keys,
      base::Span<const FillGapsOutput> outputs);

  // Consumes this builder into a PreparedStatement outputting `outputs`.
  PreparedStatement Finish(Relation root,
                           base::Span<const OutputColumn> outputs);
  PreparedStatement Finish(Relation root, base::Span<const Column> outputs);

 private:
  std::unique_ptr<LogicalPlan> plan_;
  uint32_t next_arg_index_ = 0;
};

}  // namespace perfetto::trace_processor::pipeline

#endif  // SRC_TRACE_PROCESSOR_PERFETTO_SQL_PIPELINE_BUILDER_H_
