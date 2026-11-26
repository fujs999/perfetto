/*
 * Copyright (C) 2019 The Android Open Source Project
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

#include "src/traceconv/trace_to_json.h"

#include <cstddef>
#include <cstdint>
#include <istream>
#include <memory>
#include <ostream>
#include <string>

#include "perfetto/base/logging.h"
#include "perfetto/base/status.h"
#include "perfetto/ext/base/progress_reporter.h"
#include "perfetto/trace_processor/io.h"
#include "perfetto/trace_processor/iterator.h"
#include "perfetto/trace_processor/trace_processor.h"
#include "src/traceconv/utils.h"

namespace perfetto {
namespace trace_to_text {

namespace {

const char kTraceFooter[] = R"(,
  "controllerTraceDataKey": "systraceController"
})";

// Streams sequential writes from SQL EXPORT_JSON() into a TraceWriter while
// holding back the final byte so TraceToJson can verify and strip the closing
// '}' before appending system trace data.
class TraceWriterFile final : public trace_processor::io::File {
 public:
  TraceWriterFile(TraceWriter* writer, bool* has_trailing_brace)
      : writer_(writer), has_trailing_brace_(has_trailing_brace) {}

  base::Status ReadAt(uint64_t, void*, size_t, size_t*) override {
    return base::ErrStatus("ReadAt not supported");
  }

  base::Status WriteAt(uint64_t offset,
                       const void* data,
                       size_t size) override {
    if (offset != expected_offset_) {
      return base::ErrStatus("Non-sequential write not supported");
    }
    if (size == 0) {
      return base::OkStatus();
    }
    const auto* bytes = static_cast<const char*>(data);
    if (has_trailing_byte_) {
      writer_->Write(&trailing_byte_, 1);
    }
    if (size > 1) {
      writer_->Write(bytes, size - 1);
    }
    trailing_byte_ = bytes[size - 1];
    has_trailing_byte_ = true;
    *has_trailing_brace_ = (trailing_byte_ == '}');
    expected_offset_ += size;
    return base::OkStatus();
  }

  base::Status Truncate(uint64_t) override {
    return base::ErrStatus("Truncate not supported");
  }

  base::Status GetSize(uint64_t*) override {
    return base::ErrStatus("GetSize not supported");
  }

  base::Status Flush() override { return base::OkStatus(); }

 private:
  TraceWriter* writer_;
  bool* has_trailing_brace_;
  uint64_t expected_offset_ = 0;
  char trailing_byte_ = 0;
  bool has_trailing_byte_ = false;
};

class TraceWriterFileSystem final : public trace_processor::io::FileSystem {
 public:
  explicit TraceWriterFileSystem(TraceWriter* writer) : writer_(writer) {}

  base::Status OpenFile(
      const std::string&,
      const trace_processor::io::FileOpenOptions&,
      std::unique_ptr<trace_processor::io::File>* file) override {
    has_trailing_brace_ = false;
    file->reset(new TraceWriterFile(writer_, &has_trailing_brace_));
    return base::OkStatus();
  }

  base::Status DeleteFile(const std::string&) override {
    return base::ErrStatus("DeleteFile not supported");
  }

  base::Status FileExists(const std::string&, bool*) override {
    return base::ErrStatus("FileExists not supported");
  }

  bool has_trailing_brace() const { return has_trailing_brace_; }

 private:
  TraceWriter* writer_;
  bool has_trailing_brace_ = false;
};

class TraceWriterPlatform final
    : public trace_processor::TraceProcessor::PlatformInterface {
 public:
  explicit TraceWriterPlatform(trace_processor::io::FileSystem* file_system)
      : file_system_(file_system) {}

  trace_processor::io::FileSystem* GetFileSystem() override {
    return file_system_;
  }

 private:
  trace_processor::io::FileSystem* file_system_;
};

bool ExportUserspaceEvents(trace_processor::TraceProcessor* tp,
                           const TraceWriterFileSystem& file_system) {
  auto& progress = base::ProgressReporter::GetInstance();
  progress.Update("Converting userspace events");

  auto it = tp->ExecuteQuery("SELECT EXPORT_JSON('trace.json')");
  bool has_row = it.Next();
  while (it.Next()) {
  }
  base::Status status = it.Status();
  progress.Clear();
  if (!status.ok()) {
    PERFETTO_ELOG("Could not convert userspace events: %s", status.c_message());
    return false;
  }
  if (!has_row || !file_system.has_trailing_brace()) {
    PERFETTO_ELOG("Could not convert userspace events: invalid JSON output");
    return false;
  }
  return true;
}

}  // namespace

base::Status TraceToJson(std::istream* input,
                         std::ostream* output,
                         bool compress,
                         Keep truncate_keep,
                         bool full_sort) {
  std::unique_ptr<TraceWriter> trace_writer(
      compress ? new DeflateTraceWriter(output) : new TraceWriter(output));
  TraceWriterFileSystem file_system(trace_writer.get());
  TraceWriterPlatform platform(&file_system);

  trace_processor::Config config;
  config.enable_sql_file_access = true;
  config.sorting_mode = full_sort
                            ? trace_processor::SortingMode::kForceFullSort
                            : trace_processor::SortingMode::kDefaultHeuristics;
  std::unique_ptr<trace_processor::TraceProcessor> tp =
      trace_processor::TraceProcessor::CreateInstance(config, &platform);

  if (!ReadTraceUnfinalized(tp.get(), input))
    return base::ErrStatus("failed to read trace");
  if (auto status = tp->NotifyEndOfFile(); !status.ok()) {
    return base::ErrStatus("failed to finalize trace: %s", status.c_message());
  }

  // TODO(eseckler): Support truncation of userspace event data.
  if (!ExportUserspaceEvents(tp.get(), file_system)) {
    // ExportJson streams directly to |trace_writer|, so emitting an empty
    // trace header here would corrupt any output already written. Report the
    // conversion failure instead of silently dropping userspace events.
    return base::ErrStatus(
        "failed to convert userspace events (see errors above)");
  }
  trace_writer->Write(",\n");

  int ret = ExtractSystrace(tp.get(), trace_writer.get(),
                            /*wrapped_in_json=*/true, truncate_keep);
  if (ret) {
    return base::ErrStatus("failed to convert ftrace events");
  }

  trace_writer->Write(kTraceFooter);
  return base::OkStatus();
}

}  // namespace trace_to_text
}  // namespace perfetto
