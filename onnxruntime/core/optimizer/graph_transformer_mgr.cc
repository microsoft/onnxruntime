// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/graph_transformer_mgr.h"
#include "core/optimizer/rule_based_graph_transformer.h"

#include <memory>
#include <string>
#include <utility>

using namespace onnxruntime;
using namespace ::onnxruntime::common;

namespace onnxruntime {

common::Status GraphTransformerManager::SetSteps(unsigned steps) {
  steps_ = steps;
  return Status::OK();
}

common::Status GraphTransformerManager::GetSteps(unsigned& steps) const {
  steps = steps_;
  return Status::OK();
}

common::Status GraphTransformerManager::ApplyTransformers(Graph& graph, TransformerLevel level,
                                                          const logging::Logger& logger) const {
  _is_graph_modified = false;
  const auto& transformers = level_to_transformer_map_.find(level);
  if (transformers == level_to_transformer_map_.end()) {
    LOGS(logger, VERBOSE) << "No graph transformers registered for level " << static_cast<int>(level) << ".";
    return Status::OK();
  }

  const auto& transformer_list = transformers->second;
  const size_t num_transformers = transformer_list.size();

  LOGS(logger, VERBOSE) << "Applying " << num_transformers << " graph transformer(s) for level "
                        << static_cast<int>(level) << " for up to " << steps_ << " step(s).";

  // Track which transformers need to run on subsequent iterations:
  // - Maintain a monotonically increasing `graph_epoch` incremented on every modification.
  //   Any transformer that ran at the current `graph_epoch` without modifying the graph has
  //   already observed the current graph state, so it is skipped on subsequent steps until
  //   another transformer modifies the graph.
  // - Once all remaining non-apply-once transformers have observed the current `graph_epoch`,
  //   the pass loop terminates immediately instead of running a redundant verification pass.
  uint64_t graph_epoch = 0;
  InlinedVector<uint64_t> last_seen_epoch(num_transformers, 0);
  InlinedVector<bool> has_run(num_transformers, false);

  for (unsigned step = 0; step < steps_; ++step) {
    if (IsLoadCancellationFlagSet()) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, MODEL_LOAD_CANCELED, "Graph transformation canceled due to user request.");
    }

    LOGS(logger, VERBOSE) << "Graph transformer step " << (step + 1) << " of " << steps_
                          << " for level " << static_cast<int>(level) << " started.";

    bool graph_changed = false;
    for (size_t i = 0; i < num_transformers; ++i) {
      const auto& transformer = transformer_list[i];

      if (step > 0 && transformer->ShouldOnlyApplyOnce()) {
        LOGS(logger, VERBOSE) << "Skipping graph transformer " << transformer->Name()
                              << " on step " << (step + 1) << " because it should only apply once.";
        continue;
      }

      if (has_run[i] && last_seen_epoch[i] == graph_epoch) {
        LOGS(logger, VERBOSE) << "Skipping graph transformer " << transformer->Name()
                              << " on step " << (step + 1)
                              << " because the graph has not changed since it last ran.";
        continue;
      }

      bool modified = false;
      LOGS(logger, VERBOSE) << "Applying graph transformer " << transformer->Name()
                            << " on step " << (step + 1) << ".";
      ORT_RETURN_IF_ERROR(transformer->Apply(graph, modified, logger));
      has_run[i] = true;

      if (modified) {
        ++graph_epoch;
        graph_changed = true;
        _is_graph_modified = true;
        // Do not advance last_seen_epoch[i] to the new graph_epoch: this transformer modified
        // the graph and may have exposed further opportunities for itself on the next pass.
      } else {
        last_seen_epoch[i] = graph_epoch;
      }
    }

    LOGS(logger, VERBOSE) << "Graph transformer step " << (step + 1) << " of " << steps_
                          << " for level " << static_cast<int>(level)
                          << " completed. graph_changed: " << graph_changed << ".";

    if (!graph_changed) {
      LOGS(logger, VERBOSE) << "Stopping graph transformer iteration for level " << static_cast<int>(level)
                            << " after step " << (step + 1) << " because the graph was not modified.";
      break;
    }

    // If every remaining eligible transformer has already observed the latest graph_epoch
    // (e.g., the only modifier in this step has ShouldOnlyApplyOnce() == true and all
    // subsequent transformers saw the resulting graph without modifying it), no further
    // step can make progress.
    if (step + 1 < steps_) {
      bool any_eligible_next_step = false;
      for (size_t i = 0; i < num_transformers; ++i) {
        if (transformer_list[i]->ShouldOnlyApplyOnce()) {
          continue;
        }
        if (!has_run[i] || last_seen_epoch[i] != graph_epoch) {
          any_eligible_next_step = true;
          break;
        }
      }
      if (!any_eligible_next_step) {
        LOGS(logger, VERBOSE) << "Stopping graph transformer iteration for level " << static_cast<int>(level)
                              << " after step " << (step + 1)
                              << " because all remaining transformers have already observed the current graph.";
        break;
      }
    }
  }

  return Status::OK();
}

const bool& GraphTransformerManager::IsGraphModified(void) const {
  return _is_graph_modified;
}

void GraphTransformerManager::ClearGraphModified(void) {
  _is_graph_modified = false;
}

common::Status GraphTransformerManager::Register(std::unique_ptr<GraphTransformer> transformer,
                                                 TransformerLevel level) {
  const auto& name = transformer->Name();
  // Reject a duplicate transformer name at the same level. Keying transformers_info_ by (level, name)
  // makes this an O(1) lookup while preserving the per-level semantics: the same name may still be
  // registered at different levels (e.g. LayerNormFusion at both Level1 and Level2). The original
  // std::find compared the incoming unique_ptr against the stored ones, which could never match (it owns
  // a distinct, not-yet-inserted pointer), so duplicates slipped through and were applied twice per level.
  auto level_scoped_name = std::to_string(static_cast<int>(level)) + ":" + name;
  if (!transformers_info_.emplace(std::move(level_scoped_name), transformer.get()).second) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "This transformer is already registered " + name);
  }

  level_to_transformer_map_[level].push_back(std::move(transformer));
  return Status::OK();
}
}  // namespace onnxruntime
