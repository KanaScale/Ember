"""Patch a private copy of the qualified attribute-copy Runtime, never the baseline."""
import argparse
import hashlib
from pathlib import Path


EXPECTED = {
    'csrc/binding.cpp': 'ab06f6548915b8251f3fd657500d60e8405d1205745874981db97b41e2a5164d',
    'csrc/CUDAGraphParallel.cpp': 'a9427b99ca49ec944205b94b36268acd072c7d3022ea1647818ec7c961e88b68',
    'include/CUDAGraphInternal.h': '52f130a02a517e16708e057de80a104bf09d80ec8ece4beea06a70552cf4afde',
}


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'expected one patch anchor: {old[:100]}')
    return text.replace(old, new, 1)


def patch(root):
    sources = {}
    for name, sha in EXPECTED.items():
        data = (root/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f'wrong Runtime source identity: {name}')
        sources[name] = data.decode()
    b = sources['csrc/binding.cpp']
    b = once(b, '// SAVE: the words (uint64 bit patterns)', '''// Ember's fixed decode-fusion initialization plan. No model graph capture here.
std::string init_record_end() {
  ::foundry::end_hook_record();
  auto events = ::foundry::save_hook_events_to_json();
  ::foundry::clear_hook_events();
  ::foundry::note_saved_hook_events(events);
  boost::json::object result;
  result["events"] = std::move(events);
  result["end_offset"] = static_cast<uint64_t>(::foundry::get_current_alloc_offset());
  return boost::json::serialize(result);
}
void init_record_replay(const std::string& plan_json) {
  auto plan = boost::json::parse(plan_json).as_object();
  if (::foundry::get_current_alloc_offset() != plan.at("start_offset").to_number<uint64_t>())
    throw std::runtime_error("RestoreInitPlan start allocation offset mismatch");
  ::foundry::replay_hook_events_from_json(plan.at("events").as_object());
  if (::foundry::get_current_alloc_offset() != plan.at("end_offset").to_number<uint64_t>())
    throw std::runtime_error("RestoreInitPlan allocation trajectory mismatch");
}
// SAVE: the words (uint64 bit patterns)''')
    b = once(b, '  m.def("native_record_abort() -> ()");', '''  m.def("native_record_abort() -> ()");
  m.def("init_record_end() -> str");
  m.def("init_record_replay(str plan_json) -> ()");''')
    b = once(b, '  m.impl("native_record_abort", TORCH_BOX(&native_record_abort));', '''  m.impl("native_record_abort", TORCH_BOX(&native_record_abort));
  m.impl("init_record_end", TORCH_BOX(&init_record_end));
  m.impl("init_record_replay", TORCH_BOX(&init_record_replay));''')
    b = once(b, 'pending.build_complete_.wait();', 'pending.build_complete_.get();')
    h = sources['include/CUDAGraphInternal.h']
    h = once(h, 'struct PendingGraphLoads {', '''// Each completion has one winning value/error publisher, including failure cleanup.
struct GraphBuildCompletion {
  std::promise<void> promise;
  std::shared_future<void> ready = promise.get_future().share();
  std::atomic<bool> completed{false};
  void finish(std::exception_ptr error = nullptr) {
    if (completed.exchange(true)) return;
    if (error) promise.set_exception(error); else promise.set_value();
  }
};
struct PendingGraphLoads {''')
    h = once(h, '  std::shared_future<void> build_complete_;', '''  std::shared_future<void> build_complete_;
  std::vector<std::shared_ptr<GraphBuildCompletion>> graph_complete_;''')
    c = sources['csrc/CUDAGraphParallel.cpp']
    c = once(c, '  // Copy json_paths for the JSON template builds in Phase 2', '''  const char* per_graph = std::getenv("FOUNDRY_PER_GRAPH_READY");
  if (per_graph && per_graph[0] == '1') {
    for (size_t i = 0; i < num_graphs; ++i)
      pending->graph_complete_.push_back(std::make_shared<GraphBuildCompletion>());
  }

  // Copy json_paths for the JSON template builds in Phase 2''')
    c = once(c, 'build_seconds = pending->build_seconds_, t_start]() mutable {',
             'graph_complete = pending->graph_complete_,\n                         build_seconds = pending->build_seconds_, t_start]() mutable {')
    c = once(c, '    try {\n      FOUNDRY_CU_CHECK(cuCtxSetCurrent(main_ctx));', '''    auto ready = [&graph_complete](size_t index) {
      if (!graph_complete.empty()) graph_complete[index]->finish();
    };
    try {
      FOUNDRY_CU_CHECK(cuCtxSetCurrent(main_ctx));''')
    c = once(c, '      std::vector<double> prep_ms(num, 0.0);', '''      // Ember saves buckets in service priority order (smallest first).
      // Keep template-before-member dependencies and the existing group locks.
      if (!graph_complete.empty()) std::sort(tmpl_order.begin(), tmpl_order.end());

      std::vector<double> prep_ms(num, 0.0);''')
    # The template/member exec is independent after instantiate returns. Preserve
    # the existing builder-graph ownership and group rewrite ordering.
    if c.count('            set_free(tmpl_idx);') != 2:
        raise ValueError('template completion anchors changed')
    c = c.replace('            set_free(tmpl_idx);', '            ready(tmpl_idx);\n            set_free(tmpl_idx);')
    c = once(c, '          member->bind_shared_exec();\n          continue;',
             '          member->bind_shared_exec();\n          ready(i);\n          continue;')
    c = once(c, '''        submit([member, g, &set_free]() {
          member->instantiate_member_exec();
          set_free(g);''', '''        submit([member, g, i, &ready, &set_free]() {
          member->instantiate_member_exec();
          ready(i);
          set_free(g);''')
    c = once(c, '''    } catch (...) {
      build_promise->set_exception(std::current_exception());
    }
  });''', '''    } catch (...) {
      auto error = std::current_exception();
      for (auto& completion : graph_complete) completion->finish(error);
      build_promise->set_exception(error);
    }
  });''')
    # Check index before accessing its future. Bulk finish retains the global
    # future wait; incremental finish only waits for this actual graph.
    c = once(c, '''  if (pending->build_complete_.valid()) {
    pending->build_complete_.get();
  }

  if (index >= pending->entries.size())''', '''  if (index >= pending->entries.size())''')
    c = once(c, '  auto& entry = pending->entries[index];', '''  if (!pending->graph_complete_.empty())
    pending->graph_complete_[index]->ready.get();
  else if (pending->build_complete_.valid())
    pending->build_complete_.get();

  auto& entry = pending->entries[index];''')
    for name, data in [('csrc/binding.cpp', b), ('include/CUDAGraphInternal.h', h),
                       ('csrc/CUDAGraphParallel.cpp', c)]:
        (root/name).write_text(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    patch(parser.parse_args().root)
