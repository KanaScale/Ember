// Experiment: describe the exact SGLang JIT launch without executing it.
// The caller supplies the resource-field schema; this sink owns only ABI bytes.
struct EmberLaunchSink {
  uint64_t function = 0;
  cudaLaunchConfig_t config{};
  bool pdl = false;
  std::vector<std::vector<uint8_t>> arguments;
};

inline thread_local EmberLaunchSink* ember_launch_sink = nullptr;

struct ScopedEmberLaunchSink {
  EmberLaunchSink* previous;
  explicit ScopedEmberLaunchSink(EmberLaunchSink& sink) : previous(ember_launch_sink) {
    if (previous) throw std::runtime_error("nested Ember launch description");
    ember_launch_sink = &sink;
  }
  ~ScopedEmberLaunchSink() { ember_launch_sink = previous; }
};
