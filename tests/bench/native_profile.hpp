#pragma once

// Copied only into the disposable profiling tree by bench_cpp_functions.py.
// Collect integer nanoseconds per thread. No allocation or locks in timed
// calls. The driver reads the files only after all workers have joined.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace sqt_profile {
using counter = unsigned long long;
using clock_type = std::chrono::steady_clock;
constexpr unsigned functions = SQT_PROFILE_COUNT;
constexpr unsigned capacity = 256;
struct Counts {
    counter calls, elapsed_ns, local_ns;
};
struct alignas(64) Worker {
    Counts rows[functions];
};
inline Worker workers[capacity]{};
inline std::atomic<unsigned> used{0};

inline void finish() noexcept {
    const char* dir = std::getenv("SQT_PROFILE_DIR");
    if (!dir || !*dir) return;
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = getpid();
#endif
    char path[4096];
    const auto len = std::snprintf(path, sizeof(path), "%s/%ld.csv", dir,
                                   static_cast<long>(pid));
    if (len < 0 || static_cast<std::size_t>(len) >= sizeof(path)) std::abort();
    // Append in case a process id is reused during a long test suite.
    auto* f = std::fopen(path, "a");
    if (!f) std::abort();
    const auto n = used.load();
    for (unsigned i = 0; i < functions; ++i) {
        Counts total{};
        for (unsigned j = 0; j < n; ++j) {
            const auto& c = workers[j].rows[i];
            total.calls += c.calls;
            total.elapsed_ns += c.elapsed_ns;
            total.local_ns += c.local_ns;
        }
        if (total.calls) std::fprintf(f, "%u,%llu,%llu,%llu\n", i, total.calls,
                                      total.elapsed_ns, total.local_ns);
    }
    if (std::ferror(f) || std::fclose(f)) std::abort();
}

inline Worker* acquire() noexcept {
    const auto id = used.fetch_add(1);
    if (id >= capacity || (id == 0 && std::atexit(finish) != 0)) std::abort();
    return &workers[id];
}

struct Frame;
inline thread_local Worker* worker = nullptr;
inline thread_local Frame* current = nullptr;

struct Frame {
    Frame* parent;
    Counts* counts;
    counter child = 0;
    clock_type::time_point start;

    explicit Frame(unsigned id) noexcept : parent(current) {
        if (!worker) worker = acquire();
        counts = &worker->rows[id];
        current = this;
        start = clock_type::now();
    }
    ~Frame() noexcept {
        const counter dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
            clock_type::now() - start).count();
        current = parent;
        if (parent) parent->child += dt;
        ++counts->calls;
        counts->elapsed_ns += dt;
        counts->local_ns += dt - child;
    }
};
}  // namespace sqt_profile
