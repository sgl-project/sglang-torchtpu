// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <thread>
#include <unistd.h>
#ifdef __linux__
#include <sys/mman.h>
#endif

// Checkpoint reader processes have populated the shared file, but each rank
// still needs its own page-table entries before doing random verify gathers.
extern "C" int sglang_engram_populate(const uint8_t* data, size_t bytes) {
  if (bytes == 0) return 0;
  const long page = sysconf(_SC_PAGESIZE);
  if (page <= 0) return EINVAL;
#if defined(__linux__) && defined(MADV_POPULATE_READ)
  const uintptr_t address = reinterpret_cast<uintptr_t>(data);
  const uintptr_t first = address - address % page;
  if (madvise(reinterpret_cast<void*>(first), address - first + bytes,
              MADV_POPULATE_READ) == 0) return 0;
  const int error = errno;
  if (error != EINVAL && error != ENOSYS && error != EOPNOTSUPP) return error;
#endif
  // Older kernels: fault one valid byte in every page, including the last
  // partial page of an unaligned tensor. The table is never modified.
  const volatile uint8_t* src = data;
  for (size_t i = 0; i < bytes; i += page) (void)src[i];
  (void)src[bytes - 1];
  return 0;
}

// tpu-sync host_signal handler ABI. Metadata is owned by HostRowTable.
// Each token has all FP8 heads first, then their scale bytes (word-aligned).
extern "C" int64_t sglang_engram_gather(intptr_t user, const int32_t* ids,
                                       int64_t count, uint8_t* out,
                                       int64_t capacity) {
  const auto* meta = reinterpret_cast<const int64_t*>(user);
  const auto* weights = reinterpret_cast<const uint8_t*>(meta[0]);
  const auto* scales = reinterpret_cast<const uint8_t*>(meta[1]);
  const int64_t rows = meta[2], heads = meta[3], dim = meta[4], blocks = meta[5];
  if (count < 0 || count % heads || capacity < 0) return -1;
  const int64_t tokens = count / heads;
  const int64_t payload = heads * dim;
  const int64_t stride = payload + (heads * blocks + 3) / 4 * 4;
  if (tokens > capacity / stride) return -1;

  // The checkpoint has 256 FP8 bytes and 8 scale bytes per head.
  // Bring random DRAM lines in flight while earlier heads are copied.
  if (dim == 256 && blocks == 8) {
    for (int64_t t = 0; t < tokens; ++t) {
      auto* token = out + t * stride;
      for (int64_t h = 0; h < heads; ++h) {
        const auto index = t * heads + h;
        if (index + 12 < count) {
          const int64_t next = std::clamp(int64_t{ids[index + 12]}, int64_t{0}, rows - 1);
          for (int line = 0; line < 256; line += 64)
            __builtin_prefetch(weights + next * 256 + line, 0, 1);
          __builtin_prefetch(scales + next * 8, 0, 1);
        }
        const int64_t row = ids[index];
        const int64_t src = std::clamp(row, int64_t{0}, rows - 1);
        std::memcpy(token + h * 256, weights + src * 256, 256);
        auto* scale = token + payload + h * 8;
        if (src == row)
          std::memcpy(scale, scales + src * 8, 8);
        else
          std::memset(scale, 255, 8);
      }
    }
    return tokens * stride;
  }

  for (int64_t t = 0; t < tokens; ++t) {
    auto* token = out + t * stride;
    std::memset(token + payload, 255, stride - payload);
    for (int64_t h = 0; h < heads; ++h) {
      const int64_t row = ids[t * heads + h];
      // Match pack_rows: clip payload reads, mask invalid scales with 255.
      const int64_t src = std::clamp(row, int64_t{0}, rows - 1);
      std::memcpy(token + h * dim, weights + src * dim, dim);
      if (src == row)
        std::memcpy(token + payload + h * blocks, scales + row * blocks, blocks);
    }
  }
  return tokens * stride;
}

// Readers gather disjoint token ranges. The last reader releases the response
// only after every range is visible to the device.
struct Endpoint {
  intptr_t table;
  int32_t *ids, *request, *response;
  uint8_t *result;
  int64_t max_ids, result_bytes;
};
struct Worker {
  std::array<Endpoint, 2> channels;
  std::atomic<bool> stop{false}, failed{false};
  static constexpr int kReaders = 12;
  std::array<std::atomic<int>, 2> finished{};
  std::array<std::thread, kReaders> threads;
  explicit Worker(const Endpoint* pair) : channels{pair[0], pair[1]} {
    for (auto& counter : finished) counter.store(0, std::memory_order_relaxed);
    try {
      for (int r = 0; r < kReaders; ++r)
        threads[r] = std::thread([this, r] { run(r); });
    } catch (...) {
      join();
      throw;
    }
  }
  ~Worker() { join(); }
  void join() {
    stop.store(true);
    for (auto& t : threads)
      if (t.joinable()) t.join();
  }
  void run(int reader) {
    // Every target graph posts both requests. XLA can post Layer 14 first.
    // Give the earliest consumer first use of every host reader.
    std::array<int32_t, 2> last{};
    size_t i = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      const auto& c = channels[i];
      const int32_t seq = __atomic_load_n(c.request, __ATOMIC_ACQUIRE);
      if (seq <= 0 || seq == last[i]) {
        std::this_thread::yield();
        continue;
      }
      const auto* meta = reinterpret_cast<const int64_t*>(c.table);
      const int64_t heads = meta[3], dim = meta[4], blocks = meta[5];
      const int64_t stride = heads * dim + (heads * blocks + 3) / 4 * 4;
      const int64_t count = c.ids[0];
      bool ok = count >= 0 && count <= c.max_ids && count % heads == 0 &&
                count / heads <= c.result_bytes / stride;
      if (ok) {
        const int64_t tokens = count / heads;
        const int64_t first = tokens * reader / kReaders;
        const int64_t end = tokens * (reader + 1) / kReaders;
        ok = sglang_engram_gather(c.table, c.ids + 1 + first * heads,
                                 (end - first) * heads, c.result + first * stride,
                                 (end - first) * stride) >= 0;
      }
      if (!ok) failed.store(true);
      if (finished[i].fetch_add(1, std::memory_order_acq_rel) == kReaders - 1) {
        finished[i].store(0, std::memory_order_relaxed);
        __atomic_store_n(c.response, failed.load() ? -seq : seq, __ATOMIC_RELEASE);
      }
      last[i] = seq;
      i = 1 - i;
    }
  }
};
extern "C" void* sglang_engram_start(const Endpoint* channels) {
  try { return new Worker(channels); } catch (...) { return nullptr; }
}
extern "C" bool sglang_engram_failed(Worker* w) { return w->failed.load(); }
extern "C" void sglang_engram_stop(Worker* w) { delete w; }
