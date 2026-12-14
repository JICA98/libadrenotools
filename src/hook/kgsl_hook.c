// SPDX-License-Identifier: BSD-2-Clause
// KGSL ioctl hook for Turnip.
//
// Loaded with RTLD_GLOBAL into the driver's namespace, this library's ioctl() is the one the
// driver binds to. Every call goes to the kernel unchanged except two:
//
// Host memory import. Turnip imports dma-bufs, not host memory, but the KGSL kernel driver can
// map user memory. A dma-buf import whose fd is a memfd named "bachata-host:<ptr>:<size>" (hex)
// becomes a mapping of that user memory. A memfd is no dma-buf, so without this hook the same
// import fails and the caller falls back.
//
// Zero-timeout timestamp waits. Turnip turns a Vulkan wait with timeout 0 (a fence, semaphore or
// timeline poll) into WAITTIMESTAMP_CTXTID with timeout 0, and KGSL can block the caller in that
// call although nothing is to be waited for. The emulator polls its timeline on every submission
// check (Resident Evil Village on Adreno 750, Turnip 26.3 R5: 8.4 FPS, 10.1 with this hook).
// A zero-timeout wait reads the retired timestamp instead, as the patched Turnip builds do.
//
// Diagnostic: BACHATA_KGSL_STATS=1 logs the count and time of each KGSL ioctl every 2 s
// (logcat tag kgsl_hook).

#include <android/log.h>
#include <errno.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define KGSL_IOC_TYPE 0x09

struct hook_kgsl_map_user_mem {
    int fd;
    unsigned long gpuaddr;
    size_t len;
    size_t offset;
    unsigned long hostptr;
    unsigned int memtype;
    unsigned int flags;
};

struct hook_kgsl_gpumem_get_info {
    unsigned long gpuaddr;
    unsigned int id;
    unsigned int flags;
    size_t size;
    size_t mmapsize;
    unsigned long useraddr;
    unsigned long pad[4];
};

struct hook_kgsl_gpuobj_import {
    uint64_t priv;
    uint64_t priv_len;
    uint64_t flags;
    unsigned int type;
    unsigned int id;
};

struct hook_kgsl_device_waittimestamp_ctxtid {
    unsigned int context_id;
    unsigned int timestamp;
    unsigned int timeout;
};

struct hook_kgsl_cmdstream_readtimestamp_ctxtid {
    unsigned int context_id;
    unsigned int type;
    unsigned int timestamp;
};

#define HOOK_IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID                                                \
    _IOW(KGSL_IOC_TYPE, 0x7, struct hook_kgsl_device_waittimestamp_ctxtid)
#define HOOK_IOCTL_KGSL_CMDSTREAM_READTIMESTAMP_CTXTID                                             \
    _IOWR(KGSL_IOC_TYPE, 0x16, struct hook_kgsl_cmdstream_readtimestamp_ctxtid)
#define HOOK_KGSL_TIMESTAMP_RETIRED 2u
#define HOOK_IOCTL_KGSL_MAP_USER_MEM _IOWR(KGSL_IOC_TYPE, 0x15, struct hook_kgsl_map_user_mem)
#define HOOK_IOCTL_KGSL_GPUMEM_GET_INFO _IOWR(KGSL_IOC_TYPE, 0x36, struct hook_kgsl_gpumem_get_info)
#define HOOK_IOCTL_KGSL_GPUOBJ_IMPORT _IOWR(KGSL_IOC_TYPE, 0x48, struct hook_kgsl_gpuobj_import)
#define HOOK_KGSL_USER_MEM_TYPE_ADDR 2u
#define HOOK_KGSL_USER_MEM_TYPE_DMABUF 3u
// KGSL_MEMFLAGS_IOCOHERENT | KGSL_CACHEMODE_WRITEBACK << KGSL_CACHEMODE_SHIFT
#define HOOK_KGSL_IOCOHERENT_WRITEBACK ((1u << 31) | (3u << 26))

static const char kPrefix[] = "/memfd:bachata-host:";

/// The host range a memfd names, or 0 when fd is not such a memfd.
static int host_range(int fd, unsigned long* ptr, size_t* size) {
    char link[64];
    char target[128];
    snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
    const ssize_t n = readlink(link, target, sizeof(target) - 1);
    if (n <= (ssize_t)(sizeof(kPrefix) - 1)) {
        return 0;
    }
    target[n] = '\0';
    if (strncmp(target, kPrefix, sizeof(kPrefix) - 1) != 0) {
        return 0;
    }
    char* end = NULL;
    const unsigned long long p = strtoull(target + sizeof(kPrefix) - 1, &end, 16);
    if (end == NULL || *end != ':') {
        return 0;
    }
    const unsigned long long s = strtoull(end + 1, &end, 16);
    if (p == 0 || s == 0) {
        return 0;
    }
    *ptr = (unsigned long)p;
    *size = (size_t)s;
    return 1;
}

static int import_host(int kgsl_fd, struct hook_kgsl_gpuobj_import* request) {
    if (request->type != HOOK_KGSL_USER_MEM_TYPE_DMABUF || request->priv == 0) {
        return -2;
    }
    const int buf_fd = *(const int*)(uintptr_t)request->priv;
    unsigned long ptr = 0;
    size_t size = 0;
    if (!host_range(buf_fd, &ptr, &size)) {
        return -2;
    }
    struct hook_kgsl_map_user_mem map = {
        .fd = -1,
        .gpuaddr = 0,
        .len = size,
        .offset = 0,
        .hostptr = ptr,
        .memtype = HOOK_KGSL_USER_MEM_TYPE_ADDR,
        .flags = HOOK_KGSL_IOCOHERENT_WRITEBACK,
    };
    if (syscall(SYS_ioctl, kgsl_fd, HOOK_IOCTL_KGSL_MAP_USER_MEM, &map) != 0) {
        return -1;
    }
    struct hook_kgsl_gpumem_get_info info = {.gpuaddr = map.gpuaddr};
    if (syscall(SYS_ioctl, kgsl_fd, HOOK_IOCTL_KGSL_GPUMEM_GET_INFO, &info) != 0) {
        return -1;
    }
    request->id = info.id;
    return 0;
}

/// A zero-timeout wait answered from the retired timestamp; -2 when the call is not one.
static int poll_timestamp(int kgsl_fd, const struct hook_kgsl_device_waittimestamp_ctxtid* wait) {
    if (wait->timeout != 0) {
        return -2;
    }
    struct hook_kgsl_cmdstream_readtimestamp_ctxtid read = {
        .context_id = wait->context_id,
        .type = HOOK_KGSL_TIMESTAMP_RETIRED,
    };
    if (syscall(SYS_ioctl, kgsl_fd, HOOK_IOCTL_KGSL_CMDSTREAM_READTIMESTAMP_CTXTID, &read) != 0) {
        return -2;
    }
    // Timestamps wrap: the wanted one is retired when it is not ahead of the retired one.
    if ((int)(read.timestamp - wait->timestamp) >= 0) {
        return 0;
    }
    // What the kernel returns for a wait that timed out.
    errno = ETIMEDOUT;
    return -1;
}

// Diagnostic: with BACHATA_KGSL_STATS=1 every KGSL ioctl is counted and timed per request
// number, and the totals since the last report are logged (tag kgsl_hook) every two seconds.
static atomic_int stats_state; // 0 unknown, 1 off, 2 on
static _Atomic uint64_t stat_count[256];
static _Atomic uint64_t stat_ns[256];
static _Atomic uint64_t stat_report_ns;
static _Atomic uint64_t stat_alloc_bytes;
static _Atomic uint64_t stat_alloc_max;

struct hook_kgsl_gpumem_alloc_id {
    unsigned int id;
    unsigned int flags;
    size_t size;
    size_t mmapsize;
    unsigned long gpuaddr;
    unsigned long pad[2];
};

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static int stats_enabled(void) {
    int state = atomic_load_explicit(&stats_state, memory_order_relaxed);
    if (state == 0) {
        const char* value = getenv("BACHATA_KGSL_STATS");
        state = value != NULL && value[0] == '1' ? 2 : 1;
        atomic_store_explicit(&stats_state, state, memory_order_relaxed);
    }
    return state == 2;
}

static void stats_add(unsigned int nr, uint64_t ns) {
    atomic_fetch_add_explicit(&stat_count[nr & 0xff], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&stat_ns[nr & 0xff], ns, memory_order_relaxed);
    const uint64_t now = now_ns();
    uint64_t last = atomic_load_explicit(&stat_report_ns, memory_order_relaxed);
    if (last == 0) {
        atomic_compare_exchange_strong(&stat_report_ns, &last, now);
        return;
    }
    if (now - last < 2000000000ull ||
        !atomic_compare_exchange_strong(&stat_report_ns, &last, now)) {
        return;
    }
    char line[640];
    int used = snprintf(
        line, sizeof(line), "KGSL ioctls in %llu ms (alloc %llu KiB, largest %llu KiB):",
        (unsigned long long)((now - last) / 1000000),
        (unsigned long long)(atomic_exchange(&stat_alloc_bytes, 0) >> 10),
        (unsigned long long)(atomic_exchange(&stat_alloc_max, 0) >> 10));
    for (int i = 0; i < 256; ++i) {
        const uint64_t count = atomic_exchange_explicit(&stat_count[i], 0, memory_order_relaxed);
        const uint64_t total = atomic_exchange_explicit(&stat_ns[i], 0, memory_order_relaxed);
        if (count != 0 && used < (int)sizeof(line) - 40) {
            used += snprintf(line + used, sizeof(line) - (size_t)used, " %02x=%llux/%llums", i,
                             (unsigned long long)count, (unsigned long long)(total / 1000000));
        }
    }
    __android_log_write(ANDROID_LOG_INFO, "kgsl_hook", line);
}

static int ioctl_impl(int fd, int request, void* arg);

__attribute__((visibility("default"))) int ioctl(int fd, int request, ...) {
    va_list args;
    va_start(args, request);
    void* const arg = va_arg(args, void*);
    va_end(args);
    if (((unsigned int)request >> 8 & 0xff) != KGSL_IOC_TYPE || !stats_enabled()) {
        return ioctl_impl(fd, request, arg);
    }
    const uint64_t start = now_ns();
    const int result = ioctl_impl(fd, request, arg);
    const int error = errno;
    if (((unsigned int)request & 0xff) == 0x34 && result == 0 && arg != NULL) {
        const uint64_t size = ((const struct hook_kgsl_gpumem_alloc_id*)arg)->size;
        atomic_fetch_add_explicit(&stat_alloc_bytes, size, memory_order_relaxed);
        uint64_t max = atomic_load_explicit(&stat_alloc_max, memory_order_relaxed);
        while (size > max && !atomic_compare_exchange_weak(&stat_alloc_max, &max, size)) {
        }
    }
    stats_add((unsigned int)request & 0xff, now_ns() - start);
    errno = error;
    return result;
}

static int ioctl_impl(int fd, int request, void* arg) {
    if ((unsigned int)request == (unsigned int)HOOK_IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID &&
        arg != NULL) {
        const int result =
            poll_timestamp(fd, (const struct hook_kgsl_device_waittimestamp_ctxtid*)arg);
        if (result != -2) {
            return result;
        }
    }
    if ((unsigned int)request == (unsigned int)HOOK_IOCTL_KGSL_GPUOBJ_IMPORT && arg != NULL) {
        const int result = import_host(fd, (struct hook_kgsl_gpuobj_import*)arg);
        if (result != -2) {
            return result;
        }
    }
    return (int)syscall(SYS_ioctl, fd, request, arg);
}
