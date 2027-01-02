// src/platform/block_device_linux.hpp - what a Linux block device is made of, read from sysfs.
#pragma once

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/types.h>
#include <unistd.h>

namespace basalt::platform::detail {

/// Whether every layer of the block device at the sysfs directory `dir` is a physical device or an LVM volume. False for
/// dm-crypt, md, virtual and unknown devices, and for an LVM volume with any of them below it.
inline bool physical_or_lvm(const std::string& dir, int depth = 0) {
    constexpr int kMaxLayers = 8;
    char real[PATH_MAX];
    if (depth >= kMaxLayers || ::realpath(dir.c_str(), real) == nullptr) return false;
    const std::string base = real;
    struct stat st{};
    if (::stat((base + "/md").c_str(), &st) == 0) return false;
    if (::stat((base + "/dm").c_str(), &st) != 0) return base.find("/devices/virtual/") == std::string::npos;

    char uuid[4]{};
    const int fd = ::open((base + "/dm/uuid").c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const ssize_t got = ::read(fd, uuid, sizeof uuid);
    ::close(fd);
    if (got != (ssize_t) sizeof uuid || std::memcmp(uuid, "LVM-", sizeof uuid) != 0) return false;

    // the volume's own UUID does not say what its physical volumes are
    DIR* lower = ::opendir((base + "/slaves").c_str());
    if (lower == nullptr) return false;
    bool any = false, all = true;
    while (const dirent* e = ::readdir(lower)) {
        if (e->d_name[0] == '.') continue;
        any = true;
        if (!physical_or_lvm(base + "/slaves/" + e->d_name, depth + 1)) {
            all = false;
            break;
        }
    }
    ::closedir(lower);
    return any && all;
}

/// Whether a read of a file on `dev` completes with no decryption or other work of a layer below the file system.
inline bool reads_skip_decryption(dev_t dev) {
    char dir[64];
    std::snprintf(dir, sizeof dir, "/sys/dev/block/%u:%u", major(dev), minor(dev));
    return physical_or_lvm(dir);
}

}  // namespace basalt::platform::detail
