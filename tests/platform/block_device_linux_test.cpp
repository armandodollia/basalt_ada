// tests/platform/block_device_linux_test.cpp - which block devices count as physical or plain LVM, on a made sysfs tree.
#include "block_device_linux.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using basalt::platform::detail::physical_or_lvm;

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    std::printf("block_device %-52s -> %s\n", what, ok ? "ok" : "FAILED");
    failures += !ok;
}

struct Sysfs {
    fs::path root;
    Sysfs() {
        std::string name = (fs::temp_directory_path() / "basalt-sysfs-XXXXXX").string();
        if (::mkdtemp(name.data()) != nullptr) root = name;
    }
    ~Sysfs() {
        std::error_code ec;
        if (!root.empty()) fs::remove_all(root, ec);
    }

    fs::path physical(const std::string& name) const {
        const fs::path dir = root / "devices/pci0000:00/nvme" / name;
        fs::create_directories(dir);
        return dir;
    }
    fs::path virt(const std::string& name) const {
        const fs::path dir = root / "devices/virtual/block" / name;
        fs::create_directories(dir);
        return dir;
    }
    fs::path md(const std::string& name, const std::vector<fs::path>& lower) const {
        const fs::path dir = virt(name);
        fs::create_directories(dir / "md");
        stack(dir, lower);
        return dir;
    }
    fs::path dm(const std::string& name, const std::string& uuid, const std::vector<fs::path>& lower) const {
        const fs::path dir = virt(name);
        fs::create_directories(dir / "dm");
        std::ofstream(dir / "dm/uuid") << uuid << '\n';
        stack(dir, lower);
        return dir;
    }
    static void stack(const fs::path& dir, const std::vector<fs::path>& lower) {
        fs::create_directories(dir / "slaves");
        for (const fs::path& l : lower) fs::create_directory_symlink(l, dir / "slaves" / l.filename());
    }
};
}  // namespace

int main() {
    Sysfs s;
    if (s.root.empty()) {
        std::printf("block_device: cannot make a temporary directory\n");
        return 1;
    }
    const fs::path disk = s.physical("nvme0n1p1"), disk2 = s.physical("nvme1n1p1");
    const fs::path crypt = s.dm("dm-0", "CRYPT-LUKS2-0", {disk});
    const fs::path raid = s.md("md0", {disk, disk2});
    const fs::path loop = s.virt("loop0");
    const fs::path plain = s.dm("dm-1", "LVM-a", {disk, disk2});

    check(physical_or_lvm(disk), "a physical partition");
    check(physical_or_lvm(plain), "LVM on two physical partitions");
    check(physical_or_lvm(s.dm("dm-2", "LVM-b", {plain})), "LVM on LVM");
    check(!physical_or_lvm(crypt), "dm-crypt is refused");
    check(!physical_or_lvm(s.dm("dm-3", "LVM-c", {crypt})), "LVM on dm-crypt is refused");
    check(!physical_or_lvm(s.dm("dm-4", "LVM-d", {disk, crypt})), "LVM with one of two volumes encrypted is refused");
    check(!physical_or_lvm(s.dm("dm-5", "LVM-e", {s.dm("dm-6", "LVM-f", {crypt})})), "LVM on LVM on dm-crypt is refused");
    check(!physical_or_lvm(s.dm("dm-7", "CRYPT-LUKS2-1", {plain})), "dm-crypt on LVM is refused");
    check(!physical_or_lvm(raid), "md is refused");
    check(!physical_or_lvm(s.dm("dm-8", "LVM-g", {raid})), "LVM on md is refused");
    check(!physical_or_lvm(loop), "a virtual device is refused");
    check(!physical_or_lvm(s.dm("dm-9", "LVM-h", {loop})), "LVM on a virtual device is refused");
    check(!physical_or_lvm(s.dm("dm-10", "mpath-0", {disk})), "another device-mapper target is refused");
    check(!physical_or_lvm(s.dm("dm-11", "LVM-i", {})), "LVM with no lower device is refused");
    check(!physical_or_lvm(s.root / "devices/virtual/block/missing"), "a missing device is refused");

    const fs::path cycle = s.dm("dm-12", "LVM-j", {});
    fs::create_directory_symlink(cycle, cycle / "slaves/dm-12");
    check(!physical_or_lvm(cycle), "a device below itself ends and is refused");
    return failures ? 1 : 0;
}
