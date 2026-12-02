#pragma once
#include "ac_ipc_layout.hpp"
#include <atomic>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace ac_win {

inline uint64_t now_qpc_ns() {
    static const double scale = []() {
        LARGE_INTEGER freq{};
        QueryPerformanceFrequency(&freq);
        return (freq.QuadPart > 0) ? (1e9 / static_cast<double>(freq.QuadPart)) : 1.0;
    }();
    LARGE_INTEGER cnt{};
    QueryPerformanceCounter(&cnt);
    return static_cast<uint64_t>(static_cast<double>(cnt.QuadPart) * scale);
}

// Test isolation: when the environment variable AC_AUTONOMY_SHM_NAMESPACE is set (the e2e tests set
// it), every mapping name gets a "_<namespace>" suffix. mock_ac + ac_relay then never touch the
// mappings of a running game, whose CSP Lua app always uses the plain names.
inline std::wstring shm_name(const wchar_t* base) {
    std::wstring name = base;
    wchar_t buf[64] = {};
    const DWORD n = GetEnvironmentVariableW(L"AC_AUTONOMY_SHM_NAMESPACE", buf, 64);
    if (n > 0 && n < 64) {
        std::wstring ns;
        for (DWORD i = 0; i < n; ++i) {
            const wchar_t c = buf[i];
            const bool ok = (c >= L'a' && c <= L'z') || (c >= L'A' && c <= L'Z') || (c >= L'0' && c <= L'9') || c == L'_';
            if (ok) ns.push_back(c);
        }
        if (!ns.empty()) name += L"_" + ns;
    }
    return name;
}

inline uint32_t fnv1a_hash(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) {
        h ^= c;
        h *= 16777619u;
    }
    return h;
}

template <typename T>
class SharedMemory {
public:
    SharedMemory() = default;
    ~SharedMemory() { close(); }
    SharedMemory(const SharedMemory&) = delete;
    SharedMemory& operator=(const SharedMemory&) = delete;

    bool open_or_create(const wchar_t* name, std::string* err = nullptr) {
        close();
        mapping_ = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            nullptr,
            PAGE_READWRITE,
            0,
            static_cast<DWORD>(sizeof(T)),
            name);
        if (!mapping_) {
            if (err) *err = "CreateFileMappingW failed: " + std::to_string(GetLastError());
            return false;
        }
        view_ = static_cast<T*>(MapViewOfFile(mapping_, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(T)));
        if (!view_) {
            if (err) *err = "MapViewOfFile failed: " + std::to_string(GetLastError());
            close();
            return false;
        }
        return true;
    }

    void close() {
        if (view_) {
            UnmapViewOfFile(view_);
            view_ = nullptr;
        }
        if (mapping_) {
            CloseHandle(mapping_);
            mapping_ = nullptr;
        }
    }

    T* get() { return view_; }
    const T* get() const { return view_; }
    bool valid() const { return view_ != nullptr; }

private:
    HANDLE mapping_ = nullptr;
    T* view_ = nullptr;
};

inline bool read_state_seqlock(const ac_ipc::AcStateShm* shm, ac_ipc::AcStateShm& out) {
    if (!shm) return false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        const uint64_t s1 = shm->seq_begin;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (s1 == 0 || (s1 & 1u) != 0) continue;
        std::memcpy(&out, shm, sizeof(ac_ipc::AcStateShm));
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s2 = shm->seq_end;
        const uint64_t s3 = shm->seq_begin;
        if (s1 == s2 && s1 == s3 && out.magic == ac_ipc::kMagicState && out.abi_version == ac_ipc::kAbiVersion) {
            return true;
        }
    }
    return false;
}

inline void write_state_seqlock(ac_ipc::AcStateShm* shm, const ac_ipc::AcStateShm& src, uint64_t& seq) {
    if (!shm) return;
    seq += 1;
    shm->seq_begin = seq;
    std::atomic_thread_fence(std::memory_order_release);
    // Copy everything between seq_begin and seq_end
    constexpr size_t payload_off = sizeof(uint64_t);
    constexpr size_t payload_len = sizeof(ac_ipc::AcStateShm) - 2 * sizeof(uint64_t);
    std::memcpy(
        reinterpret_cast<uint8_t*>(shm) + payload_off,
        reinterpret_cast<const uint8_t*>(&src) + payload_off,
        payload_len);
    std::atomic_thread_fence(std::memory_order_release);
    seq += 1;
    shm->seq_end = seq;
    std::atomic_thread_fence(std::memory_order_release);
    shm->seq_begin = seq;
}

}  // namespace ac_win
