#pragma once
// Seqlock helpers for the two independent sections of Local\AC_Autonomy_SimCmd.
// Host side writes the request section / reads the ack section; the producer (Lua app or mock_ac)
// does the opposite. Each helper copies only its own section, so the two writers never touch each
// other's bytes.

#include "ac_ipc_layout.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ac_win {

namespace detail {
constexpr size_t kReqPayloadBegin = offsetof(ac_ipc::AcSimCmdShm, req_seq_begin) + sizeof(uint64_t);
constexpr size_t kReqPayloadEnd = offsetof(ac_ipc::AcSimCmdShm, req_seq_end);
constexpr size_t kAckPayloadBegin = offsetof(ac_ipc::AcSimCmdShm, ack_seq_begin) + sizeof(uint64_t);
constexpr size_t kAckPayloadEnd = offsetof(ac_ipc::AcSimCmdShm, ack_seq_end);
}  // namespace detail

// Host: publish a request (fills magic/abi). `src` request fields are copied; ack fields ignored.
inline void write_simcmd_request(ac_ipc::AcSimCmdShm* shm, const ac_ipc::AcSimCmdShm& src, uint64_t& seq) {
    if (!shm) return;
    ac_ipc::AcSimCmdShm tmp = src;
    tmp.req_magic = ac_ipc::kMagicSimCmdRequest;
    tmp.req_abi_version = ac_ipc::kSimCmdAbiVersion;
    seq += 1;
    shm->req_seq_begin = seq;
    std::atomic_thread_fence(std::memory_order_release);
    std::memcpy(reinterpret_cast<uint8_t*>(shm) + detail::kReqPayloadBegin,
                reinterpret_cast<const uint8_t*>(&tmp) + detail::kReqPayloadBegin,
                detail::kReqPayloadEnd - detail::kReqPayloadBegin);
    std::atomic_thread_fence(std::memory_order_release);
    seq += 1;
    shm->req_seq_end = seq;
    std::atomic_thread_fence(std::memory_order_release);
    shm->req_seq_begin = seq;
}

// Producer: consistent snapshot of the request section into out (request fields only).
inline bool read_simcmd_request(const ac_ipc::AcSimCmdShm* shm, ac_ipc::AcSimCmdShm& out) {
    if (!shm) return false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        const uint64_t s1 = shm->req_seq_begin;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (s1 == 0 || (s1 & 1u) != 0) continue;
        std::memcpy(reinterpret_cast<uint8_t*>(&out) + detail::kReqPayloadBegin,
                    reinterpret_cast<const uint8_t*>(shm) + detail::kReqPayloadBegin,
                    detail::kReqPayloadEnd - detail::kReqPayloadBegin);
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s2 = shm->req_seq_end;
        const uint64_t s3 = shm->req_seq_begin;
        if (s1 == s2 && s1 == s3) {
            return out.req_magic == ac_ipc::kMagicSimCmdRequest && out.req_abi_version == ac_ipc::kSimCmdAbiVersion;
        }
    }
    return false;
}

// Producer: publish the ack section (fills magic/abi). `src` ack fields are copied.
inline void write_simcmd_ack(ac_ipc::AcSimCmdShm* shm, const ac_ipc::AcSimCmdShm& src, uint64_t& seq) {
    if (!shm) return;
    ac_ipc::AcSimCmdShm tmp = src;
    tmp.ack_magic = ac_ipc::kMagicSimCmdAck;
    tmp.ack_abi_version = ac_ipc::kSimCmdAbiVersion;
    seq += 1;
    shm->ack_seq_begin = seq;
    std::atomic_thread_fence(std::memory_order_release);
    std::memcpy(reinterpret_cast<uint8_t*>(shm) + detail::kAckPayloadBegin,
                reinterpret_cast<const uint8_t*>(&tmp) + detail::kAckPayloadBegin,
                detail::kAckPayloadEnd - detail::kAckPayloadBegin);
    std::atomic_thread_fence(std::memory_order_release);
    seq += 1;
    shm->ack_seq_end = seq;
    std::atomic_thread_fence(std::memory_order_release);
    shm->ack_seq_begin = seq;
}

// Host: consistent snapshot of the ack section into out (ack fields only). Returns false while the
// producer has never written it (magic 0) or a write is in progress.
inline bool read_simcmd_ack(const ac_ipc::AcSimCmdShm* shm, ac_ipc::AcSimCmdShm& out, uint64_t* seq_out = nullptr) {
    if (!shm) return false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        const uint64_t s1 = shm->ack_seq_begin;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (s1 == 0 || (s1 & 1u) != 0) continue;
        std::memcpy(reinterpret_cast<uint8_t*>(&out) + detail::kAckPayloadBegin,
                    reinterpret_cast<const uint8_t*>(shm) + detail::kAckPayloadBegin,
                    detail::kAckPayloadEnd - detail::kAckPayloadBegin);
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s2 = shm->ack_seq_end;
        const uint64_t s3 = shm->ack_seq_begin;
        if (s1 == s2 && s1 == s3) {
            if (seq_out) *seq_out = s1;
            return out.ack_magic == ac_ipc::kMagicSimCmdAck && out.ack_abi_version == ac_ipc::kSimCmdAbiVersion;
        }
    }
    return false;
}

// Host: publish the request extension (fills magic/abi). Written BEFORE the request it belongs to.
inline void write_simcmd_ext(ac_ipc::AcSimCmdExtShm* shm, const ac_ipc::AcSimCmdExtShm& src, uint64_t& seq) {
    if (!shm) return;
    ac_ipc::AcSimCmdExtShm tmp = src;
    tmp.magic = ac_ipc::kMagicSimCmdExt;
    tmp.abi_version = ac_ipc::kSimCmdExtAbiVersion;
    constexpr size_t b = offsetof(ac_ipc::AcSimCmdExtShm, seq_begin) + sizeof(uint64_t);
    constexpr size_t e = offsetof(ac_ipc::AcSimCmdExtShm, seq_end);
    seq += 1;
    shm->seq_begin = seq;
    std::atomic_thread_fence(std::memory_order_release);
    std::memcpy(reinterpret_cast<uint8_t*>(shm) + b, reinterpret_cast<const uint8_t*>(&tmp) + b, e - b);
    std::atomic_thread_fence(std::memory_order_release);
    seq += 1;
    shm->seq_end = seq;
    std::atomic_thread_fence(std::memory_order_release);
    shm->seq_begin = seq;
}

// Producer: the extension of request command_id, if a consistent block for exactly that id is there.
inline bool read_simcmd_ext(const ac_ipc::AcSimCmdExtShm* shm, uint64_t command_id, ac_ipc::AcSimCmdExtShm& out) {
    if (!shm) return false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        const uint64_t s1 = shm->seq_begin;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (s1 == 0 || (s1 & 1u) != 0) continue;
        std::memcpy(&out, shm, sizeof(out));
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s2 = shm->seq_end;
        const uint64_t s3 = shm->seq_begin;
        if (s1 == s2 && s1 == s3) {
            return out.magic == ac_ipc::kMagicSimCmdExt && out.abi_version == ac_ipc::kSimCmdExtAbiVersion &&
                   out.command_id == command_id;
        }
    }
    return false;
}

}  // namespace ac_win
