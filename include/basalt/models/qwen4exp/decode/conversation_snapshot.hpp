#pragma once

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"

#include <string>
#include <thread>

namespace basalt::core {

// Caller synchronizes the device before saving, and after restoring all layers.
// include_index is false for the draft layer (its attention has no indexer).
size_t conversation_kv_bytes(const QsaState& state, const ModelGeometry& g, int64_t upto, bool include_index);
// A nonzero unchanged_tokens is valid only for storage retained from an image
// actually restored into this session, bounded by every subsequent rewrite.
// Equal token IDs alone do not establish that its K/V bytes are unchanged.
bool conversation_kv_save(ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                          int64_t upto, bool include_index, std::string& error,
                          int64_t unchanged_tokens = 0, size_t* reused_bytes = nullptr);
bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                                   int64_t upto, bool include_index, size_t& bytes, std::string& error);
// No CUDA calls or destination writes. Used for whole-session prevalidation.
bool conversation_kv_validate(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                              int64_t upto, bool include_index, std::string& error);
bool conversation_kv_restore(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                             int64_t upto, bool include_index, std::string& error);
// The K/V up to `upto` of `from` into `to` (the same layout) without a host copy: what a save of `from` and a
// restore of it into `to` leave there.
bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g, int64_t upto,
                          bool include_index, std::string& error);
// Diagnostic read-back after a synchronized restore. Uses 64 KiB of stack
// workspace, compares authoritative bytes and resident draft-ring pages, and
// fingerprints the authoritative payload only. Never changes model state.
bool conversation_kv_verify(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                            int64_t upto, bool include_index, uint64_t& fingerprint, std::string& error);

// Streaming a K/V layer between the session and the disk tier without a host image of it
// (--conversation-cache-disk-direct).  A source reads the bytes a save of `upto` cells would copy, at the offsets the
// image would hold them; the caller has synchronized the device and leaves the session unchanged while it reads.
bool conversation_kv_stream_source(ConversationKvSource& out, const QsaState& state, const ModelGeometry& g,
                                   int64_t upto, bool include_index, std::string& error);
/// Where a streamed restore of `upto` cells writes: the pools (and their CPU views), the byte counts and the shape an
/// image of them has, the device they belong to.
struct ConversationKvTarget {
    ConversationKv shape;
    std::array<void*, 5> at{};
    std::array<uint8_t*, 5> host{};
    std::array<uint64_t, 5> bytes{};
    int device = 0;
};
bool conversation_kv_stream_target(ConversationKvTarget& out, const QsaState& state, const ModelGeometry& g,
                                   int64_t upto, bool include_index, std::string& error);
/// Bytes [offset, offset + n) of buffer `part` into the target; any thread (it binds the target's device).
bool conversation_kv_stream_write(const ConversationKvTarget& target, int part, uint64_t offset, const uint8_t* src,
                                  uint64_t n);
/// After every byte of a layer is written: its VRAM copies refill from the pools (what a restore ends with).
bool conversation_kv_stream_settle(const QsaState& state, const ModelGeometry& g, int64_t upto, std::string& error);

struct ConversationStateSizes {
    size_t gdn = 0, ple = 0, tail = 0, dead = 0, block_pos = 0;
};
/// Whole-model sizes: `gdn` covers every GDN layer, the indexer sizes are per QSA layer.
bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& sizes, std::string& error);
/// The same for one session's layer carve: `gdn` covers its `gdn_alloc` rows; the per-QSA-layer sizes
/// apply to each owned state [qsa_ord0, qsa_ord0 + qsa_alloc).  Rejects an inconsistent carve.  Checkpoints,
/// snapshots and their validation all use this: a session saves and restores only the state it owns.
bool conversation_session_sizes(const ModelGeometry& g, const SessionState& session, ConversationStateSizes& sizes,
                                std::string& error);
bool conversation_checkpoint_validate(const ConversationCheckpoint& checkpoint, const SessionState& session,
                                      const ModelGeometry& g, std::string& error);
bool conversation_checkpoint_save(ConversationCheckpoint& checkpoint, const SessionState& session,
                                  const ModelGeometry& g, std::string& error);
/// Overwrites the running state of layers [layer_lo, layer_hi) in a whole-model checkpoint with `part`'s, a session
/// that holds those layers (another card's share of a prompt read).  The caller has synchronized `part`'s device.
bool conversation_checkpoint_save_layers(ConversationCheckpoint& checkpoint, const SessionState& part,
                                         const ModelGeometry& g, int64_t layer_lo, int64_t layer_hi, std::string& error);
/// The bytes of one checkpoint of this session's carve: what its host parts add up to, and the size of the device buffer
/// a deferred save snapshots into.
size_t conversation_checkpoint_bytes(const SessionState& session, const ModelGeometry& g);
bool conversation_running_regions(const SessionState& session, const ModelGeometry& g, int64_t positions,
                                  std::vector<DeviceRegion>& regions, std::string& error);
bool conversation_running_resume(SessionState& session, const ModelGeometry& g, int64_t positions,
                                 void* stream, std::string& error);
/// The same save with the host copy off the caller's critical path (basalt/core/checkpoint_transfer.hpp): the checkpoint's
/// bytes are valid only once the deferral has finished.  Without a deferral buffer it is a plain save.
bool conversation_checkpoint_save_deferred(CheckpointDeferral& deferral, ConversationCheckpoint& checkpoint,
                                           const SessionState& session, const ModelGeometry& g, std::string& error);
bool conversation_checkpoint_restore(const ConversationCheckpoint& checkpoint, SessionState& session,
                                     const ModelGeometry& g, std::string& error);

struct ConversationView {
    const std::vector<int32_t>& ids;
    const std::vector<ConversationImageKey>& images;
    const std::vector<ConversationCheckpoint>& checkpoints;
    bool cvec;
};
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& session,
                                 const ModelGeometry& g, const QsaState& draft, size_t& bytes, std::string& error);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& session, const ModelGeometry& g,
                                         const QsaState& draft, size_t& bytes, std::string& error);
// The capture estimate includes retained capacity and transient segment directories;
// only estimate - reuse.bytes() requires additional physical RAM. Capture consumes
// the uniquely owned reusable buffers, including on failure.
// Caller admits the estimate before invoking capture. Allocation failures propagate
// to the RAM policy; the active session is never modified by capture.
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& session, const ModelGeometry& g,
                                const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr);
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& session,
                                    const ModelGeometry& g, const QsaState& draft, std::string& error);
enum class ConversationRestore { restored, invalid, transfer_failed };
// Invalid images are rejected before any CUDA call/write. Transfer failure may
// leave partial state: caller MUST NOT continue inference from that session.
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& session,
                                                   const ModelGeometry& g, const QsaState& draft,
                                                   std::string& error);

// The same with `draft == nullptr`: an image WITHOUT the draft layer's K/V (kv holds the session's own QSA layers
// only).  A layer split's later stages park this way; the draft ring is saved once, with the first stage's image.
// An image is validated and restored with the same kind of call it was saved with (a K/V layer count mismatch is
// rejected as invalid).
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& session, const ModelGeometry& g,
                                 const QsaState* draft, size_t& bytes, std::string& error);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& session, const ModelGeometry& g, const QsaState* draft,
                                         size_t& bytes, std::string& error);
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& session,
                                const ModelGeometry& g, const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr);
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& session,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error);
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& session,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error);

// A whole session's conversation streamed to and from the disk tier (--conversation-cache-disk-direct).
// stream_save: `out` refers to the view's checkpoints and to `live` (the running state, captured here) and reads each
// K/V layer (the draft layer's last when `draft`) from the session in place; the session and the checkpoints must
// stay unchanged until the store has written it.
bool conversation_stream_save(ConversationStream& out, ConversationCheckpoint& live, const ConversationView& view,
                              const SessionState& session, const ModelGeometry& g, const QsaState* draft,
                              std::string& error);
// stream_prepare: whether `image` (states read, K/V shapes only) with these K/V byte counts fits this session, as
// conversation_snapshot_validate decides for a whole image; `targets` gets where each layer goes.  Nothing is written.
bool conversation_stream_prepare(const SavedConversation& image, const std::vector<std::array<uint64_t, 5>>& bytes,
                                 const SessionState& session, const ModelGeometry& g, const QsaState* draft,
                                 std::vector<ConversationKvTarget>& targets, std::string& error);
// stream_finish: once every K/V byte is in: the VRAM copies settle and the running state goes back.
bool conversation_stream_finish(const SavedConversation& image, SessionState& session, const ModelGeometry& g,
                                const QsaState* draft, std::string& error);

} // namespace basalt::core
