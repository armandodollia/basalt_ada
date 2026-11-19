// include/basalt/core/conversation_store.hpp - parked conversations on disk, the tier under the RAM cache.
//
// A conversation leaves the session (a switch to another one, an eviction from the RAM cache, the end of the process)
// as a SavedConversation; the store writes it to its directory and keeps an index of every conversation it may
// restore: the live tokens, the pictures in them and the checkpoint lengths.  A later prompt that starts with one of
// those prefixes reads it back cut at that prefix (the K/V up to it, the running state there, the root checkpoint)
// instead of reading the tokens again - after a restart too, since the index is rebuilt from the files.
//
// A conversation is one file for its tokens, live state and the K/V past its last whole block, plus shared files: one
// per block of K/V cells and one per checkpoint state, each named by its token prefix and its bytes.  The same
// conversation written again a few turns on writes only its new blocks and states; files no conversation refers to
// are removed.  Every name carries the identity it was written under (the model file and every setting
// that changes the state's bytes).  Reads are fail-closed: header, section table and every 1 MiB block of payload carry
// hashes, a shared file must match its name, and any mismatch drops the conversation.  The directory keeps to a byte
// budget, least recently used conversations first.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

/// One K/V layer of a conversation the store writes straight from the session (write_direct): its shape (the
/// ConversationKv fields; its buffers stay empty), the byte count of each of its five buffers (k, v, k_scale, v_scale,
/// pooled) and a reader that copies [offset, offset + n) of buffer `part` to `dst` - from VRAM or the session's host
/// pool, never through a whole host image.  false: the copy failed (the write fails, nothing is indexed).
struct ConversationKvSource {
    ConversationKv shape;
    std::array<uint64_t, 5> bytes{};
    std::function<bool(int part, uint64_t offset, uint8_t* dst, uint64_t n)> read;
    /// optional: [offset, offset + n) of buffer `part` in place when it is contiguous host memory, else null
    std::function<const uint8_t*(int part, uint64_t offset, uint64_t n)> view;
};

/// A conversation written straight from the session (--conversation-cache-disk-direct): what a SavedConversation
/// holds, with the checkpoints and the live state referred to (not copied) and each K/V layer read through its source.
/// The pointers stay valid and their bytes unchanged until write_direct returns.
struct ConversationStream {
    std::array<int64_t, 18> geometry{};
    int64_t layer_lo = 0, layer_hi = 0;
    bool cvec = true;
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    const ConversationCheckpoint* live = nullptr;          ///< the running state at the live end (its state parts)
    std::vector<const ConversationCheckpoint*> checkpoints;
    std::vector<ConversationKvSource> kv;
};

/// Where a streamed read (load_direct) puts a conversation's K/V: `prepare` sees the image first - its tokens,
/// pictures, live state and checkpoints read, each K/V layer's shape with empty buffers - and each layer's five byte
/// counts; false rejects it before any K/V byte is written (`error` says why).  Then `write` takes the bytes, verified
/// block by block, from several threads at once; false marks the read failed.
struct ConversationKvSink {
    std::function<bool(const SavedConversation& image, const std::vector<std::array<uint64_t, 5>>& bytes,
                       std::string& error)> prepare;
    std::function<bool(size_t layer, int part, uint64_t offset, const uint8_t* src, uint64_t n)> write;
};

/// The stored-conversation format, written in every file header; a file of another format is dropped.  Change it
/// whenever the stored bytes of a conversation change: the file layouts, the snapshot layout, the K/V or GDN state
/// layout, a checkpoint state.
inline constexpr uint32_t kConversationFormat = 2;

struct ConversationStoreBuffer;

class ConversationStore {
public:
    /// Cells behind one pooled row of a K/V layer's index (before open).
    void set_row_cells(int64_t cells) { row_cells_ = cells; }
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
    };
    struct Stats {
        size_t files = 0, written = 0, restored = 0, evicted = 0, dropped = 0;
        uint64_t bytes = 0, written_bytes = 0, read_bytes = 0;
        uint64_t whole_bytes = 0;   ///< what the written conversations hold, their shared files counted in full
    };

    ConversationStore();
    ~ConversationStore();
    ConversationStore(const ConversationStore&) = delete;
    ConversationStore& operator=(const ConversationStore&) = delete;

    /// Creates `dir` if needed and indexes the files written under `identity`.  `budget` bytes of files at most (every
    /// identity's files count).  False with `error` when the directory cannot be used.
    bool open(const std::string& dir, uint64_t identity, uint64_t budget, std::string& error);
    bool enabled() const { return open_; }

    /// The longest stored prefix of `prompt` (live tokens or a checkpoint, with the same pictures and control-vector
    /// state), at most prompt.size() - 1 tokens; tokens == 0 when there is none.
    Match best(const int32_t* prompt, size_t n, const std::vector<ConversationImageKey>& images, bool cvec) const;

    /// Bytes `load` allocates for `m` (the RAM admission's figure); without the K/V when `kv` is false (load_direct's).
    uint64_t load_bytes(const Match& m, bool kv = true) const;

    /// Whether `m` is still in the write queue (its image in RAM): load_direct reads only written files.
    bool queued(const Match& m) const;

    /// The image of `m` cut at m.tokens: `out.live` is the state there, `out.kv` the K/V up to it, `out.checkpoints`
    /// the chain's root (its shortest checkpoint) and that state once more when it is a checkpoint.  A file that fails
    /// any check is deleted and false returned with `error`; the file stays otherwise (a later prompt may match it).
    bool load(const Match& m, SavedConversation& out, std::string& error);

    /// The same read with the K/V streamed into `sink` instead of `out.kv`'s buffers (which stay empty; their shapes
    /// are set): at most a few read buffers of RAM besides the states.  `wrote` is set once `sink.prepare` accepted the
    /// image - from then on a failure leaves the sink's destination partly written.  A queued entry is refused.
    bool load_direct(const Match& m, SavedConversation& out, ConversationKvSink& sink, bool& wrote, std::string& error);

    /// Queues `image` for writing; the writer thread owns it from here.  Files it supersedes (the same conversation
    /// a turn back) are dropped.  False when the queue is over its byte cap (nothing queued).
    bool put(SavedConversation&& image, uint64_t queue_cap);

    /// Writes `stream` now, on the caller's thread, through one staging buffer of `chunk` bytes (a multiple of 1 MiB,
    /// at least 1 MiB): the files are the ones put() writes, read back by load() and load_direct() alike.  Files it
    /// supersedes are dropped as with put().  False with `error` when it was not written (nothing is indexed then).
    bool write_direct(ConversationStream&& stream, uint64_t chunk, std::string& error);

    /// Whether an image with these live tokens is stored or queued.
    bool holds(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images, bool cvec) const;

    /// Waits until every queued image is written.
    void flush();

    Stats stats() const;
    uint64_t queued_bytes() const;

private:
    struct Entry;
    struct Job;
    struct PartFile {                        ///< a block or state file: its size and the conversations that use it
        uint64_t bytes = 0;
        int refs = 0;
        int64_t mtime = 0;
    };
    struct Image;
    void writer();
    bool write_job(Job& job, uint64_t& wrote, uint64_t& whole, std::string& error);
    bool write_image(const Image& img, Job& job, uint64_t stage_bytes, uint64_t& wrote, uint64_t& whole,
                     std::string& error);
    std::shared_ptr<Job> index_locked(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                      bool cvec, const std::vector<const ConversationCheckpoint*>& checks, uint64_t bytes);
    void finish_locked(const std::shared_ptr<Job>& job, bool ok, uint64_t wrote, uint64_t whole);
    bool load_impl(const Match& m, SavedConversation& out, ConversationKvSink* sink, bool& wrote, std::string& error);
    void evict_locked();
    void drop_locked(size_t index);
    void release_locked(const std::vector<std::string>& refs);
    void gc_locked(int64_t min_age);         ///< removes unused block and state files at least `min_age` s old

    std::string dir_;
    uint64_t identity_ = 0, budget_ = 0;
    bool open_ = false;
    mutable std::mutex mu_;
    std::mutex write_mu_;                    ///< held through each write: the queue's writer and write_direct
    std::condition_variable cv_, idle_;
    std::vector<std::unique_ptr<Entry>> entries_;
    std::map<std::string, PartFile> parts_;   ///< block and state files of this identity, by name
    std::deque<std::shared_ptr<Job>> queue_;
    uint64_t queue_bytes_ = 0, clock_ = 0;
    bool stop_ = false, busy_ = false;
    Stats stats_;
    std::vector<std::unique_ptr<ConversationStoreBuffer>> read_bufs_;   ///< the loads' aligned read buffers, kept
    std::thread thread_;
    int64_t row_cells_ = 1;
};

/// The 64-bit hash the store's identity and file checks use (XXH64's rounds).
uint64_t conversation_store_hash(const void* data, size_t n, uint64_t seed);
/// `seed` hashed on with a file's size and samples of its bytes: what names the model file in a store's identity.
uint64_t conversation_store_hash_file(const std::string& path, uint64_t seed);

}  // namespace basalt::core
