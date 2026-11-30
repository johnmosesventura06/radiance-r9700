/* stager.h -- the prefill stager: routed layers' non-resident experts copied onto the card ahead
 * of the layers that read them.
 *
 * ---- why prefill needs it ---------------------------------------------------------------------
 *
 * An expert the slab has no room for lives in the pinned host pool, and a GEMM that routes to it
 * reads it across the link in place (Site::DeviceZeroCopy). That suits decode, which reads a few
 * experts per step from the host. A prefill chunk routes to nearly every expert of every layer, so
 * each layer's whole pooled part (~85 MB per card on Qwen3.8-Flash-Next) crosses the link inside
 * its two GEMMs, on the critical path, while the rest of the layer leaves the link idle. With
 * r4d_selftest --perfmoe, a 2048-token gate_up GEMM takes 1.53 ms with every expert on the card
 * and 4.34 ms with the coldest 13% in host memory.
 *
 * So for large enough steps the stager copies the pooled experts of the layers ahead into a VRAM
 * ring while earlier layers run, publishes the copies for each layer's ops, and publishes the host
 * addresses again once those ops are issued. The bytes are the same, so output is bit-identical.
 *
 * ---- the region --------------------------------------------------------------------------------
 *
 * One region, two layers' share of the experts the budget leaves off the card, at the top of the
 * activation arena (Program::arena_stage_off, sized by vram_budget_resolve). A step smaller than
 * the arena's full plan lends that top to the expert slab, so the region belongs to the stager
 * only in full-plan steps (the ones worth staging for). The scheduler says which, per pass
 * (set_ring).
 *
 * Under --prefill-span the ring has a second place. The full plan is sized for a spanned step,
 * and a step of one interval (a chunk that shares its step, a short prompt) runs at the level of
 * that size (Engine::probe_arena_levels). That level keeps the ring right above its own buffers,
 * so everything over it, the span's extra rows included, is lent to the slab while such steps
 * run, and the step is still staged. A pass whose ring is in the other place than the last one's
 * moves it first (rebase).
 *
 * ---- why a ring, not two buffers ---------------------------------------------------------------
 *
 * Layers leave unequal parts off the card: at depth, with the KV cache's loan taken back, the last
 * third of a Qwen3.8-Flash-Next stack pools about twice the median layer. With two fixed buffers,
 * a light layer's copy finishes early and the engine idles, and a heavy layer's copy delays every
 * layer after it. The ring packs each layer at its own size, so copies run ahead through light
 * layers and heavy ones start early. A layer staged beyond the next one takes at most half the
 * ring, so the next layer always has the room two buffers would give it.
 *
 * ---- order and safety --------------------------------------------------------------------------
 *
 *   the pass's first op     stage the first routed layer the pass issues, and the ones after it
 *                           as far as the pace and the ring allow
 *   a layer's first op      wait on its copies; publish the host addresses of earlier layers
 *                           again; stage further layers into the freed room
 *   a layer's last op       record "free" behind it on the op's stream
 *   the pass's end          the same for anything still staged; and, when the next step continues
 *                           a prompt, stage the first layers of its trunk pass
 *
 * A layer's place in the ring is counted in bytes handed out since bring-up, so a copy finds the
 * places it overwrites from the count alone. Before a copy is issued, the mover's stream waits on
 * the "free" event of every earlier place it laps (recorded behind that place's last reader, in
 * this pass or an earlier one). The layer's ops wait on the copies' event through one stream wait
 * before its first op: copies are published settled (see Mover::stage_units), and only the
 * layer's own ops resolve them.
 *
 * ---- how far ahead -----------------------------------------------------------------------------
 *
 * A layer's copies are released once the compute stream reaches the MoE of the layer kLead before
 * it (an event recorded at that layer's first op), not as soon as the ring has room: copies that
 * land long before use slow the layers they overlap. On Qwen3.8-Flash-Next TP2, unpaced copies
 * cost a 26K-token prompt 0.6% and one layer ahead cost a 160K-token prompt 2.4% (its heavy late
 * layers waited); three ahead covered the late layers at the least cost to short prompts.
 *
 * ---- the next step's first layers --------------------------------------------------------------
 *
 * A step carrying a prompt chunk is issued only after the previous step is read back, so its first
 * layer would otherwise wait for all its own copies. When the next step continues a prompt
 * (set_next_prefill), this pass's end stages the next trunk pass's first layers, paced on this
 * pass's last layers as if the passes were one, and publishes them at once. The next trunk pass
 * adopts them when armed; an unarmed trunk pass publishes their host addresses again in
 * begin_pass, which the run phase calls before updating the weight tables. A draft pass in
 * between reads none of the trunk's layers and leaves them.
 *
 * ---- trunk only --------------------------------------------------------------------------------
 *
 * A draft head's routed layer is not staged. The head runs in its own passes; over a prefill chunk
 * (the history pass) it needs its experts only on a prompt's last chunk, for the few rows that
 * draft, so its pooled experts are read in place as at decode. The head's layer is numbered past
 * the trunk's (RadModelMeta::n_layers) and left out at bring-up; a draft pass is never armed.
 */
#pragma once
#include "../runtime/stager.h"
#include "mover.h"
#include "planner.h"

#include <condition_variable>
#include <cstdio>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <string>
#include <vector>

namespace rad {

/* One routed layer a stager serves: its units and the span of ops that read them. */
struct StagedLayer {
    int32_t              layer = -1;
    std::vector<int32_t> units;
    int32_t              first_op = -1, last_op = -1;
};

class PrefillStager final : public OpStager {
public:
    ~PrefillStager() override;

    /* Binds the routed layers of `plan` and the ops that read them, with `bytes` of device memory
     * at `region` as the ring -- or at `low`, the ring's place under the span's shared level, when
     * there is one (null otherwise). `min_rows` is the smallest pass it arms for. Leaves enabled()
     * false when no routed layer has a pooled unit to stage. */
    int init(const Program& prog, const Plan& plan, Mover* mover, char* region, char* low,
             int64_t bytes, int64_t min_rows);

    /* Per pass, before release: where the ring is for the step -- the region at the full plan,
     * `low` at the span's shared level -- or null when the step's level lends both. */
    void set_ring(char* base) { want_ = base; }
    /* The ring's two places: at the full plan, and at the span's shared level (the same one when
     * there is no such level). */
    char*   ring_full() const { return region_; }
    char*   ring_low() const { return low_; }
    /* Per step, before release: whether the next step continues a prompt in a pass this stager
     * arms for, so this step's trunk pass stages that pass's first layers. */
    void set_next_prefill(bool more) { next_prefill_ = more; }

    bool    enabled() const { return !layers_.empty(); }
    int64_t ring_bytes() const { return ring_; }
    /* The smallest pass, in tokens, the stager arms for; smaller steps read pooled experts in
     * place. The scheduler keeps a held-back prefill chunk at or above it
     * (Scheduler::set_stage_rows). */
    int64_t min_rows() const { return min_rows_; }
    size_t  n_layers() const { return layers_.size(); }
    /* Whether the last trunk pass armed (copied its pooled experts through the ring). A draft
     * pass leaves it unchanged. */
    bool    staged() const { return staged_; }
    static constexpr int32_t lead() { return kLead; }

    bool begin_pass(const RadBatch* b) override;
    int  before_op(rad_op h, RadStream s, bool* resync) override;
    int  after_op(rad_op h, RadStream s) override;
    int  end_pass(RadStream s) override;

private:
    using Layer = StagedLayer;
    std::vector<Layer>   layers_;      /* the routed layers, in first-op order */
    std::vector<int32_t> first_of_;    /* by op: the layer whose first op it is, or -1 */
    std::vector<int32_t> last_of_;     /* by op: the layer whose last op it is, or -1 */

    /* One layer's place in the ring. [beg, end) is in bytes handed out since bring-up; the region
     * offset is beg modulo its size, and a place never straddles the region's end. */
    struct Place {
        int32_t  li = -1;                      /* index into layers_ */
        int64_t  beg = 0, end = 0;
        RadEvent done = nullptr;               /* behind its copies, on the mover stream */
        RadEvent free = nullptr;               /* behind its last reader */
        bool     free_rec = false;
        /* Its last op has been issued at least once and `free` is recorded behind it. A step
         * longer than the MoE block's pass of rows issues a layer's ops once per pass, so the last
         * op can repeat: each repeat moves `free` behind itself, and the copies are published away
         * only at the next layer's first op. */
        bool     read = false;
        bool     retired = false;              /* its units are published at their pool slots */
        std::vector<int32_t> staged;
    };
    /* More places than a two-share ring can hold at the smallest per-layer share; a full table
     * only stops copies running further ahead. */
    static constexpr int kPlaces = 16;
    Place    place_[kPlaces];
    std::deque<int32_t>  ring_order_;  /* places in the ring, oldest first; retired ones stay until lapped */
    std::vector<int32_t> spare_;       /* places not in the ring */

    Mover*   mover_ = nullptr;
    char*    region_ = nullptr;
    char*    low_ = nullptr;           /* the ring's place at the span's shared level, or null */
    char*    base_ = nullptr;          /* where the places in the ring are */
    char*    want_ = nullptr;          /* where this pass wants it (set_ring) */
    bool     rebase_ = false;          /* the pass moves the ring before its first copy */
    RadEvent moved_t_ = nullptr;       /* the move's two waits: behind the mover's stream, */
    RadEvent moved_c_ = nullptr;       /* and behind the compute stream */
    int64_t  ring_ = 0;
    int64_t  head_ = 0;                /* bytes handed out since bring-up */
    int64_t  min_rows_ = 0;

    /* The pace (see the file header): layer k's copies wait on the compute-stream event recorded
     * at the first op of layer k - kLead. A layer within kLead of the pass's first routed layer
     * goes at once. */
    static constexpr int32_t kLead = 3;
    static constexpr int kGates = 64;
    RadEvent gate_[kGates] = {};
    int32_t  gate_li_[kGates] = {};    /* the layer each gate was recorded at this pass, or -1 */
    int32_t  first_li_ = -1;           /* the pass's first routed layer */

    bool     armed_ = false;
    /* armed_ as the last trunk pass's begin_pass set it; end_pass leaves it, since the engine
     * asks after the pass has ended. */
    bool     staged_ = false;
    bool     next_prefill_ = false;
    bool     first_op_ = false;        /* the pass has issued nothing yet */
    int32_t  next_ = 0;                /* the next layer to stage this pass */
    /* The next trunk pass's first layers, staged at this pass's end: layers [0, n_early_). */
    int32_t  n_early_ = 0;

    enum { kStaged, kNone, kLater };
    int  stage_ahead(int32_t cur, bool* resync);
    int  stage_layer(int32_t li, bool now, RadEvent gate, int* got);
    void withdraw_early();
    int  take(int64_t want, bool partial, int32_t* out);
    int  recycle_front();
    int  rebase(RadStream s);
    void retire(Place& p);
};

/* ---- the file stager: routed layers read from the container -------------------------------------
 *
 * A routed unit on the file tier (--weights-disk-tier) has no address of its own, and a grouped
 * GEMM is handed every expert's pointer at issue. So on every pass, decode included, each routed
 * layer's file-tier units are read into one of the mover's two file buffers before the layer's
 * first expert op and published there, then published as null when the next routed layer starts.
 *
 * ---- which experts -------------------------------------------------------------------------------
 *
 * Only the experts the layer's rows route to are read. Their counts are known only once the
 * layer's router has run, so a layer is read at its own trigger, its first expert op: the counts
 * are copied back behind the router on the same stream (one drain of the stream), and a unit
 * counted zero is published at the mover's zero region instead of being read. The read cannot
 * start earlier: counts taken before the router are another layer's, or the last pass's, and a
 * truly routed expert they count zero would be computed from zeros. The card waits for every
 * read either way, so reading at the trigger costs what reading the next layer ahead behind the
 * same drain did.
 *
 * A layer the count source cannot give counts for (the first pass, before any report) is read
 * whole, and since that read needs no counts it goes ahead of time: at the pass's first op for
 * the first routed layer, at a layer's trigger for the next one, into the buffer just
 * released.
 *
 * So is every layer of a pass large enough that its rows route nearly every expert, kWholeRows
 * rows an expert on average by the model's expert count and top-k (whole_rows()). An exact read
 * takes the same bytes there, and each layer costs the card's work plus the drive's, since the
 * card idles behind the drain while the drive reads. A whole read needs no counts, so nothing
 * drains the stream, and the drive reads the next layer while the card computes the one before.
 * At 64 rows an expert, one routed an eighth as often as the average is left out of about one
 * pass in 3000, and read for nothing then. Smaller passes skip enough to pay for the drain: at
 * decode nearly every file-tier expert.
 *
 *   the pass's first op      read the first routed layer the pass issues, if it is read whole
 *   a layer's first op       release the layer before (record its buffer free on the stream,
 *                            publish null), read this layer unless read ahead, wait on its
 *                            copies, and read the next layer ahead if it is read whole -- its
 *                            copies queue behind the free event of the buffer it takes
 *   a repeat of that op      another slice of rows: read what its counts route that the earlier
 *                            slices' did not, and wait on those copies
 *   the pass's end           release whatever is still held
 *
 * A layer is released when the next one starts, not at its own last op: a routed block that slices
 * a large step into passes of `rows` tokens issues its expert ops once per slice, so a release at
 * the last op would leave the next slice reading null. Each slice routes its own rows, which is
 * why a repeat reads again.
 *
 * Every read that issued a copy is waited on, a hot-cache admission's or a pool deposit's as much
 * as a staged unit's: all are published settled, so the wait is the only thing between the GEMM
 * and the slot's previous bytes.
 *
 * The read blocks the issuing thread while the card runs what was issued before it; a reader
 * thread would gain little and add a second writer of the residency table.
 *
 * A layer is read ahead only when the pass will issue it (a bound learned per draft_pass from the
 * last pass of that kind), so a trunk pass does not read the MTP head's layer.
 *
 * ---- which units -------------------------------------------------------------------------------
 *
 * Under a dynamic plan the pool is a cache of the file tier: a deposit may relabel a pooled unit
 * back to the file tier (Mover::stage_file_units). A pooled unit the plan put in the pool is then
 * on the file tier too, so the stager covers every movable routed unit of a class with file-tier
 * units, not only the plan's file-tier ones, and tells the mover so (Mover::cover_file_units); a
 * trigger whose layer has nothing on the file tier skips the read and its drain. Where covering
 * them would interleave two layers' spans, only the plan's file-tier units are covered, and the
 * mover relabels none of the others.
 *
 * ---- predicted next-layer prefetch (RADIANCE_FILE_PREFETCH) -------------------------------------
 *
 * Off by default. A counted (decode-sized) layer's read waits on its own router: the card drains
 * up to it, then idles while the drive reads. With prefetch on, layer L's trigger also predicts
 * which of layer L+1's experts its rows will route, and once L's expert ops are issued -- at the
 * first op after L's last expert op, while the card computes L and L+1's attention -- reads the
 * predicted file-tier experts of L+1 into the other buffer, as a read with those counts (every
 * other unit of L+1 published at the zero region, as a skipped one). L+1's trigger then takes its
 * real counts as before and reads only what they route that the prediction left out (top_up's
 * read), so a hit costs no read on the critical path and a miss costs the read it always did. Which
 * experts are computed never changes: every expert L+1 routes is read before its ops, a predicted
 * one that is not routed is read for nothing, and output is bit-identical to prefetch off.
 *
 * The predictor (FilePrefetch::predictor), each topped up by `margin` experts of L+1 most recently
 * routed and not already predicted:
 *   router  L+1's experts as its own router ranks them on L's router input (rad_route_ahead, the
 *           architecture's router-ahead ops; deepseek41 under RADIANCE_ROUTE_AHEAD=1), copied back
 *           behind L's counts on the same stream before the one drain L's trigger already does;
 *           the top top_k + margin of each row. With no such source, `recent`.
 *   recent  the experts L+1 routed in the last pass that reached it (decode reuses experts from
 *           token to token).
 *   same    L's own routed expert ids taken as L+1's (the plain fallback the task asked for; expert
 *           numbering is per layer, so expect little).
 * The buffer used is the one layer L-1 released at L's trigger, so prefetch costs no VRAM. */
struct FilePrefetch {
    enum Predictor { Router = 0, Recent = 1, Same = 2 };
    bool      on = false;
    Predictor predictor = Router;
    int       margin = 2;
    /* Pool staging: at the same point, the next layer's predicted experts that sit in the pinned
     * host pool are copied into the same buffer and published there, so its GEMMs read them from
     * VRAM instead of across the link; the rest stay zero-copy. Router predictions only (the
     * `router` predictor's source), each row's top top_k + stage_margin. The buffer is the file
     * stager's other one, so it costs no VRAM beyond what the plan already charged for the file
     * tier: the copies take the room the layer's trigger read cannot need -- a counted read takes
     * at most the pass's rows times top_k units -- and a trigger with no counts (a whole read)
     * gives that room back first. */
    bool      stage_pool = false;
    int       stage_margin = 2;
    /* Per-layer gating: a layer whose staged and prefetched units were used less than this share
     * (percent, over at least kGateMin units) is not predicted for, but on every kGateProbe-th
     * pass, which keeps measuring it. 0: every layer. */
    int       min_hit = 30;
    static constexpr int64_t kGateMin = 64, kGateProbe = 32;
    /* Off the issuing thread (RADIANCE_FILE_PREFETCH_ASYNC, default 1): the disk prefetch's
     * preads, relays and copies run on the stager's I/O thread and stream, and the next layer's
     * trigger waits for them; pool staging's copies go on a stream of their own and are dropped
     * (the GEMMs read the pool) when they have not landed by the trigger. 0: both as the issuing
     * thread's work on the mover's stream, as before. */
    bool      async = true;
    /* Asynchronous staging whose copies have not landed by the trigger: dropped (the default;
     * RADIANCE_FILE_STAGE_DROP=1), or waited for (0). */
    bool      drop_late = true;
    /* RADIANCE_FILE_PREFETCH (0/1), RADIANCE_FILE_PREFETCH_MARGIN (default 2),
     * RADIANCE_FILE_PREFETCH_PREDICTOR (router|recent|same), RADIANCE_FILE_STAGE_POOL (0/1),
     * RADIANCE_FILE_STAGE_MARGIN (default 2) and RADIANCE_FILE_PREFETCH_MIN_HIT (default 30). */
    static FilePrefetch from_env();
    bool active() const { return on || stage_pool; }
};

/* What prefetch did, in units (an expert's gate_up and down) and their bytes. `predicted`: units
 * of the next layer predicted while on the file tier; `prefetched`: read ahead (into the buffer,
 * the hot cache or the pool); `hits`: prefetched and then routed; `wasted`: prefetched and not
 * routed. `sync`: counted reads at a layer's trigger, the routed units no prefetch covered (with
 * prefetch off, every routed file-tier unit). */
struct FilePrefetchStats {
    uint64_t predicted = 0, prefetched = 0, prefetched_bytes = 0, hits = 0, hit_bytes = 0;
    uint64_t wasted = 0, wasted_bytes = 0, sync = 0, sync_bytes = 0, layers = 0;
    /* Pool staging: pooled units copied ahead, those then routed (read from VRAM) and not;
     * `pool_left` the routed pooled units that were not staged (still read over the link). */
    uint64_t pool_staged = 0, pool_staged_bytes = 0, pool_hits = 0, pool_wasted = 0;
    uint64_t pool_left = 0, gated = 0;
    /* Pool staging dropped at a trigger because its copies had not landed; and the trigger's
     * host wait for the I/O thread's prefetch (ns). */
    uint64_t pool_dropped = 0, io_wait_ns = 0;
    std::string report() const;
};

class FileStager final : public OpStager {
public:
    ~FileStager() override;

    /* Routing-aware reads: the engine binds a source of a layer's per-expert routing counts
     * (Ctx::route_counts_device). It returns the device pointer of `n_expert` i32 counts that the
     * layer's router rewrites every pass before the layer's first expert op, which is the
     * stager's trigger, or null when it has none (the layer has not reported yet) -- the stager
     * then reads the whole layer. Null `routes` reads whole layers. */
    using RouteCounts = const int32_t* (*)(void* ud, int32_t layer, int64_t* n_expert);
    /* The `router` predictor's source: `layer`'s predicted experts (RouteAheadInfo, written on
     * the compute stream before the PREVIOUS routed layer's trigger), false when it has none. */
    using RoutePredict = bool (*)(void* ud, int32_t layer, RouteAheadInfo* out);

    /* Binds the routed layers with file-tier units and the ops that read them, over the mover's
     * two file buffers. Leaves enabled() false when no routed unit is on the file tier. Refuses a
     * plan whose routed file-tier layers are read by interleaved ops, since a file-tier unit has
     * no other address to fall back on. */
    int init(const Program& prog, const Plan& plan, Mover* mover,
             RouteCounts routes = nullptr, void* routes_ud = nullptr);
    /* Prefetch, after init; `predict` may be null (the `router` predictor falls back). Needs a
     * routing source: without counts every layer is read whole and ahead anyway. */
    void set_prefetch(const FilePrefetch& pf, RoutePredict predict = nullptr, void* ud = nullptr);
    const FilePrefetch&      prefetch() const { return pf_; }
    const FilePrefetchStats& prefetch_stats() const { return pfs_; }

    bool    enabled() const { return !layers_.empty(); }
    size_t  n_layers() const { return layers_.size(); }
    int64_t buffer_bytes() const { return cap_; }
    /* Stream waits on the stager's copies so far, one per read that issued any. Tests read it. */
    int64_t waits() const { return waits_; }
    /* The smallest pass, in tokens, whose layers are read whole and ahead (see "which experts"),
     * or 0 when every pass is read exactly (no routing source, or the model's top-k unknown). */
    int64_t whole_rows() const { return whole_rows_; }
    static constexpr int64_t kWholeRows = 64;

    bool begin_pass(const RadBatch* b) override;
    int  before_op(rad_op h, RadStream s, bool* resync) override;
    int  after_op(rad_op h, RadStream s) override;
    int  end_pass(RadStream s) override;
    /* Early drain (rad_stage_mark): a counted layer's counts (and the next layer's router-ahead
     * ids) are copied back here, behind its routing, with an event; its trigger then waits on
     * that event instead of the whole stream, so the work issued in between (the shared expert)
     * runs while this thread wakes. The same counts, so the same reads. */
    int  mark(int layer, RadStream s) override;

    /* Recorded passes (RADIANCE_FILE_TAPE, on by default; 0 issues every armed pass live). A
     * counted pass -- every routed layer read by its own counts at its trigger -- does its work
     * only at a layer's first op (the trigger), at the op after a layer's last (the prefetch
     * point, with prefetch on), at a layer's last (timing), and at the pass's first op; the reads
     * depend on the counts copied back there and the mover's residency, not on the issue, so the
     * pass may be played from a tape with those hooks as its host steps. A pass that reads a
     * layer whole (whole_rows, or no counts) is issued live. */
    bool tape_ok() const override;
    bool wants(rad_op h) const override;
    bool wants_after(rad_op h) const override;
    void set_tape(bool on) { tape_ = on; }

    /* RADIANCE_FILE_TIMING=N: every N counted passes, log where a counted (decode) pass's time
     * went, per pass: the host's drains and reads at the layers' triggers, and on the card (event
     * timestamps around each layer's expert ops) the gap from the router to the experts, the
     * experts, and the rest, with the routed experts by where they were. Off (0) by default;
     * on, it records three card events a routed layer and reads them back behind the next
     * trigger's drain, which it already waits on. `tag` names the rank in the log. */
    void set_timing(int every, int tag);

private:
    using Layer = StagedLayer;
    int64_t              waits_ = 0;
    bool                 tape_ = true;
    bool                 tape_pass_ = false;   /* begin_pass: this pass may be played */
    std::vector<uint8_t> want_;          /* by op: 1 a trigger, 2 a prefetch point, 4 a last op */
    /* ---- RADIANCE_FILE_TIMING */
    struct Timing {
        int64_t passes = 0, layers = 0, syncs = 0;
        int64_t wall_ns = 0, sync_ns = 0, stage_ns = 0, pass_ns = 0;
        double  gap_ms = 0, moe_ms = 0, other_ms = 0;
        int64_t n_gap = 0, n_other = 0, n_wall = 0;
        int64_t routed[3] = { 0, 0, 0 };   /* card, host memory, file tier (read this pass) */
        MoverStats m0{};
    };
    int                  tm_every_ = 0, tm_tag_ = 0;
    Timing               tm_;
    bool                 tm_pass_ = false;          /* this pass is timed (counted) */
    int64_t              tm_t0_ = 0, tm_last_begin_ = 0;
    std::vector<RadEvent> ev_r_, ev_m_, ev_e_;     /* by layer: router done, experts start, end */
    std::vector<uint8_t> ev_set_;                   /* by layer: bit 1 r, 2 m, 4 e recorded */
    void tm_resolve(int32_t li);                    /* after a drain: layer li-1's card times */
    void tm_report();
    /* RADIANCE_FILE_TIMING_LAYERS=<prefix>: under RADIANCE_FILE_TIMING, one CSV line a counted
     * layer to <prefix>.rank<N>.csv (cross-rank skew: both ranks are threads of one process, so
     * the host steady-clock stamps line the ranks up). By layer: the drain's return, the time in
     * it and in staging, the routed units by place, and once the next drain resolves them, the
     * card's router->experts gap, experts and the rest before the next router. */
    struct LayerRow {
        int64_t drain_end = 0, sync_ns = 0, stage_ns = 0;
        int32_t routed[3] = { 0, 0, 0 };
    };
    std::vector<LayerRow> tl_;
    std::FILE*           tl_f_ = nullptr;
    std::vector<Layer>   layers_;      /* the routed layers the stager covers, in first-op order */
    std::vector<int32_t> first_of_;    /* by op: the layer whose first op it is, or -1 */

    Mover*   mover_ = nullptr;
    char*    buf_[2] = { nullptr, nullptr };
    int64_t  cap_ = 0;
    RouteCounts routes_ = nullptr;     /* routing-aware reads; null reads whole layers */
    void*    routes_ud_ = nullptr;
    int32_t* scratch_ = nullptr;        /* pinned, for the trigger's blocking counts copy */
    int64_t  scratch_n_ = 0;
    /* Per buffer: what its layer's reads staged (nulled at release), skipped (likewise) and read
     * into hot-cache slots (whose publications outlive the buffer -- the slot is their address
     * until heat evicts one). */
    Mover::FileRead rd_[2];
    std::vector<int32_t> again_;        /* a repeat's candidates: the layer's skipped units */
    RadEvent done_[2] = { nullptr, nullptr };   /* behind a buffer's copies, on the mover stream */
    RadEvent free_[2] = { nullptr, nullptr };   /* behind the ops that read a buffer's layer */
    bool     free_rec_[2] = { false, false };
    bool     pending_[2] = { false, false };     /* copies no stream has waited on yet */
    int32_t  holds_[2] = { -1, -1 };             /* the layer a buffer holds, or -1 */
    int32_t  cur_ = -1;                          /* the layer whose ops are being issued */

    bool     armed_ = false;
    bool     first_op_ = false;
    int32_t  pass_kind_ = 0;
    int32_t  last_issued_ = -1;
    std::map<int32_t, int32_t> pass_last_;   /* by draft_pass: the last op such a pass issued */
    int64_t  whole_rows_ = 0;
    bool     whole_ = false;                 /* this pass reads every layer whole (whole_rows) */

    /* ---- prefetch (see "predicted next-layer prefetch") */
    FilePrefetch         pf_;
    FilePrefetchStats    pfs_;
    RoutePredict         predict_ = nullptr;
    void*                predict_ud_ = nullptr;
    const Plan*          plan_ = nullptr;
    int32_t*             pred_scratch_ = nullptr;   /* pinned: predicted ids, same drain */
    static constexpr int64_t kPredCap = 64 * 32;    /* ids it holds: 64 rows of up to 32 */
    bool                 pred_ready_ = false;       /* pred_scratch_ holds the next layer's */
    RouteAheadInfo       pred_{};                    /* ...as its source described them */
    int64_t              pred_rows_ = 0;            /* ...for this many rows */
    int64_t              pass_rows_ = 0, top_k_ = 0;
    /* Router-ahead's hit rate (RADIANCE_FILE_TIMING with a predict source): by layer, routed
     * local experts, and for margins 0, 2, 4 the predicted ones and those routed. */
    std::vector<int64_t> ah_routed_, ah_hit_[3], ah_pred_[3];
    std::vector<uint8_t> ah_set_[3];
    int32_t              ah_for_ = -1;              /* the layer ah_set_ predicts */
    bool measuring() const { return predict_ && tm_every_ > 0; }
    void ah_build(int32_t li);                        /* from pred_scratch_, for layer li */
    void ah_score(int32_t li, const int32_t* ecnt, int32_t n);
    int32_t              pf_next_ = -1;             /* the layer to prefetch, once cur_ is issued */
    /* A whole layer's read ahead, held until the current layer's expert ops are issued (the first
     * op past its last), so the card computes them while this thread reads the next layer; read at
     * its own trigger instead when no op comes between. RADIANCE_FILE_WHOLE_LATE=0 reads it at the
     * current layer's trigger, before its expert ops are issued (the card idles for the read). */
    int32_t              whole_next_ = -1;
    bool                 whole_late_ = true;
    std::vector<int32_t> pf_cnt_;                   /* its predicted counts (1 = predicted) */
    bool                 pf_held_[2] = { false, false };   /* the buffer holds a prefetch */
    std::vector<int32_t> pf_units_[2];              /* ...and the units it read ahead */
    std::vector<int32_t> pf_pool_[2];               /* ...and the pooled units it staged */
    bool                 pf_read_[2] = { false, false };   /* ...with a file read */
    int64_t              pool_off_[2] = { 0, 0 };   /* ...where its pooled copies start */
    /* Recorded on the compute stream at the prefetch point, behind the current layer's expert
     * ops: the read-ahead's copies wait on it, so they cross the link under the next layer's
     * attention rather than beside the current layer's zero-copy reads. */
    RadEvent             mark_[2] = { nullptr, nullptr };
    /* ---- the asynchronous read-ahead (FilePrefetch::async) */
    Mover::FileAsync     fa_[2];
    RadEvent             io_ev_[2] = { nullptr, nullptr };     /* behind fa_[b]'s copies */
    RadEvent             st_ev_[2] = { nullptr, nullptr };     /* behind b's pool staging */
    bool                 io_held_[2] = { false, false };       /* fa_[b] went to the thread */
    bool                 st_held_[2] = { false, false };       /* st_ev_[b] covers copies */
    bool                 st_dropped_[2] = { false, false };    /* ...not waited on yet */
    RadStream            io_stream_ = nullptr, st_stream_ = nullptr;
    int                  dev_ = 0;
    std::thread          io_thr_;
    std::mutex           io_mu_;
    std::condition_variable io_cv_;
    int                  io_job_ = -1;                         /* the buffer queued, or -1 */
    bool                 io_busy_ = false, io_stop_ = false;
    int                  io_rc_[2] = { 0, 0 };
    void io_serve();
    int  io_wait(int b);                     /* waits for buffer b's read-ahead to finish */
    void io_drain();                         /* ...for any */
    int  async_ready(int b, RadStream s, bool* resync);   /* at b's trigger */
    std::vector<uint8_t> pool_cnt_;                 /* pf_next_'s predicted pooled experts */
    /* By covered layer: every routed unit of the layer (a layer's `units` are only the ones the
     * stager reads from the drive), which pool staging picks the pooled ones from. */
    std::vector<std::vector<int32_t>> all_units_;
    std::vector<int64_t> lyr_pred_, lyr_hit_;       /* by layer: units read ahead, those used */
    const int32_t*       last_ecnt_ = nullptr;      /* the counts the last trigger read with */
    int32_t              last_n_ = 0;
    int64_t              pass_no_ = 0;
    std::vector<std::vector<int64_t>> seen_;        /* by layer, by expert: last pass it routed */
    /* Note layer li's real counts in the history, and count the routed file-tier units of
     * `cand` (the read about to happen) as read at the trigger; settle buffer b's prefetch. */
    void note_counts(int32_t li, const int32_t* ecnt, int32_t n, const std::vector<int32_t>& cand);
    void settle(int32_t b, const int32_t* ecnt, int32_t n, bool reached = true);
    bool gated(int32_t li) const;
    int  take_prefetched(int32_t li, RadStream s, bool* resync);
    /* Layer li's predicted counts from layer cur's real ones (`ecnt`), into pf_cnt_. */
    void predict(int32_t li, const int32_t* ecnt, int32_t n);
    int  prefetch_now(RadStream s, bool* resync);
    int64_t unit_bytes(int32_t u) const;

    bool will_issue(int32_t li) const;
    /* Whether layer `li` is read with counts, at its own trigger; otherwise it is read whole,
     * and may be read ahead. */
    bool counted(int32_t li) const;
    /* The counts of the rows about to run, copied back behind the router on `s`, or null. */
    int  counts(int32_t li, RadStream s, const int32_t** ecnt, int32_t* n_expert,
                bool with_pred = false);
    /* The early drain's copy (mark): the layer it is for (-1 none), its count, the event behind
     * its copies, and the router-ahead ids copied with it. */
    RadEvent             early_ev_ = nullptr;
    bool                 early_bad_ = false;
    int32_t              early_li_ = -1, early_n_ = 0;
    bool                 early_pred_ = false, early_tm_ = false;
    RouteAheadInfo       early_ra_{};
    int64_t              early_rows_ = 0;
    uint64_t             early_marks_ = 0, early_used_ = 0;
    int  start(int32_t li, RadStream s, bool* resync);
    int  top_up(int32_t li, RadStream s, bool* resync);
    int  wait(int32_t b, RadStream s);
    int  finish(int32_t b, RadStream s);
};

}  /* namespace rad */
