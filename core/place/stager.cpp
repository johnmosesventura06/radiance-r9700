/* stager.cpp -- see stager.h. */
#include "place/stager.h"

#include <algorithm>
#include <pthread.h>
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace rad {

namespace {

/* The units `take` accepts, grouped by layer, in first-op order. Sets `*clash` to the first layer
 * whose span starts inside the one before it, or 0 when no spans interleave. */
template <class Take>
std::vector<StagedLayer> routed_layers(const Plan& plan, Take take, size_t* clash) {
    std::map<int32_t, StagedLayer> by_layer;
    for (size_t u = 0; u < plan.units.size(); ++u) {
        const MoveUnit& mu = plan.units[u];
        if (mu.layer < 0 || mu.first_use_op < 0 || mu.last_use_op < 0 || !take(mu)) continue;
        StagedLayer& L = by_layer[mu.layer];
        L.layer = mu.layer;
        L.units.push_back((int32_t)u);
        L.first_op = L.first_op < 0 ? mu.first_use_op : std::min(L.first_op, mu.first_use_op);
        L.last_op = std::max(L.last_op, mu.last_use_op);
    }
    std::vector<StagedLayer> out;
    for (auto& kv : by_layer) out.push_back(std::move(kv.second));
    std::sort(out.begin(), out.end(),
              [](const StagedLayer& a, const StagedLayer& b) { return a.first_op < b.first_op; });
    *clash = 0;
    for (size_t i = 1; i < out.size() && *clash == 0; ++i)
        if (out[i].first_op <= out[i - 1].last_op) *clash = i;
    return out;
}

}  /* namespace */

PrefillStager::~PrefillStager() {
    for (Place& p : place_) {
        if (p.done) rad_event_destroy(p.done);
        if (p.free) rad_event_destroy(p.free);
    }
    for (RadEvent& g : gate_)
        if (g) rad_event_destroy(g);
    if (moved_t_) rad_event_destroy(moved_t_);
    if (moved_c_) rad_event_destroy(moved_c_);
}

int PrefillStager::init(const Program& prog, const Plan& plan, Mover* mover, char* region,
                        char* low, int64_t bytes, int64_t min_rows) {
    layers_.clear();
    if (!mover || !region || bytes <= 0) return RAD_OK;

    /* A routed layer is its expert units; its op span is their declared uses. The first op must
     * find the copies; after the last (once the block's last pass of rows issued it) nothing reads
     * them. A draft head's layer, numbered past the trunk's, is excluded (see stager.h). */
    const int32_t trunk = prog.drafter.kind != RAD_DRAFT_NONE && prog.meta.n_layers > 0
                              ? (int32_t)prog.meta.n_layers : INT32_MAX;
    size_t c = 0;
    layers_ = routed_layers(
        plan, [&](const MoveUnit& mu) { return mu.expert >= 0 && mu.layer < trunk; }, &c);
    /* Two layers' spans must not overlap: a layer's copies are given back at the next layer's
     * first op, which must be past every op that reads them. */
    if (c > 0) {
        RAD_WARN("prefill staging: routed layers %d and %d are read by interleaved ops (%d..%d "
                 "and %d..%d); staging is off", layers_[c - 1].layer, layers_[c].layer,
                 layers_[c - 1].first_op, layers_[c - 1].last_op, layers_[c].first_op,
                 layers_[c].last_op);
        layers_.clear();
        return RAD_OK;
    }
    if (layers_.empty()) return RAD_OK;

    first_of_.assign(prog.ops.size(), -1);
    last_of_.assign(prog.ops.size(), -1);
    for (size_t i = 0; i < layers_.size(); ++i) {
        if ((size_t)layers_[i].first_op < first_of_.size()) first_of_[(size_t)layers_[i].first_op] = (int32_t)i;
        if ((size_t)layers_[i].last_op < last_of_.size()) last_of_[(size_t)layers_[i].last_op] = (int32_t)i;
    }

    mover_ = mover;
    region_ = region;
    low_ = low ? low : region;
    base_ = region;
    want_ = nullptr;
    rebase_ = false;
    ring_ = bytes / 2 / RAD_ALIGN_UNIT * RAD_ALIGN_UNIT * 2;
    head_ = 0;
    min_rows_ = min_rows;
    n_early_ = 0;
    ring_order_.clear();
    spare_.clear();
    for (int i = kPlaces - 1; i >= 0; --i) {
        Place& p = place_[i];
        if (rad_event_create_local(&p.done) < 0 || rad_event_create_local(&p.free) < 0) {
            layers_.clear();
            return RAD_E_DEVICE;
        }
        spare_.push_back(i);
    }
    for (int i = 0; i < kGates; ++i) {
        if (rad_event_create_local(&gate_[i]) < 0) {
            layers_.clear();
            return RAD_E_DEVICE;
        }
        gate_li_[i] = -1;
    }
    /* The move's two waits, only where the ring has a second place to move to (rebase). */
    if (low_ != region_ &&
        ((!moved_t_ && rad_event_create_local(&moved_t_) < 0) ||
         (!moved_c_ && rad_event_create_local(&moved_c_) < 0))) {
        layers_.clear();
        return RAD_E_DEVICE;
    }
    /* An empty list makes the backend open the card's DMA queue now, at bring-up, rather than in
     * the first long prompt's first step. */
    return rad_memcpy_list_async(nullptr, 0, 0, mover_->transfer_stream());
}

/* Arms only for a trunk pass whose level has a ring and with at least min_rows tokens (see
 * stager.h). Layers the previous pass staged early are kept if it arms with the ring where they
 * are, and withdrawn if not. */
bool PrefillStager::begin_pass(const RadBatch* b) {
    if (!b || b->draft_pass != 0) return false;
    armed_ = want_ != nullptr && enabled() && b->n_tok >= min_rows_;
    staged_ = armed_;
    if (!armed_) {
        withdraw_early();
        return false;
    }
    if (want_ != base_) {
        withdraw_early();
        rebase_ = true;
    }
    first_op_ = true;
    next_ = 0;
    first_li_ = -1;
    for (int32_t& g : gate_li_) g = -1;
    return true;
}

/* Withdraw the early layers' copies. Nothing has read them, so there is no `free` to record. */
void PrefillStager::withdraw_early() {
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (!p.retired) retire(p);
    }
    n_early_ = 0;
}

/* The host half of giving a place back: its units are published at their pool slots again, for
 * the next residency sync. The device half is `free`, which the copy that laps the place waits
 * on. */
void PrefillStager::retire(Place& p) {
    mover_->unstage_units(p.staged);
    p.staged.clear();
    p.retired = true;
}

/* The oldest place leaves the ring; the mover's stream waits on its last reader, so later copies
 * into it are ordered behind that read. */
int PrefillStager::recycle_front() {
    const int32_t i = ring_order_.front();
    Place& p = place_[i];
    if (p.free_rec) RAD_TRY(rad_event_wait(mover_->transfer_stream(), p.free));
    p.li = -1;
    p.free_rec = p.read = p.retired = false;
    ring_order_.pop_front();
    spare_.push_back(i);
    return RAD_OK;
}

/* Moves the ring (see stager.h) at the first op of a pass whose ring is not where the last armed
 * pass left it. Nothing in it is published any more (begin_pass withdrew it), so it starts over,
 * empty, at its new place. Either place is the other level's buffers, hence two waits: the compute
 * stream does not reach the new step before the copies still going into the old place land, and
 * the first copy into the new place waits for the compute work already queued, which used it. */
int PrefillStager::rebase(RadStream s) {
    rebase_ = false;
    const RadStream t = mover_->transfer_stream();
    RAD_TRY(rad_event_record(moved_t_, t));
    RAD_TRY(rad_event_wait(s, moved_t_));
    RAD_TRY(rad_event_record(moved_c_, s));
    RAD_TRY(rad_event_wait(t, moved_c_));
    while (!ring_order_.empty()) RAD_TRY(recycle_front());
    head_ = 0;
    base_ = want_;
    return RAD_OK;
}

/* A place of `want` bytes at the head of the ring or, with `partial`, all the room the head can
 * reach when `want` does not fit. The head may only overwrite retired places: it stays within one
 * ring of the oldest place still published. *out is -1 when nothing fits. */
int PrefillStager::take(int64_t want, bool partial, int32_t* out) {
    *out = -1;
    int64_t limit = head_ + ring_;
    for (int32_t i : ring_order_)
        if (!place_[i].retired) { limit = place_[i].beg + ring_; break; }
    int64_t len = std::min(want, limit - head_);
    if (len < want && !partial) return RAD_OK;
    if (len < RAD_ALIGN_UNIT) return RAD_OK;
    const int64_t end = head_ + len;
    /* Every place the new one laps leaves the ring first; then, if the table is full, the oldest
     * retired ones (their waits are on reads long finished). */
    while (!ring_order_.empty() && place_[ring_order_.front()].beg + ring_ < end)
        RAD_TRY(recycle_front());
    while (spare_.empty() && !ring_order_.empty() && place_[ring_order_.front()].retired)
        RAD_TRY(recycle_front());
    if (spare_.empty()) return RAD_OK;
    const int32_t i = spare_.back();
    spare_.pop_back();
    Place& p = place_[i];
    p.beg = head_;
    p.end = end;
    *out = i;
    return RAD_OK;
}

/* Stage one layer into the ring, behind `gate` when not null. The layer the run reaches next
 * (`now`) takes whatever room there is up to its need; any other goes only whole and within half
 * the ring, so the next layer always has at least half the ring. *got is kStaged, kNone when
 * nothing of the layer is pooled, or kLater when the ring has no room yet. */
int PrefillStager::stage_layer(int32_t li, bool now, RadEvent gate, int* got) {
    *got = kLater;
    const Layer& L = layers_[(size_t)li];
    int64_t unit = 0;
    const int64_t need = mover_->stage_need(L.units, &unit);
    if (need <= 0) { *got = kNone; return RAD_OK; }
    if (!now && need > ring_ / 2) return RAD_OK;
    /* A place that wraps past the region's end is two stretches, and the first may end with less
     * room than a unit, so it asks for one unit extra. */
    const int64_t want = head_ % ring_ + need > ring_ ? need + unit : need;
    int32_t i = -1;
    RAD_TRY(take(want, now, &i));
    if (i < 0) return RAD_OK;
    Place& p = place_[i];
    p.li = li;
    if (gate) RAD_TRY(rad_event_wait(mover_->transfer_stream(), gate));
    /* A wrapping place continues at the region's start. */
    const int64_t off = p.beg % ring_, len = p.end - p.beg;
    Mover::StageSpan sp[2] = { { base_ + off, std::min(len, ring_ - off) },
                               { base_, len - std::min(len, ring_ - off) } };
    RAD_TRY(mover_->stage_units(L.units, sp, sp[1].cap > 0 ? 2 : 1, nullptr, p.done, &p.staged));
    if (p.staged.empty()) {
        p.li = -1;
        spare_.push_back(i);
        *got = kNone;
        return RAD_OK;
    }
    head_ = p.end;
    ring_order_.push_back(i);
    *got = kStaged;
    return RAD_OK;
}

/* Stage the layers after `cur` as far as the pace and the ring allow. A layer with nothing pooled
 * is skipped; one without room yet, or whose pace layer the run has not reached, stops the walk
 * until a later op. */
int PrefillStager::stage_ahead(int32_t cur, bool* resync) {
    while ((size_t)next_ < layers_.size()) {
        const int32_t g = next_ - kLead;
        RadEvent gate = nullptr;
        if (g >= first_li_) {
            if (gate_li_[g % kGates] != g) break;
            gate = gate_[g % kGates];
        }
        int got = kLater;
        RAD_TRY(stage_layer(next_, next_ <= cur + 1, gate, &got));
        if (got == kLater) break;
        *resync = *resync || got == kStaged;
        ++next_;
    }
    return RAD_OK;
}

int PrefillStager::before_op(rad_op h, RadStream s, bool* resync) {
    *resync = false;

    /* At the pass's first op of any kind, stage its first routed layer and the ones after it as
     * far as the pace and ring allow. Layers the previous pass staged early are adopted here. */
    if (first_op_) {
        first_op_ = false;
        if (rebase_) RAD_TRY(rebase(s));
        const auto it = std::lower_bound(layers_.begin(), layers_.end(), (int32_t)h,
                                         [](const Layer& L, int32_t op) { return L.first_op < op; });
        if (it != layers_.end()) {
            next_ = (int32_t)(it - layers_.begin());
            first_li_ = next_;
            if (n_early_ > 0 && next_ != 0) {
                withdraw_early();
                *resync = true;
            }
            next_ = std::max(next_, n_early_);
            n_early_ = 0;
            RAD_TRY(stage_ahead(first_li_ - 1, resync));
        }
    }

    if ((size_t)h >= first_of_.size()) return RAD_OK;
    const int32_t li = first_of_[(size_t)h];
    if (li < 0) return RAD_OK;
    /* The run's arrival at this layer paces the copies kLead layers on. */
    RAD_TRY(rad_event_record(gate_[li % kGates], s));
    gate_li_[li % kGates] = li;
    /* This layer's copies were published when issued; this one wait orders its ops behind them. */
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (!p.retired && p.li == li) RAD_TRY(rad_event_wait(s, p.done));
    }
    /* Earlier layers are done: every pass of rows issued their last op and recorded `free`, and
     * layers do not interleave. They are retired here, not at their last op, which may repeat for
     * another pass of rows. */
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (!p.retired && p.li < li && p.read) retire(p);
    }
    /* Stage further ahead into the freed room. */
    if (next_ <= li) next_ = li + 1;
    const bool was = *resync;
    RAD_TRY(stage_ahead(li, resync));
    *resync = *resync || was;
    return RAD_OK;
}

/* A layer's last op: record `free` behind it so a lapping copy can start as early as possible.
 * The op may repeat for another pass of rows, moving `free` again, which is why the copies are
 * retired only when the next layer starts. */
int PrefillStager::after_op(rad_op h, RadStream s) {
    if ((size_t)h >= last_of_.size()) return RAD_OK;
    const int32_t li = last_of_[(size_t)h];
    if (li < 0) return RAD_OK;
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (p.retired || p.li != li) continue;
        RAD_TRY(rad_event_record(p.free, s));
        p.free_rec = true;
        p.read = true;
    }
    return RAD_OK;
}

/* Retire everything this pass staged. Then, when the next step continues a prompt, stage its
 * trunk pass's first layers, layer k paced on this pass's layer n - kLead + k, as if the two
 * passes were one. */
int PrefillStager::end_pass(RadStream s) {
    if (!armed_) return RAD_OK;
    armed_ = false;
    int rc = RAD_OK;
    for (int32_t i : ring_order_) {
        Place& p = place_[i];
        if (p.retired) continue;
        const int r = rad_event_record(p.free, s);
        if (r < 0 && rc >= 0) rc = r;
        p.free_rec = r >= 0 || p.free_rec;
        retire(p);
    }
    if (rc < 0 || !next_prefill_) return rc;
    const int32_t n = (int32_t)layers_.size();
    for (int32_t k = 0; k < kLead && k < n; ++k) {
        const int32_t g = n - kLead + k;
        if (g < first_li_ || gate_li_[g % kGates] != g) break;
        int got = kLater;
        RAD_TRY(stage_layer(k, /*now=*/false, gate_[g % kGates], &got));
        if (got == kLater) break;
        n_early_ = k + 1;
    }
    return RAD_OK;
}

/* ================================================================== the file stager */
FilePrefetch FilePrefetch::from_env() {
    FilePrefetch p;
    if (const char* v = std::getenv("RADIANCE_FILE_PREFETCH")) p.on = std::atoi(v) != 0;
    if (const char* v = std::getenv("RADIANCE_FILE_PREFETCH_MARGIN"))
        p.margin = std::max(0, std::atoi(v));
    if (const char* v = std::getenv("RADIANCE_FILE_STAGE_POOL")) p.stage_pool = std::atoi(v) != 0;
    if (const char* v = std::getenv("RADIANCE_FILE_PREFETCH_ASYNC")) p.async = std::atoi(v) != 0;
    if (const char* v = std::getenv("RADIANCE_FILE_STAGE_DROP")) p.drop_late = std::atoi(v) != 0;
    if (const char* v = std::getenv("RADIANCE_FILE_STAGE_MARGIN"))
        p.stage_margin = std::max(0, std::atoi(v));
    if (const char* v = std::getenv("RADIANCE_FILE_PREFETCH_MIN_HIT"))
        p.min_hit = std::max(0, std::atoi(v));
    if (const char* v = std::getenv("RADIANCE_FILE_PREFETCH_PREDICTOR")) {
        if (!std::strcmp(v, "recent")) p.predictor = Recent;
        else if (!std::strcmp(v, "same")) p.predictor = Same;
        else p.predictor = Router;
    }
    return p;
}

std::string FilePrefetchStats::report() const {
    const double gib = 1.0 / (1024.0 * 1024.0 * 1024.0);
    return fmt("file prefetch: %llu layers predicted (%llu gated off), %llu units predicted on the "
               "file tier, %llu prefetched (%.2f GiB): %llu hits (%.2f GiB), %llu wasted (%.2f "
               "GiB); %llu units (%.2f GiB) still read at a layer's trigger; pool staging: %llu "
               "units staged (%.2f GiB), %llu used, %llu not (%llu dropped late), %llu routed "
               "pooled units left zero-copy; %.2f s waited on the I/O thread",
               (unsigned long long)layers, (unsigned long long)gated, (unsigned long long)predicted,
               (unsigned long long)prefetched, (double)prefetched_bytes * gib,
               (unsigned long long)hits, (double)hit_bytes * gib, (unsigned long long)wasted,
               (double)wasted_bytes * gib, (unsigned long long)sync, (double)sync_bytes * gib,
               (unsigned long long)pool_staged, (double)pool_staged_bytes * gib,
               (unsigned long long)pool_hits, (unsigned long long)pool_wasted,
               (unsigned long long)pool_dropped, (unsigned long long)pool_left,
               (double)io_wait_ns * 1e-9);
}

FileStager::~FileStager() {
    for (int b = 0; b < 2; ++b) {
        if (done_[b]) rad_event_destroy(done_[b]);
        if (free_[b]) rad_event_destroy(free_[b]);
    }
    if (early_ev_) rad_event_destroy(early_ev_);
    if (scratch_) rad_dev_free(scratch_, RAD_MEM_HOST_PINNED);
    if (pred_scratch_) rad_dev_free(pred_scratch_, RAD_MEM_HOST_PINNED);
    if (io_thr_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            io_stop_ = true;
        }
        io_cv_.notify_all();
        io_thr_.join();
    }
    if (io_stream_) { rad_stream_sync(io_stream_); rad_stream_destroy(io_stream_); }
    if (st_stream_) { rad_stream_sync(st_stream_); rad_stream_destroy(st_stream_); }
    for (RadEvent e : io_ev_) if (e) rad_event_destroy(e);
    for (RadEvent e : st_ev_) if (e) rad_event_destroy(e);
    for (RadEvent e : mark_) if (e) rad_event_destroy(e);
    for (auto* v : { &ev_r_, &ev_m_, &ev_e_ })
        for (RadEvent e : *v) if (e) rad_event_destroy(e);
    if (tl_f_) std::fclose(tl_f_);
}

namespace {
int64_t tm_now() {
    return (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  /* namespace */

void FileStager::set_timing(int every, int tag) {
    tm_every_ = every > 0 && enabled() && routes_ ? every : 0;
    tm_tag_ = tag;
    if (!tm_every_) return;
    const size_t n = layers_.size();
    for (auto* v : { &ev_r_, &ev_m_, &ev_e_ }) {
        v->assign(n, nullptr);
        for (RadEvent& e : *v)
            if (rad_event_create_local(&e) < 0) { tm_every_ = 0; return; }
    }
    ev_set_.assign(n, 0);
    tm_ = Timing{};
    tm_.m0 = mover_->stats();
    if (const char* pre = std::getenv("RADIANCE_FILE_TIMING_LAYERS"); pre && *pre && !tl_f_) {
        char path[1024];
        std::snprintf(path, sizeof path, "%s.rank%d.csv", pre, tag);
        tl_f_ = std::fopen(path, "w");
        if (tl_f_) {
            std::fprintf(tl_f_, "pass,layer,drain_end_ns,sync_us,stage_us,units_card,units_host,"
                                "units_file,gap_us,experts_us,rest_us\n");
            RAD_INFO("file timing [rank %d]: a line a counted layer to %s", tag, path);
        } else {
            RAD_WARN("RADIANCE_FILE_TIMING_LAYERS: %s cannot be opened", path);
        }
    }
    tl_.assign(n, LayerRow{});
}

/* Layer li's router has been drained (its counts copy synced), so every event recorded before it
 * has completed: layer li-1's three, and li's own router mark. */
void FileStager::tm_resolve(int32_t li) {
    if (li <= 0 || (size_t)li > ev_set_.size()) return;
    const int32_t p = li - 1;
    if ((ev_set_[(size_t)p] & 7) == 7) {
        float g = 0, x = 0, o = 0;
        bool gx = false, ok_o = false;
        if (rad_event_elapsed_ms(ev_r_[(size_t)p], ev_m_[(size_t)p], &g) == RAD_OK &&
            rad_event_elapsed_ms(ev_m_[(size_t)p], ev_e_[(size_t)p], &x) == RAD_OK) {
            tm_.gap_ms += g;
            tm_.moe_ms += x;
            ++tm_.n_gap;
            gx = true;
        }
        if ((ev_set_[(size_t)li] & 1) &&
            rad_event_elapsed_ms(ev_e_[(size_t)p], ev_r_[(size_t)li], &o) == RAD_OK) {
            tm_.other_ms += o;
            ++tm_.n_other;
            ok_o = true;
        }
        if (tl_f_ && gx && (size_t)p < tl_.size()) {
            const LayerRow& L = tl_[(size_t)p];
            std::fprintf(tl_f_, "%llu,%d,%lld,%.1f,%.1f,%d,%d,%d,%.1f,%.1f,%.1f\n",
                         (unsigned long long)pass_no_, (int)p, (long long)L.drain_end,
                         L.sync_ns * 1e-3, L.stage_ns * 1e-3, L.routed[0], L.routed[1], L.routed[2],
                         g * 1e3, x * 1e3, ok_o ? o * 1e3 : -1.0);
        }
    }
    ev_set_[(size_t)p] = 0;
}

void FileStager::tm_report() {
    const Timing& t = tm_;
    if (t.passes <= 0) return;
    const MoverStats m = mover_->stats();
    const double P = (double)t.passes, ms = 1e-6;
    const double n_layer = (double)t.layers / P;
    const double per_gap = t.n_gap ? (double)t.n_gap / P : 1.0;
    RAD_INFO("file timing [rank %d] over %lld counted passes, per pass: wall %.2f ms (host in "
             "the pass %.2f); host: %.1f triggers, drains %.2f ms (%lld), reads %.2f ms [preads "
             "%.2f, relay %.2f, relay wait %.2f, %.1f MB, %.2f units]; card: router->experts gap "
             "%.2f ms, experts %.2f ms, rest %.2f ms (over %.1f layers); routed units on the card "
             "%.1f, in host memory %.1f, read from the file tier %.1f",
             tm_tag_, (long long)t.passes, t.n_wall ? t.wall_ns * ms / (double)t.n_wall : 0.0,
             t.pass_ns * ms / P, n_layer,
             t.sync_ns * ms / P, (long long)t.syncs, t.stage_ns * ms / P,
             (double)(m.ssd_read_ns - t.m0.ssd_read_ns) * ms / P,
             (double)(m.ssd_relay_ns - t.m0.ssd_relay_ns) * ms / P,
             (double)(m.ssd_relay_wait_ns - t.m0.ssd_relay_wait_ns) * ms / P,
             (double)(m.ssd_bytes - t.m0.ssd_bytes) * 1e-6 / P,
             (double)(m.ssd_units - t.m0.ssd_units) / P, t.gap_ms / P, t.moe_ms / P,
             t.n_other ? t.other_ms / P : 0.0, per_gap, (double)t.routed[0] / P,
             (double)t.routed[1] / P, (double)t.routed[2] / P);
    if (predict_) {
        int64_t routed = 0, hit[3] = {}, pred[3] = {};
        std::string per;
        for (size_t l = 0; l < ah_routed_.size(); ++l) {
            routed += ah_routed_[l];
            for (int k = 0; k < 3; ++k) { hit[k] += ah_hit_[k][l]; pred[k] += ah_pred_[k][l]; }
            per += ah_routed_[l] ? fmt(" %.0f", 100.0 * (double)ah_hit_[0][l] / (double)ah_routed_[l])
                                 : std::string(" -");
        }
        auto pc = [](int64_t a, int64_t b) { return b ? 100.0 * (double)a / (double)b : 0.0; };
        RAD_INFO("router-ahead [rank %d]: of %lld routed local experts, predicted at top_k %.1f%% "
                 "(precision %.1f%%), top_k+2 %.1f%% (%.1f%%), top_k+4 %.1f%% (%.1f%%); by layer "
                 "(top_k, %%):%s", tm_tag_, (long long)routed, pc(hit[0], routed),
                 pc(hit[0], pred[0]), pc(hit[1], routed), pc(hit[1], pred[1]), pc(hit[2], routed),
                 pc(hit[2], pred[2]), per.c_str());
        std::fill(ah_routed_.begin(), ah_routed_.end(), 0);
        for (int k = 0; k < 3; ++k) {
            std::fill(ah_hit_[k].begin(), ah_hit_[k].end(), 0);
            std::fill(ah_pred_[k].begin(), ah_pred_[k].end(), 0);
        }
    }
    tm_ = Timing{};
    tm_.m0 = m;
    if (tl_f_) std::fflush(tl_f_);
}

bool FileStager::tape_ok() const { return armed_ && tape_pass_; }

bool FileStager::wants(rad_op h) const {
    if (first_op_) return true;
    if ((size_t)h >= want_.size()) return false;
    return (want_[(size_t)h] & 1) || ((want_[(size_t)h] & 2) && pf_.active());
}

bool FileStager::wants_after(rad_op h) const {
    return tm_every_ && (size_t)h < want_.size() && (want_[(size_t)h] & 4);
}

int FileStager::after_op(rad_op h, RadStream s) {
    if (tm_pass_ && cur_ >= 0 && (int32_t)h == layers_[(size_t)cur_].last_op) {
        RAD_TRY(rad_event_record(ev_e_[(size_t)cur_], s));
        ev_set_[(size_t)cur_] |= 4;
    }
    return RAD_OK;
}

void FileStager::set_prefetch(const FilePrefetch& pf, RoutePredict predict, void* ud) {
    pf_ = pf;
    predict_ = predict;
    predict_ud_ = ud;
    if (pf_.active() && (!routes_ || layers_.empty() || scratch_n_ <= 0))
        pf_.on = pf_.stage_pool = false;
    if (predict_ && (!routes_ || layers_.empty() || scratch_n_ <= 0)) predict_ = nullptr;
    if (predict_ && !pred_scratch_) {
        pred_scratch_ = (int32_t*)rad_dev_alloc((size_t)kPredCap * sizeof(int32_t),
                                                RAD_MEM_HOST_PINNED);
        if (!pred_scratch_) predict_ = nullptr;
    }
    const size_t nl = layers_.size();
    ah_routed_.assign(nl, 0);
    for (int m = 0; m < 3; ++m) {
        ah_hit_[m].assign(nl, 0);
        ah_pred_[m].assign(nl, 0);
        ah_set_[m].assign((size_t)std::max<int64_t>(scratch_n_, 0), 0);
    }
    seen_.assign(pf_.active() ? layers_.size() : 0, std::vector<int64_t>((size_t)scratch_n_, 0));
    lyr_pred_.assign(layers_.size(), 0);
    lyr_hit_.assign(layers_.size(), 0);
    /* The asynchronous read-ahead's streams, events and thread, made on this (the rank's)
     * thread; the I/O thread selects the same card. */
    if (pf_.active() && pf_.async && !io_stream_) {
        dev_ = dev_current();
        bool ok = rad_stream_create(&io_stream_, 0) >= 0 && rad_stream_create(&st_stream_, 0) >= 0;
        for (int b = 0; ok && b < 2; ++b)
            ok = rad_event_create_local(&io_ev_[b]) >= 0 &&
                 rad_event_create_as(&st_ev_[b], RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT) >= 0;
        if (!ok) {
            RAD_WARN("file stager: no streams for the asynchronous read-ahead; it runs on the "
                     "issuing thread");
            pf_.async = false;
        } else {
            io_thr_ = std::thread([this] { io_serve(); });
        }
    }
    if (!pf_.active()) pf_.async = false;
}

void FileStager::io_serve() {
    pthread_setname_np(pthread_self(), "rad-fileio");
    (void)rad_dev_set(dev_);
    std::unique_lock<std::mutex> lk(io_mu_);
    for (;;) {
        io_cv_.wait(lk, [&] { return io_stop_ || io_job_ >= 0; });
        if (io_stop_) return;
        const int b = io_job_;
        io_job_ = -1;
        io_busy_ = true;
        lk.unlock();
        const int rc = mover_->run_file_async(fa_[b], io_stream_);
        lk.lock();
        io_rc_[b] = rc;
        io_busy_ = false;
        io_cv_.notify_all();
    }
}

int FileStager::io_wait(int b) {
    if (!io_held_[b]) return RAD_OK;
    const int64_t t0 = tm_now();
    std::unique_lock<std::mutex> lk(io_mu_);
    io_cv_.wait(lk, [&] { return io_job_ != b && !io_busy_; });
    pfs_.io_wait_ns += (uint64_t)(tm_now() - t0);
    io_held_[b] = false;
    const int rc = io_rc_[b];
    io_rc_[b] = 0;
    return rc;
}

void FileStager::io_drain() {
    for (int b = 0; b < 2; ++b) (void)io_wait(b);
}

/* Buffer b's trigger, its read-ahead asynchronous: the I/O thread's copies (waited for here, and
 * behind io_ev_ on the compute stream), and the pool staging's -- waited on if they have landed,
 * dropped (the units read from the pool) if not, so a late copy never holds up the layer. */
int FileStager::async_ready(int b, RadStream s, bool* resync) {
    if (io_held_[b]) {
        RAD_TRY(io_wait(b));
        RAD_TRY(rad_event_wait(s, io_ev_[b]));
    }
    if (st_held_[b]) {
        st_held_[b] = false;
        if (!pf_.drop_late || rad_event_query(st_ev_[b]) == 1) {
            RAD_TRY(rad_event_wait(s, st_ev_[b]));
        } else {
            mover_->unstage_units(pf_pool_[b]);
            pfs_.pool_dropped += (uint64_t)pf_pool_[b].size();
            pf_pool_[b].clear();
            st_dropped_[b] = true;
            *resync = true;
        }
    }
    return RAD_OK;
}

int64_t FileStager::unit_bytes(int32_t u) const {
    return plan_ && u >= 0 && (size_t)u < plan_->units.size() ? plan_->units[(size_t)u].bytes : 0;
}

void FileStager::note_counts(int32_t li, const int32_t* ecnt, int32_t n,
                             const std::vector<int32_t>& cand) {
    if (!ecnt) return;
    /* The routed file-tier units this read takes at the trigger: what prefetch has left. */
    for (int32_t u : cand) {
        const int32_t e = plan_->units[(size_t)u].expert;
        if (e >= 0 && e < n && ecnt[e] != 0 && mover_->on_file_tier(u)) {
            ++pfs_.sync;
            pfs_.sync_bytes += (uint64_t)unit_bytes(u);
        }
    }
    if (!pf_.on || (size_t)li >= seen_.size()) return;
    std::vector<int64_t>& seen = seen_[(size_t)li];
    for (int32_t e = 0; e < n && (size_t)e < seen.size(); ++e)
        if (ecnt[e] != 0) seen[(size_t)e] = pass_no_;
}

void FileStager::settle(int32_t b, const int32_t* ecnt, int32_t n, bool reached) {
    if (!pf_held_[b]) return;
    pf_held_[b] = false;
    const int32_t li = holds_[b];
    int64_t used_n = 0, all_n = 0;
    for (int32_t u : pf_units_[b]) {
        const int32_t e = plan_->units[(size_t)u].expert;
        /* No counts at the trigger reads the layer whole, so all of it was used. */
        const bool used = reached && (!ecnt || (e >= 0 && e < n && ecnt[e] != 0));
        if (used) { ++pfs_.hits; pfs_.hit_bytes += (uint64_t)unit_bytes(u); }
        else      { ++pfs_.wasted; pfs_.wasted_bytes += (uint64_t)unit_bytes(u); }
        ++all_n;
        used_n += used;
    }
    for (int32_t u : pf_pool_[b]) {
        const int32_t e = plan_->units[(size_t)u].expert;
        const bool used = reached && (!ecnt || (e >= 0 && e < n && ecnt[e] != 0));
        if (used) ++pfs_.pool_hits;
        else      ++pfs_.pool_wasted;
        ++all_n;
        used_n += used;
    }
    if (reached && li >= 0 && (size_t)li < lyr_pred_.size()) {
        lyr_pred_[(size_t)li] += all_n;
        lyr_hit_[(size_t)li] += used_n;
    }
    pf_units_[b].clear();
}

/* The per-layer gate (FilePrefetch::min_hit), counted over the layer's last kGateMin * 4 units
 * read ahead (the counts halve past that, so an old record fades). */
bool FileStager::gated(int32_t li) const {
    if (pf_.min_hit <= 0 || (size_t)li >= lyr_pred_.size()) return false;
    const int64_t pr = lyr_pred_[(size_t)li], hi = lyr_hit_[(size_t)li];
    if (pr < FilePrefetch::kGateMin) return false;
    if (pass_no_ % FilePrefetch::kGateProbe == 0) return false;   /* keep measuring it */
    return hi * 100 < (int64_t)pf_.min_hit * pr;
}

void FileStager::predict(int32_t li, const int32_t* ecnt, int32_t n) {
    pf_next_ = -1;
    const int32_t ne = (int32_t)scratch_n_;
    pf_cnt_.assign((size_t)ne, 0);
    pool_cnt_.assign((size_t)ne, 0);
    if ((size_t)li < lyr_pred_.size() && lyr_pred_[(size_t)li] > FilePrefetch::kGateMin * 4) {
        lyr_pred_[(size_t)li] /= 2;
        lyr_hit_[(size_t)li] /= 2;
    }
    if (gated(li)) { ++pfs_.gated; return; }
    /* Pool staging: the router's ranking only. */
    int64_t on_pool = 0;
    if (pf_.stage_pool && pred_ready_) {
        const int64_t kk = std::min<int64_t>(pred_.k, top_k_ + std::max(pf_.stage_margin, 0));
        for (int64_t r = 0; r < pred_rows_; ++r)
            for (int64_t j = 0; j < kk; ++j) {
                const int64_t e = (int64_t)pred_scratch_[r * pred_.k + j] - pred_.base;
                if (e >= 0 && e < ne && e < pred_.n_local) pool_cnt_[(size_t)e] = 1;
            }
        for (int32_t u : all_units_[(size_t)li]) {
            const int32_t e = plan_->units[(size_t)u].expert;
            if (e >= 0 && e < ne && pool_cnt_[(size_t)e] && mover_->unit_place(u) == 1) ++on_pool;
        }
    }
    if (!pf_.on) {
        if (on_pool > 0) { ++pfs_.layers; pf_next_ = li; }
        return;
    }
    const std::vector<int64_t>& seen = seen_[(size_t)li];
    bool done = false, ranked = false;
    if (pf_.predictor == FilePrefetch::Router && pred_ready_) {
        /* Each row's top top_k + margin, the margin by the router's own ranking. */
        const int64_t kk = std::min<int64_t>(pred_.k, top_k_ + std::max(pf_.margin, 0));
        for (int64_t r = 0; r < pred_rows_; ++r)
            for (int64_t j = 0; j < kk; ++j) {
                const int64_t e = (int64_t)pred_scratch_[r * pred_.k + j] - pred_.base;
                if (e >= 0 && e < ne && e < pred_.n_local) pf_cnt_[(size_t)e] = 1;
            }
        done = ranked = true;
    } else if (pf_.predictor == FilePrefetch::Same && ecnt) {
        for (int32_t e = 0; e < ne && e < n; ++e) pf_cnt_[(size_t)e] = ecnt[e] != 0;
        done = true;
    }
    int64_t last = 0;
    for (int64_t v : seen) last = std::max(last, v);
    if (!done && last > 0)          /* recent, or a fallback to it */
        for (int32_t e = 0; e < ne; ++e) pf_cnt_[(size_t)e] = seen[(size_t)e] == last;
    /* The margin: the experts of L+1 most recently routed that are not predicted yet (a ranked
     * prediction took its margin from its own ranking). */
    if (pf_.margin > 0 && !ranked) {
        std::vector<std::pair<int64_t, int32_t>> c;
        for (int32_t e = 0; e < ne; ++e)
            if (!pf_cnt_[(size_t)e] && seen[(size_t)e] > 0) c.push_back({ -seen[(size_t)e], e });
        std::sort(c.begin(), c.end());
        for (size_t k = 0; k < c.size() && (int)k < pf_.margin; ++k) pf_cnt_[(size_t)c[k].second] = 1;
    }
    int64_t on_file = 0;
    for (int32_t u : layers_[(size_t)li].units) {
        const int32_t e = plan_->units[(size_t)u].expert;
        if (e >= 0 && e < ne && pf_cnt_[(size_t)e] && mover_->on_file_tier(u)) ++on_file;
    }
    if (on_file == 0) std::fill(pf_cnt_.begin(), pf_cnt_.end(), 0);
    if (on_file == 0 && on_pool == 0) return;
    pfs_.predicted += (uint64_t)on_file;
    ++pfs_.layers;
    pf_next_ = li;
}

/* The predicted read of layer pf_next_, now that the current layer's ops are issued: into the
 * buffer the layer before released, behind its free event, like a read-ahead. */
int FileStager::prefetch_now(RadStream s, bool* resync) {
    const int32_t li = pf_next_;
    pf_next_ = -1;
    const int b = li & 1;
    if (holds_[b] >= 0) return RAD_OK;
    const Layer& L = layers_[(size_t)li];
    pf_units_[b].clear();
    for (int32_t u : L.units) {
        const int32_t e = plan_->units[(size_t)u].expert;
        if (e >= 0 && (size_t)e < pf_cnt_.size() && pf_cnt_[(size_t)e] && mover_->on_file_tier(u))
            pf_units_[b].push_back(u);
    }
    const int32_t protect[2] = { L.layer, cur_ >= 0 ? layers_[(size_t)cur_].layer : -1 };
    rd_[b].clear();
    pf_pool_[b].clear();
    holds_[b] = li;
    pf_held_[b] = true;
    pf_read_[b] = !pf_units_[b].empty();
    pending_[b] = false;
    *resync = true;
    /* Behind the current layer's expert ops (and so behind the buffer's free event, recorded
     * before them on the same stream). */
    RAD_TRY(rad_event_record(mark_[b], s));
    if (pf_read_[b] && pf_.async) {
        /* Planned here (layout, publications), read, relaid and copied by the I/O thread on its
         * stream behind the mark; the trigger waits for it. */
        io_drain();
        RAD_TRY(mover_->stage_file_units(L.units, buf_[b], cap_, mark_[b], io_ev_[b], &rd_[b],
                                         pf_cnt_.data(), (int32_t)pf_cnt_.size(), protect, 2,
                                         /*plain=*/true, &fa_[b]));
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            io_job_ = b;
            io_held_[b] = true;
        }
        io_cv_.notify_all();
        pfs_.prefetched += (uint64_t)pf_units_[b].size();
        for (int32_t u : pf_units_[b]) pfs_.prefetched_bytes += (uint64_t)unit_bytes(u);
    } else if (pf_read_[b]) {
        RAD_TRY(mover_->stage_file_units(L.units, buf_[b], cap_, mark_[b], done_[b], &rd_[b],
                                         pf_cnt_.data(), (int32_t)pf_cnt_.size(), protect, 2));
        pending_[b] = rd_[b].copied;
        pfs_.prefetched += (uint64_t)pf_units_[b].size();
        for (int32_t u : pf_units_[b]) pfs_.prefetched_bytes += (uint64_t)unit_bytes(u);
    }
    /* The predicted pooled units, after what the read packed, into room the layer's trigger
     * read cannot need: with counts it reads at most the pass's rows times top_k routed units
     * (and never more than the layer's file-tier part), packed after these copies; without
     * counts it reads the layer whole, and take_prefetched gives this room back first. */
    if (pf_.stage_pool && !pool_cnt_.empty()) {
        std::vector<int32_t> want;
        int64_t file_room = 0, widest = 0;
        for (int32_t u : L.units) {
            const int64_t need = align_up(unit_bytes(u), RAD_ALIGN_UNIT);
            if (mover_->unit_place(u) == 2) file_room += need;
            widest = std::max(widest, need);
        }
        for (int32_t u : all_units_[(size_t)li]) {
            const int32_t e = plan_->units[(size_t)u].expert;
            if (mover_->unit_place(u) == 1 && e >= 0 && (size_t)e < pool_cnt_.size() &&
                pool_cnt_[(size_t)e])
                want.push_back(u);
        }
        const int64_t routed_max = std::max<int64_t>(pass_rows_, 1) * std::max<int64_t>(top_k_, 1);
        const int64_t keep = std::min(file_room, routed_max * widest);
        const int64_t room = cap_ - keep - rd_[b].used;
        pool_off_[b] = rd_[b].used;
        if (!want.empty() && room > 0) {
            /* Asynchronous: on a stream of its own, so the trigger's own reads on the mover's
             * stream are never queued behind these copies. */
            RAD_TRY(mover_->stage_units(want, buf_[b] + rd_[b].used, room, mark_[b],
                                        pf_.async ? st_ev_[b] : done_[b], &pf_pool_[b],
                                        pf_.async ? st_stream_ : nullptr));
            for (int32_t u : pf_pool_[b]) {
                rd_[b].used += align_up(unit_bytes(u), RAD_ALIGN_UNIT);
                ++pfs_.pool_staged;
                pfs_.pool_staged_bytes += (uint64_t)unit_bytes(u);
            }
            if (!pf_pool_[b].empty()) {
                if (pf_.async) st_held_[b] = true;
                else pending_[b] = true;
            }
        }
    }
    return RAD_OK;
}

int FileStager::init(const Program& prog, const Plan& plan, Mover* mover,
                     RouteCounts routes, void* routes_ud) {
    layers_.clear();
    if (!mover) return RAD_OK;

    /* Routing-aware reads. The source may still decline per layer (a layer that has not
     * reported yet is read whole). */
    routes_ = routes;
    routes_ud_ = routes_ud;
    plan_ = &plan;
    {
        const char* e = std::getenv("RADIANCE_FILE_WHOLE_LATE");
        whole_late_ = !(e && e[0] == '0');
    }
    scratch_ = nullptr;
    scratch_n_ = 0;
    if (routes_ && prog.meta.n_expert > 0) {
        scratch_n_ = prog.meta.n_expert;
        scratch_ = (int32_t*)rad_dev_alloc((size_t)scratch_n_ * sizeof(int32_t),
                                           RAD_MEM_HOST_PINNED);
        if (!scratch_) { scratch_n_ = 0; routes_ = nullptr; }
    }
    /* A pass's rows each route n_expert_used of the model's n_expert experts, so a pass of
     * kWholeRows * n_expert / n_expert_used rows routes kWholeRows to an expert on average, on
     * every rank: an expert-parallel rank holds fewer experts and gets their share of the rows. */
    top_k_ = prog.meta.n_expert_used;
    whole_rows_ = routes_ && prog.meta.n_expert_used > 0
                      ? (kWholeRows * prog.meta.n_expert + prog.meta.n_expert_used - 1) /
                            prog.meta.n_expert_used
                      : 0;
    whole_ = false;

    /* The plan's file-tier units, and under a dynamic plan every movable routed unit of a class
     * that has some: a deposit can relabel those to the file tier (see stager.h, "which units").
     * A unit declared and never read has no op span and is left out. */
    auto on_file = [](const MoveUnit& mu) {
        return mu.tier == Tier::SSD && mu.access == RAD_ACCESS_CONDITIONAL;
    };
    std::vector<uint8_t> file_class(plan.classes.size(), 0);
    for (const MoveUnit& mu : plan.units)
        if (on_file(mu) && mu.slab_class >= 0 && (size_t)mu.slab_class < file_class.size())
            file_class[(size_t)mu.slab_class] = 1;
    auto may_be = [&](const MoveUnit& mu) {
        return on_file(mu) ||
               (plan.dynamic && mu.access == RAD_ACCESS_CONDITIONAL && mu.movable &&
                mu.expert >= 0 && mu.slab_class >= 0 && (size_t)mu.slab_class < file_class.size() &&
                file_class[(size_t)mu.slab_class]);
    };
    size_t c = 0;
    layers_ = routed_layers(plan, may_be, &c);
    bool wide = !layers_.empty();
    if (c > 0) {
        wide = false;
        layers_ = routed_layers(plan, on_file, &c);
    }
    if (layers_.empty()) return RAD_OK;
    /* A layer's copies stay published until the next one starts, so interleaved layers would need
     * a third buffer for the read-ahead; with no fallback address, such a plan is refused. */
    if (c > 0) {
        RAD_ERR("file stager: routed layers %d and %d are read by interleaved ops (%d..%d and "
                "%d..%d), and a routed layer read from the container is published one layer at a "
                "time", layers_[c - 1].layer, layers_[c].layer, layers_[c - 1].first_op,
                layers_[c - 1].last_op, layers_[c].first_op, layers_[c].last_op);
        layers_.clear();
        return RAD_E_UNSUPPORTED;
    }

    buf_[0] = mover->file_buffer(0);
    buf_[1] = mover->file_buffer(1);
    cap_ = mover->file_buffer_bytes();
    if (!buf_[0] || !buf_[1] || cap_ < plan.file_layer_max) {
        RAD_ERR("file stager: the plan reads %zu routed layers from the container and the mover "
                "holds no buffers for them", layers_.size());
        layers_.clear();
        return RAD_E_STATE;
    }
    first_of_.assign(prog.ops.size(), -1);
    all_units_.assign(layers_.size(), {});
    for (size_t i = 0; i < layers_.size(); ++i)
        for (int32_t u = 0; u < (int32_t)plan.units.size(); ++u) {
            const MoveUnit& mu = plan.units[(size_t)u];
            if (mu.layer == layers_[i].layer && mu.expert >= 0 &&
                mu.access == RAD_ACCESS_CONDITIONAL && !mu.preplaced())
                all_units_[i].push_back(u);
        }
    want_.assign(prog.ops.size() + 1, 0);
    for (size_t i = 0; i < layers_.size(); ++i) {
        if ((size_t)layers_[i].first_op < first_of_.size())
            first_of_[(size_t)layers_[i].first_op] = (int32_t)i;
        if ((size_t)layers_[i].first_op < want_.size()) want_[(size_t)layers_[i].first_op] |= 1;
        if ((size_t)layers_[i].last_op < want_.size()) want_[(size_t)layers_[i].last_op] |= 4;
        if ((size_t)layers_[i].last_op + 1 < want_.size()) want_[(size_t)layers_[i].last_op + 1] |= 2;
    }
    mover_ = mover;
    if (wide) {
        std::vector<int32_t> more;
        for (const Layer& L : layers_)
            for (int32_t u : L.units)
                if (!on_file(plan.units[(size_t)u])) more.push_back(u);
        mover_->cover_file_units(more);
    }
    for (int b = 0; b < 2; ++b)
        if (rad_event_create_local(&done_[b]) < 0 || rad_event_create_local(&free_[b]) < 0 ||
            rad_event_create_local(&mark_[b]) < 0) {
            layers_.clear();
            return RAD_E_DEVICE;
        }
    return RAD_OK;
}

/* Arms for every pass: a file-tier unit has no other address, so an unarmed pass would reach its
 * first routed layer with null expert pointers. */
bool FileStager::begin_pass(const RadBatch* b) {
    armed_ = enabled() && b;
    if (!armed_) return false;
    holds_[0] = holds_[1] = -1;
    cur_ = -1;
    first_op_ = true;
    pass_kind_ = b->draft_pass;
    last_issued_ = -1;
    whole_ = whole_rows_ > 0 && b->n_tok >= whole_rows_;
    ++pass_no_;
    pass_rows_ = b->n_tok;
    ah_for_ = -1;
    pf_next_ = -1;
    whole_next_ = -1;
    pf_held_[0] = pf_held_[1] = false;
    pred_ready_ = false;
    early_li_ = -1;
    /* Every layer counted (the source has counts for each, once the model has reported): the
     * pass may be played from a tape (tape_ok). */
    tape_pass_ = tape_ && !whole_ && routes_;
    for (size_t li = 0; tape_pass_ && li < layers_.size(); ++li)
        if (!counted((int32_t)li)) tape_pass_ = false;
    tm_pass_ = false;
    if (tm_every_ && !whole_ && b->draft_pass == 0) {
        const int64_t now = tm_now();
        if (tm_last_begin_ > 0) { tm_.wall_ns += now - tm_last_begin_; ++tm_.n_wall; }
        tm_last_begin_ = now;
        if (tm_.passes >= tm_every_) tm_report();
        tm_pass_ = true;
        tm_t0_ = now;
        ++tm_.passes;
        std::fill(ev_set_.begin(), ev_set_.end(), 0);
    } else {
        tm_last_begin_ = 0;
    }
    return true;
}

bool FileStager::will_issue(int32_t li) const {
    const auto it = pass_last_.find(pass_kind_);
    return it == pass_last_.end() || layers_[(size_t)li].first_op <= it->second;
}

bool FileStager::counted(int32_t li) const {
    if (!routes_ || whole_) return false;
    int64_t n = 0;
    const int32_t* dev = routes_(routes_ud_, layers_[(size_t)li].layer, &n);
    return dev && n > 0 && n <= scratch_n_;
}

/* Called only at the layer's trigger or a repeat of it, so the router of the rows about to run
 * has been issued on `s` ahead of the copy. The drain costs far less than the read it decides. */
int FileStager::counts(int32_t li, RadStream s, const int32_t** ecnt, int32_t* n_expert,
                       bool with_pred) {
    *ecnt = nullptr;
    *n_expert = 0;
    if (!routes_) return RAD_OK;
    int64_t n = 0;
    const int32_t* dev = routes_(routes_ud_, layers_[(size_t)li].layer, &n);
    if (!dev || n <= 0 || n > scratch_n_) return RAD_OK;
    /* Copied back at the layer's mark already (early drain): wait for that copy alone. */
    const bool early = li != cur_ && early_li_ == li && early_n_ == (int32_t)n;
    early_li_ = -1;
    if (early) ++early_used_;
    else RAD_TRY(rad_memcpy_async(scratch_, dev, (size_t)n * sizeof(int32_t), s));
    /* At an early drain the mark recorded the router event (early_tm_); the layer's timing row
     * is still opened here, behind the wait. */
    const bool tm_first = tm_pass_ && li != cur_ && (early ? early_tm_ : !(ev_set_[(size_t)li] & 1));
    if (tm_first && !early) {
        RAD_TRY(rad_event_record(ev_r_[(size_t)li], s));
        ev_set_[(size_t)li] |= 1;
    }
    /* The next layer's predicted experts behind them, so the one drain brings back both. */
    pred_ready_ = false;
    const bool first = li != cur_;
    if (early) {
        if (early_pred_ && (with_pred || measuring())) {
            pred_ = early_ra_;
            pred_rows_ = early_rows_;
            pred_ready_ = true;
        }
    } else if ((with_pred || (measuring() && first)) && predict_ && pred_scratch_ &&
        (size_t)li + 1 < layers_.size()) {
        RouteAheadInfo ra;
        if (predict_(predict_ud_, layers_[(size_t)li + 1].layer, &ra) && ra.ids && ra.k > 0 &&
            ra.k <= 32) {
            const int64_t rows = std::min({ std::max<int64_t>(pass_rows_, 1), ra.rows_cap,
                                            kPredCap / ra.k });
            RAD_TRY(rad_memcpy_async(pred_scratch_, ra.ids, (size_t)(rows * ra.k) * sizeof(int32_t),
                                     s));
            pred_ = ra;
            pred_rows_ = rows;
            pred_ready_ = true;
        }
    }
    const int64_t ts = tm_pass_ ? tm_now() : 0;
    RAD_TRY(early ? rad_event_sync(early_ev_) : rad_stream_sync(s));
    if (tm_pass_) {
        const int64_t te = tm_now();
        tm_.sync_ns += te - ts;
        ++tm_.syncs;
        if (tm_first && (size_t)li < tl_.size()) {
            tl_[(size_t)li] = LayerRow{};
            tl_[(size_t)li].drain_end = te;
            tl_[(size_t)li].sync_ns = te - ts;
        }
        if (tm_first) tm_resolve(li);
    }
    *ecnt = scratch_;
    *n_expert = (int32_t)n;
    if (measuring() && first) {
        if (ah_for_ == li) ah_score(li, scratch_, (int32_t)n);
        ah_for_ = -1;
        if (pred_ready_) ah_build(li + 1);
    }
    return RAD_OK;
}

int FileStager::mark(int layer, RadStream s) {
    early_li_ = -1;
    if (!armed_ || early_bad_ || !routes_ || whole_ || !scratch_) return RAD_OK;
    int32_t li = -1;
    for (size_t i = 0; i < layers_.size(); ++i)
        if (layers_[i].layer == layer) { li = (int32_t)i; break; }
    if (li < 0 || li == cur_ || !counted(li)) return RAD_OK;
    int64_t n = 0;
    const int32_t* dev = routes_(routes_ud_, layer, &n);
    if (!dev || n <= 0 || n > scratch_n_) return RAD_OK;
    if (!early_ev_ && rad_event_create_as(&early_ev_, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT) < 0) {
        early_ev_ = nullptr;
        early_bad_ = true;
        RAD_WARN("file stager: no event for the early drain; the triggers drain the stream");
        return RAD_OK;
    }
    RAD_TRY(rad_memcpy_async(scratch_, dev, (size_t)n * sizeof(int32_t), s));
    early_tm_ = tm_pass_ && (size_t)li < ev_set_.size() && !(ev_set_[(size_t)li] & 1);
    if (early_tm_) {
        RAD_TRY(rad_event_record(ev_r_[(size_t)li], s));
        ev_set_[(size_t)li] |= 1;
    }
    early_pred_ = false;
    if (predict_ && pred_scratch_ && (size_t)li + 1 < layers_.size()) {
        RouteAheadInfo ra;
        if (predict_(predict_ud_, layers_[(size_t)li + 1].layer, &ra) && ra.ids && ra.k > 0 &&
            ra.k <= 32) {
            const int64_t rows = std::min({ std::max<int64_t>(pass_rows_, 1), ra.rows_cap,
                                            kPredCap / ra.k });
            RAD_TRY(rad_memcpy_async(pred_scratch_, ra.ids, (size_t)(rows * ra.k) * sizeof(int32_t),
                                     s));
            early_ra_ = ra;
            early_rows_ = rows;
            early_pred_ = true;
        }
    }
    RAD_TRY(rad_event_record(early_ev_, s));
    early_li_ = li;
    early_n_ = (int32_t)n;
    ++early_marks_;
    return RAD_OK;
}

/* Router-ahead's sets for layer li at margins 0, 2 and 4: each row's top top_k, top_k + 2 and
 * top_k + 4 local experts, as the source ranked them. */
void FileStager::ah_build(int32_t li) {
    const int margins[3] = { 0, 2, 4 };
    const int64_t ne = scratch_n_;
    for (int m = 0; m < 3; ++m) {
        std::fill(ah_set_[m].begin(), ah_set_[m].end(), 0);
        const int64_t kk = std::min<int64_t>(pred_.k, top_k_ + margins[m]);
        for (int64_t r = 0; r < pred_rows_; ++r)
            for (int64_t j = 0; j < kk; ++j) {
                const int64_t e = (int64_t)pred_scratch_[r * pred_.k + j] - pred_.base;
                if (e >= 0 && e < ne && e < pred_.n_local) ah_set_[m][(size_t)e] = 1;
            }
    }
    ah_for_ = li;
}

void FileStager::ah_score(int32_t li, const int32_t* ecnt, int32_t n) {
    if ((size_t)li >= ah_routed_.size()) return;
    for (int32_t e = 0; e < n && (int64_t)e < scratch_n_; ++e) {
        const bool routed = ecnt[e] != 0;
        if (routed) ++ah_routed_[(size_t)li];
        for (int m = 0; m < 3; ++m)
            if (ah_set_[m][(size_t)e]) {
                ++ah_pred_[m][(size_t)li];
                if (routed) ++ah_hit_[m][(size_t)li];
            }
    }
}

/* Read layer `li` into its buffer: with this pass's counts when the source has them (only at the
 * layer's trigger), whole otherwise. A layer with nothing on the file tier now is not held. */
int FileStager::start(int32_t li, RadStream s, bool* resync) {
    const int b = li & 1;
    if (holds_[b] >= 0) return RAD_E_STATE;     /* released before the next read, by construction */
    const Layer& L = layers_[(size_t)li];
    if (!mover_->on_file_tier(L.units)) return RAD_OK;
    const int32_t* ecnt = nullptr;
    int32_t n_expert = 0;
    if (counted(li)) RAD_TRY(counts(li, s, &ecnt, &n_expert, pf_.active()));
    note_counts(li, ecnt, n_expert, L.units);
    last_ecnt_ = ecnt;
    last_n_ = n_expert;
    /* The layer read, the one held in the other buffer, and the one whose ops are being issued
     * (cur_: it may hold nothing on the file tier, and so be held by neither): their pooled units
     * must keep their addresses. */
    const int32_t protect[3] = { L.layer, holds_[b ^ 1] >= 0 ? layers_[(size_t)holds_[b ^ 1]].layer
                                                              : -1,
                                 cur_ >= 0 ? layers_[(size_t)cur_].layer : -1 };
    rd_[b].clear();
    holds_[b] = li;
    *resync = true;
    if (tm_pass_ && ecnt) {
        ++tm_.layers;
        for (int32_t u : L.units) {
            const int32_t e = plan_->units[(size_t)u].expert;
            const int where = mover_->unit_place(u);
            if (e >= 0 && e < n_expert && ecnt[e] != 0 && where >= 0) {
                ++tm_.routed[where];
                if ((size_t)li < tl_.size() && where < 3) ++tl_[(size_t)li].routed[where];
            }
        }
    }
    const int64_t t0 = tm_pass_ ? tm_now() : 0;
    io_drain();
    RAD_TRY(mover_->stage_file_units(L.units, buf_[b], cap_, free_rec_[b] ? free_[b] : nullptr,
                                     done_[b], &rd_[b], ecnt, n_expert, protect, 3));
    if (tm_pass_) {
        tm_.stage_ns += tm_now() - t0;
        if ((size_t)li < tl_.size()) tl_[(size_t)li].stage_ns += tm_now() - t0;
    }
    pending_[b] = rd_[b].copied;
    return RAD_OK;
}

/* Another slice of the current layer's rows: its router has rewritten the counts, and an expert
 * the earlier slices did not route is read now. The buffer is the layer's, and the new units are
 * packed after the ones already there, so nothing is waited on before the copies. */
int FileStager::top_up(int32_t li, RadStream s, bool* resync) {
    const int b = li & 1;
    if (holds_[b] != li || rd_[b].skipped.empty()) return RAD_OK;
    const int32_t* ecnt = nullptr;
    int32_t n_expert = 0;
    RAD_TRY(counts(li, s, &ecnt, &n_expert));
    note_counts(li, ecnt, n_expert, rd_[b].skipped);
    /* The earlier slices were read with counts, so the source has them; were it to decline,
     * everything left is read. A slice that routes nothing new changes nothing. */
    if (!mover_->routes_any(rd_[b].skipped, ecnt, n_expert)) return RAD_OK;
    again_.swap(rd_[b].skipped);
    rd_[b].skipped.clear();
    rd_[b].copied = false;
    const int32_t protect[3] = { layers_[(size_t)li].layer,
                                 holds_[b ^ 1] >= 0 ? layers_[(size_t)holds_[b ^ 1]].layer : -1,
                                 cur_ >= 0 ? layers_[(size_t)cur_].layer : -1 };
    *resync = true;
    io_drain();
    const int rc = mover_->stage_file_units(again_, buf_[b], cap_, nullptr, done_[b], &rd_[b],
                                            ecnt, n_expert, protect, 3);
    again_.clear();
    RAD_TRY(rc);
    if (rd_[b].copied) pending_[b] = true;
    return wait(b, s);
}

/* Layer li's trigger, its predicted part read ahead into its buffer: its real counts (the same
 * drain as an unpredicted trigger), then what they route that the prediction skipped, packed after
 * the prefetched units as a repeat's read is. A routed expert is read either way, so the experts
 * computed are the ones prefetch off computes. */
int FileStager::take_prefetched(int32_t li, RadStream s, bool* resync) {
    const int b = li & 1;
    RAD_TRY(async_ready(b, s, resync));
    const int32_t* ecnt = nullptr;
    int32_t n_expert = 0;
    RAD_TRY(counts(li, s, &ecnt, &n_expert, pf_.active()));
    /* The routed pooled units that were not staged (still read over the link). */
    if (ecnt)
        for (int32_t u : all_units_[(size_t)li]) {
            const int32_t e = plan_->units[(size_t)u].expert;
            if (e >= 0 && e < n_expert && ecnt[e] != 0 && mover_->unit_place(u) == 1 &&
                std::find(pf_pool_[b].begin(), pf_pool_[b].end(), u) == pf_pool_[b].end())
                ++pfs_.pool_left;
        }
    settle(b, ecnt, n_expert);
    last_ecnt_ = ecnt;
    last_n_ = n_expert;
    /* No counts: the layer is read whole, which needs the room the pooled copies took. They go
     * back to their pool slots (the GEMMs read them there), and the read packs over them, behind
     * their copies on the mover's stream. */
    if (!ecnt && !pf_pool_[b].empty()) {
        mover_->unstage_units(pf_pool_[b]);
        pf_pool_[b].clear();
        rd_[b].used = pool_off_[b];
        *resync = true;
    }
    if (!pf_read_[b]) {
        /* Nothing was read ahead from the drive (pool staging alone): the layer's reads as at an
         * unpredicted trigger, appended after the staged copies. */
        const Layer& L = layers_[(size_t)li];
        note_counts(li, ecnt, n_expert, L.units);
        if (!mover_->on_file_tier(L.units)) return RAD_OK;
        const bool had = pending_[b];
        const int32_t protect[3] = { L.layer,
                                     holds_[b ^ 1] >= 0 ? layers_[(size_t)holds_[b ^ 1]].layer : -1,
                                     cur_ >= 0 ? layers_[(size_t)cur_].layer : -1 };
        *resync = true;
        rd_[b].copied = false;
        /* Behind the buffer's free event too: the staging may have copied nothing. */
        io_drain();
        RAD_TRY(mover_->stage_file_units(L.units, buf_[b], cap_, free_rec_[b] ? free_[b] : nullptr,
                                         done_[b], &rd_[b], ecnt, n_expert, protect, 3));
        pending_[b] = had || rd_[b].copied;
        return RAD_OK;
    }
    note_counts(li, ecnt, n_expert, rd_[b].skipped);
    if (rd_[b].skipped.empty() || !mover_->routes_any(rd_[b].skipped, ecnt, n_expert))
        return RAD_OK;
    again_.swap(rd_[b].skipped);
    rd_[b].skipped.clear();
    const bool had = rd_[b].copied;
    rd_[b].copied = false;
    const int32_t protect[3] = { layers_[(size_t)li].layer,
                                 holds_[b ^ 1] >= 0 ? layers_[(size_t)holds_[b ^ 1]].layer : -1,
                                 cur_ >= 0 ? layers_[(size_t)cur_].layer : -1 };
    *resync = true;
    const int rc = mover_->stage_file_units(again_, buf_[b], cap_,
                                            pf_.async && free_rec_[b] ? free_[b] : nullptr,
                                            done_[b], &rd_[b], ecnt, n_expert, protect, 3);
    again_.clear();
    RAD_TRY(rc);
    pending_[b] = pending_[b] || had || rd_[b].copied;
    return RAD_OK;
}

int FileStager::wait(int32_t b, RadStream s) {
    if (!pending_[b]) return RAD_OK;
    RAD_TRY(rad_event_wait(s, done_[b]));
    pending_[b] = false;
    ++waits_;
    return RAD_OK;
}

int FileStager::finish(int32_t b, RadStream s) {
    /* A read the pass never reached (a read-ahead past where it ended) still deposited into the
     * pool or admitted into the hot cache, whose publications outlive it: order the stream behind
     * those copies before anything later can read them. */
    RAD_TRY(wait(b, s));
    /* A read-ahead the pass never reached, or staging copies dropped at the trigger: the stream
     * waits for their copies before the buffer is free again. */
    if (io_held_[b]) {
        RAD_TRY(io_wait(b));
        RAD_TRY(rad_event_wait(s, io_ev_[b]));
    }
    if (st_held_[b] || st_dropped_[b]) {
        RAD_TRY(rad_event_wait(s, st_ev_[b]));
        st_held_[b] = st_dropped_[b] = false;
    }
    settle(b, nullptr, 0, false);   /* a prefetch the pass never reached: all of it wasted */
    RAD_TRY(rad_event_record(free_[b], s));
    free_rec_[b] = true;
    mover_->unstage_units(rd_[b].staged);
    /* The skipped units' dummy publications go to null too. Hot-cache units are not unstaged:
     * their publications name their slots, which outlive the buffer. */
    mover_->unstage_units(rd_[b].skipped);
    mover_->unstage_units(pf_pool_[b]);     /* the staged pooled units: at their pool slots again */
    pf_pool_[b].clear();
    pf_read_[b] = false;
    rd_[b].clear();
    holds_[b] = -1;
    return RAD_OK;
}

int FileStager::before_op(rad_op h, RadStream s, bool* resync) {
    *resync = false;
    if ((int32_t)h > last_issued_) last_issued_ = (int32_t)h;

    /* Read the pass's first routed layer at its first op of any kind, when it is read whole. */
    if (first_op_) {
        first_op_ = false;
        const auto it = std::lower_bound(layers_.begin(), layers_.end(), (int32_t)h,
                                         [](const Layer& L, int32_t op) { return L.first_op < op; });
        if (it != layers_.end()) {
            const int32_t li = (int32_t)(it - layers_.begin());
            if (will_issue(li) && !counted(li)) RAD_TRY(start(li, s, resync));
        }
    }

    /* The predicted read of the next layer, at the first op after the current layer's expert
     * ops: they are issued, so the card computes them while this thread reads. With no op in
     * between, the next layer's trigger reads it as before. */
    if (pf_next_ >= 0 && cur_ >= 0 && (int32_t)h > layers_[(size_t)cur_].last_op) {
        if ((int32_t)h < layers_[(size_t)pf_next_].first_op) RAD_TRY(prefetch_now(s, resync));
        else pf_next_ = -1;
    }

    /* The held whole read of the next layer, once the current layer's expert ops are issued. */
    if (whole_next_ >= 0 && cur_ >= 0 && (int32_t)h > layers_[(size_t)cur_].last_op) {
        const int32_t nx = whole_next_;
        whole_next_ = -1;
        if ((int32_t)h < layers_[(size_t)nx].first_op && holds_[nx & 1] != nx)
            RAD_TRY(start(nx, s, resync));
    }

    if ((size_t)h >= first_of_.size()) return RAD_OK;
    const int32_t li = first_of_[(size_t)h];
    if (li < 0) return RAD_OK;
    if (li == cur_) return top_up(li, s, resync);

    /* Entering layer `li`: the layer before is behind every op issued so far on this stream. */
    for (int b = 0; b < 2; ++b)
        if (holds_[b] >= 0 && holds_[b] != li) { RAD_TRY(finish(b, s)); *resync = true; }
    /* Read here unless read ahead: a counted layer always, a whole one the read-ahead skipped
     * (the learned bound said the pass ends before it). */
    last_ecnt_ = nullptr;
    last_n_ = 0;
    if (holds_[li & 1] != li) RAD_TRY(start(li, s, resync));
    else if (pf_held_[li & 1]) RAD_TRY(take_prefetched(li, s, resync));
    RAD_TRY(wait(li & 1, s));
    if (tm_pass_ && (ev_set_[(size_t)li] & 1)) {
        RAD_TRY(rad_event_record(ev_m_[(size_t)li], s));
        ev_set_[(size_t)li] |= 2;
    }
    cur_ = li;

    const int32_t next = li + 1;
    whole_next_ = -1;
    if ((size_t)next < layers_.size() && will_issue(next) && !counted(next)) {
        if (whole_late_) whole_next_ = next;
        else RAD_TRY(start(next, s, resync));
    } else if (pf_.active() && (size_t)next < layers_.size() && will_issue(next) &&
               holds_[next & 1] < 0)
        predict(next, last_ecnt_, last_n_);
    return RAD_OK;
}

int FileStager::end_pass(RadStream s) {
    if (!armed_) return RAD_OK;
    armed_ = false;
    whole_next_ = -1;
    if (tm_pass_) tm_.pass_ns += tm_now() - tm_t0_;
    pass_last_[pass_kind_] = last_issued_;
    int rc = RAD_OK;
    for (int b = 0; b < 2; ++b)
        if (holds_[b] >= 0) {
            const int r = finish(b, s);
            if (r < 0 && rc >= 0) rc = r;
        }
    cur_ = -1;
    pf_next_ = -1;
    early_li_ = -1;
    return rc;
}

}  /* namespace rad */
