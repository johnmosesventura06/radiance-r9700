/* stager.h -- the seam a step-time weight stager plugs into.
 *
 * The mover changes the residency table (runtime/residency.h) between steps; a stager changes it
 * within a step. It copies an off-card weight into VRAM ahead of the op that reads it, publishes
 * the copy for that op, and republishes the host address once the op is behind it. The run phase
 * calls the stager around the ops of a pass it armed for and re-reads the residency table when
 * told it changed.
 *
 * A pass the stager arms for is issued live, never recorded or replayed from a tape: a tape
 * replays only packets, not the host work (copies, publishes) between them -- unless the stager
 * says the pass may be (tape_ok): then its hooks run only at the ops it names (wants, wants_after),
 * as host steps of the tape (Ctx::kTapeStage), live at the recording and again at every play, and
 * every other op of the pass is played without them.
 */
#pragma once
#include "../rad_core.h"
#include "rad_device.h"

namespace rad {

/* A routed layer's predicted experts (rad_route_ahead), as the context holds them. */
struct RouteAheadInfo {
    const int32_t* ids = nullptr;   /* device, [rows_cap, k] model expert ids, best first */
    int64_t rows_cap = 0, k = 0, base = 0, n_local = 0;
};

class OpStager {
public:
    virtual ~OpStager() = default;

    /* The pass is about to be issued: whether the stager takes part in it. Called before the
     * run phase brings the weight tables up to date, so a stager turning down a pass may give back
     * weights it published ahead for it (see end_pass). */
    virtual bool begin_pass(const RadBatch* b) = 0;

    /* Before op `h` is issued on stream `s`. `*resync` is set when the residency table changed,
     * so the run phase brings the op's weight tables up to date before resolving them. */
    virtual int before_op(rad_op h, RadStream s, bool* resync) = 0;

    /* After op `h` was issued on stream `s`: the point a staged weight's last reader is behind. */
    virtual int after_op(rad_op, RadStream) { return RAD_OK; }

    /* The pass has been issued, on `s`: nothing the stager published for it may outlive it. It
     * may publish weights for a later pass it expects to arm for, which that pass's begin_pass
     * keeps or gives back. */
    virtual int end_pass(RadStream s) = 0;

    /* The armed pass may be recorded and played (see above): its hooks do nothing at the ops
     * wants / wants_after turn down, and what they do at the others depends only on state the
     * stager carries itself (counts it reads, the mover's residency), never on the pass's issue.
     * The answers must be the same at the recording and at every play of the pass's key. */
    virtual bool tape_ok() const { return false; }
    virtual bool wants(rad_op) const { return true; }
    virtual bool wants_after(rad_op) const { return true; }

    /* rad_stage_mark: `layer`'s routing is on stream `s`, and its first expert op comes after more
     * work. A stager may start its drain of that routing here (an ordering hint; the same counts
     * are read). Its answer must depend only on state it carries, as tape_ok's hooks do. */
    virtual int mark(int /*layer*/, RadStream /*s*/) { return RAD_OK; }
};

/* Two stagers on one pass, each called only on the passes it armed for, so a stager whose
 * buffers are lent out on small passes never stages because the other one armed. The call order
 * is fixed, so copies and stream waits land in the same order on every pass. */
class StagerChain final : public OpStager {
public:
    void set(OpStager* a, OpStager* b) { s_[0] = a; s_[1] = b; }

    bool begin_pass(const RadBatch* b) override {
        bool any = false;
        for (int i = 0; i < 2; ++i) {
            on_[i] = s_[i] != nullptr && s_[i]->begin_pass(b);
            any = any || on_[i];
        }
        return any;
    }
    int before_op(rad_op h, RadStream s, bool* resync) override {
        *resync = false;
        for (int i = 0; i < 2; ++i) {
            if (!on_[i]) continue;
            bool r = false;
            const int rc = s_[i]->before_op(h, s, &r);
            if (rc < 0) return rc;
            *resync = *resync || r;
        }
        return RAD_OK;
    }
    int after_op(rad_op h, RadStream s) override {
        for (int i = 0; i < 2; ++i)
            if (on_[i]) { const int rc = s_[i]->after_op(h, s); if (rc < 0) return rc; }
        return RAD_OK;
    }
    int mark(int layer, RadStream s) override {
        for (int i = 0; i < 2; ++i)
            if (on_[i]) { const int rc = s_[i]->mark(layer, s); if (rc < 0) return rc; }
        return RAD_OK;
    }
    int end_pass(RadStream s) override {
        int rc = RAD_OK;
        for (int i = 0; i < 2; ++i) {
            if (!on_[i]) continue;
            const int r = s_[i]->end_pass(s);
            if (r < 0 && rc >= 0) rc = r;
            on_[i] = false;
        }
        return rc;
    }

    bool tape_ok() const override {
        bool any = false;
        for (int i = 0; i < 2; ++i) {
            if (!on_[i]) continue;
            if (!s_[i]->tape_ok()) return false;
            any = true;
        }
        return any;
    }
    bool wants(rad_op h) const override {
        for (int i = 0; i < 2; ++i)
            if (on_[i] && s_[i]->wants(h)) return true;
        return false;
    }
    bool wants_after(rad_op h) const override {
        for (int i = 0; i < 2; ++i)
            if (on_[i] && s_[i]->wants_after(h)) return true;
        return false;
    }

private:
    OpStager* s_[2] = { nullptr, nullptr };
    bool      on_[2] = { false, false };
};

}  /* namespace rad */
