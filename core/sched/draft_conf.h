/* draft_conf.h -- the confidence-gated draft window (`--draft-confidence FILE`).
 *
 * A block drafter that states each draft's chance of acceptance (DeepSeek-V4.1's DSpark: the
 * release's confidence head, `mtp.N.confidence_head.proj`, a logit a draft position) lets every
 * step verify exactly the drafts that pay, instead of a fixed block or a smoothed per-sequence
 * window (draft.h). Each step:
 *
 *   p_j   the calibrated conditional acceptance of draft j given drafts 1..j-1 were accepted: the
 *         head's logit z_j looked up in a per-position table of observed outcomes (bins of z),
 *         a Beta prior at sigmoid(z) weighing kPriorWeight outcomes. The head's raw logit is not
 *         trusted as a probability: the trunk it drafts for is quantised (an IQ2 trunk shifts the
 *         hidden states the head was trained on), so the table, not the logit, is the estimate.
 *   E(K)  1 + sum_{k<=K} prod_{j<=k} p_j: the tokens a verify of the first K drafts emits.
 *   K     argmax over 0..max of (tokens the step's other rows emit + E(K)) / T(their rows + 1 + K),
 *         T the measured wall time of a drafting step by query rows (StepCost; its first
 *         kWarm samples of each row count are recordings, not samples). K = 0 is the plain
 *         decode step with the drafter behind it, so drafting is never worse than off by more
 *         than the drafter's own pass.
 *
 * Outcomes are complete information: every proposed draft is scored against the tokens the
 * sequence goes on to emit, verified or not (as prompt lookup's held proposals are, lookup.h), so
 * a draft held back by a low K still teaches the table, and the calibration does not depend on
 * the windows it chose. At temperature 0 a draft is accepted exactly when it equals the emitted
 * token; under sampling the match is the acceptance's proxy.
 *
 * The head itself (head_on): its pass is not free -- on DeepSeek-V4.1 with its experts in the host
 * pool it costs most of a trunk step -- so K = 0 alone still pays the pass. The head gate below is
 * OFF by default (RADIANCE_DRAFT_HEAD_GATE=1 turns it on):
 * on a first real session (32K-token tool-calling prompts) a polluted 1-row price made
 * the window pick K = 0, drafting then measured slower than plain, the gate switched the head off
 * after 189 steps and its probes, priced from the same table, never brought it back. With the gate
 * off the head drafts every step and the window alone decides how many drafts a step verifies.
 * When on, the gate compares the
 * tokens a millisecond the steps actually reached with the head running against plain steps with
 * it off (both measured, never estimated; a step after a switch is neither) and turns the head off
 * where plain wins by kHeadHyst. Off, every probe interval (kProbeEvery cycles, doubling up to
 * kProbeMax after each probe that confirms off) runs the head kProbeSteps cycles to measure it
 * again; with no plain measurement yet, one plain probe after kPlainProbeAt drafting steps measures
 * it. So drafting costs at most the probes over plain decoding where it does not pay.
 *
 * It changes only how many of the head's drafts a step verifies: every emitted token is the
 * target's own, and greedy text matches decoding without drafting.
 */
#pragma once
#include "step_cost.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace rad {

/* One sequence's confidences for its current proposal, and its proposals awaiting their score. */
struct DraftConfSeq {
    enum { kPos = 8, kPend = 4 };
    int32_t n = 0;                 /* drafts of the current proposal with a logit; 0 = none */
    float   z[kPos] = {};
    struct Pend {
        int64_t base = -1;         /* output index draft 0 would occupy; -1 = free */
        int32_t np = 0, next = 0;  /* drafts proposed, the next one to score */
        int32_t tok[kPos] = {};
        float   z[kPos] = {};
    } pend[kPend];
    int32_t ring = 0;
    void reset() {
        n = 0;
        for (Pend& p : pend) p.base = -1;
        ring = 0;
    }
};

class DraftConf {
public:
    enum { kPos = DraftConfSeq::kPos, kBins = 24 };
    /* Logit bins: [kZlo, kZhi) in kBins equal steps, the ends open. */
    static constexpr double kZlo = -6.0, kZhi = 6.0;
    /* The prior weighs as much as 4 outcomes; each bin's counts decay with a half-life of 2048
     * outcomes of its position, so the table follows a change of traffic within a few replies. */
    static constexpr double kPriorWeight = 4.0;
    static constexpr double kHalfLife = 2048.0;
    /* The first 2 steps of a row count record its pass shape (runtime/ctx.h): not samples. */
    static constexpr int kWarm = 2;
    /* A K within 1% of the best yield gives way to the smaller one: fewer rows, fewer shapes. */
    static constexpr double kTie = 0.01;
    /* An untimed row count is priced at +12% of a one-row step a row (the StepCost prior shape,
     * draft.h's kRowCost): optimistic on a MoE that reads each row's experts, so a deeper window
     * is tried, timed and then priced as measured. */
    static constexpr double kRowCost = 0.12;

    /* The head gate (see the top). */
    static constexpr double kHeadHyst = 0.02;
    static constexpr int kMinSamples = 16;
    static constexpr int kProbeEvery = 32, kProbeMax = 1024, kProbeSteps = 12, kPlainProbeAt = 48;
    static constexpr double kRateHalfLife = 32.0;

    /* RADIANCE_DRAFT_HEAD_GATE=1: the head gate decides head_on (see the top); off (the default)
     * the head runs every cycle. Not touched by reset(). */
    bool head_gate = false;
    /* Whether the head drafts this cycle. */
    bool head_on() const {
        if (force_k == -3) return false;      /* RADIANCE_DRAFT_FORCE_K=off: plain steps, measured */
        if (force_k != -1 || !head_gate) return true;
        return probe_left_ > 0 ? probe_on_ : on_;
    }
    /* Once a cycle, before head_on() is read for it. */
    void cycle() {
        ++cycles_;
        if (!head_gate) return;
        if (probe_left_ > 0) {
            if (--probe_left_ == 0) end_probe();
            return;
        }
        if (on_) {
            if (plain_.n == 0 && drafting_.n >= kPlainProbeAt && !plain_tried_) {
                plain_tried_ = true;
                start_probe(false);
            } else if (plain_.n >= kMinSamples / 2 && drafting_.n >= kMinSamples &&
                       drafting_.rate() < plain_.rate() * (1.0 - kHeadHyst)) {
                on_ = false;
                ++switches_;
                since_ = 0;
            }
        } else if (++since_ >= gap_) {
            start_probe(true);
        }
    }
    /* A decode step: whether the head ran behind it and behind the step before, its tokens and ms. */
    void observe_step(bool ran, bool ran_before, double tok, double ms) {
        if (!(ms > 0.0) || !std::isfinite(ms) || tok <= 0.0) return;
        if (ran != ran_before) return;                /* a switch: neither kind */
        Rate& r = ran ? drafting_ : plain_;
        r.add(tok, ms);
        if (probe_left_ > 0) (ran ? probe_d_ : probe_p_).add(tok, ms);
    }
    int64_t head_switches() const { return switches_; }
    double drafting_rate() const { return drafting_.rate(); }
    double plain_rate() const { return plain_.rate(); }

    DraftConf() { reset(); }
    void reset() {
        on_ = true; probe_left_ = 0; probe_on_ = true; plain_tried_ = false;
        gap_ = kProbeEvery; since_ = 0; cycles_ = 0; switches_ = 0;
        drafting_ = plain_ = probe_d_ = probe_p_ = Rate{};
        for (int j = 0; j < kPos; ++j)
            for (int b = 0; b < kBins; ++b) { hit_[j][b] = 0.0; n_[j][b] = 0.0; }
        cost_.reset(kRowCost);
        for (int k = 0; k <= kMaxRows; ++k) { warm_[k] = 0; seen_at_[k] = -(int64_t)1 << 40; }
        sw_ = sx_ = sy_ = sxx_ = sxy_ = 0.0;
        fit_n_ = 0;
        steps_ = 0;
        for (int k = 0; k <= kPos; ++k) chose_[k] = 0;
        scored_ = 0;
        decay_ = std::exp2(-1.0 / kHalfLife);
    }

    static int bin(double z) {
        if (!std::isfinite(z)) return z > 0 ? kBins - 1 : 0;
        const double t = (z - kZlo) / (kZhi - kZlo) * kBins;
        return t < 0 ? 0 : t >= kBins ? kBins - 1 : (int)t;
    }
    static double center(int b) { return kZlo + (b + 0.5) * (kZhi - kZlo) / kBins; }
    static double sigmoid(double z) { return 1.0 / (1.0 + std::exp(-z)); }

    /* p_j(z): the calibrated conditional acceptance of draft j (0-based). */
    double p(int j, double z) const {
        if (j < 0) j = 0;
        if (j >= kPos) j = kPos - 1;
        const int b = bin(z);
        const double pr = sigmoid(std::isfinite(z) ? z : center(b));
        return (hit_[j][b] + kPriorWeight * pr) / (n_[j][b] + kPriorWeight);
    }
    /* One outcome of draft j at logit z. */
    void score(int j, double z, bool hit) {
        if (j < 0 || j >= kPos) return;
        const int b = bin(z);
        hit_[j][b] = hit_[j][b] * decay_ + (hit ? 1.0 : 0.0);
        n_[j][b] = n_[j][b] * decay_ + 1.0;
        ++scored_;
        ++pos_n_[j];
        if (hit) ++pos_hit_[j];
        ++raw_n_[j][b];
        if (hit) ++raw_hit_[j][b];
    }

    /* A drafting decode step of `rows` query rows (the drafter's pass included) took `ms`. */
    void step_time(int rows, double ms) {
        if (rows < 1 || !(ms > 0.0) || !std::isfinite(ms)) return;
        const int k = rows > kMaxRows ? kMaxRows : rows;
        ++steps_;
        if (warm_[k] < kWarm) { ++warm_[k]; return; }
        /* A sample far above the width's own trusted mean (a pass recording, a loan refill burst
         * behind a prefill) is clipped to kFitClip times it, so one bad step cannot price a width out
         * for good. Never against the line over all widths: at a deep context the wide verifies cost
         * far more a row (2:51 3:82 5:207 ms at 32K), the line's intercept fell near zero, and
         * every 1-row sample was clipped to ~0.2 ms -- K = 0 then looked free, the window chose it
         * and drafting measured slower than plain. */
        if (cost_.samples(rows) >= kOwnTrust) {
            const double c = cost_.cost(rows);
            if (c > 0.0 && ms > kFitClip * c) ms = kFitClip * c;
        }
        cost_.sample(rows, ms);
        fit_add((double)rows, ms);
        seen_at_[k] = steps_;
    }
    /* A width's price: its own mean while it is sampled recently and often enough, else the line
     * fitted over every width (T = a + b R, decaying least squares). The policy only samples the
     * widths it chooses, so without the line a width whose first samples were unlucky would keep
     * their price forever (the arena loan's refill bursts after each prompt priced 3-6 rows out
     * and the K = 5 runs vanished, 39.9 vs 41.4 tok/s). */
    double cost(int rows) const {
        const int k = rows < 1 ? 1 : rows > kMaxRows ? kMaxRows : rows;
        const bool own = cost_.samples(rows) >= kOwnTrust && steps_ - seen_at_[k] <= kOwnStale;
        /* One row (the plain verify, K = 0) is priced from its own samples or StepCost's prior
         * shape, never from the line (whose intercept a deep context can drag to ~0). */
        if (own || fit_n_ < kFitTrust || k == 1) return cost_.cost(rows);
        double f = fit(rows);
        /* A wider verify never costs less than a narrower width's own trusted price. */
        for (int r = 1; r < k; ++r)
            if (cost_.samples(r) >= kOwnTrust) f = std::max(f, cost_.cost(r));
        return f > 0.0 ? f : cost_.cost(rows);
    }
    int64_t cost_samples(int rows) const { return cost_.samples(rows); }

    /* The window for a sequence whose proposal carries `n` logits `z`, capped at `cap`, in a step
     * whose other decode rows are `rows_other` emitting about `tok_other` tokens. Fills `e_out`
     * (if given) with E(K). */
    /* RADIANCE_DRAFT_FORCE_K (measurement): k >= 0 verifies min(k, cap) every step; -2 (`cycle`)
     * cycles 0, 1, .., cap step by step, so one run times every window on the same text; -3
     * (`off`) never runs the head (plain steps behind the context pass). -1: the policy. */
    int force_k = -1;
    int64_t force_n = 0;
    int choose(const float* z, int n, int cap, int64_t rows_other, double tok_other,
               double* e_out = nullptr) {
        if (cap > n) cap = n;
        if (cap > kPos) cap = kPos;
        if (cap < 0) cap = 0;
        if (force_k >= 0 || force_k == -2) {
            const int k = force_k >= 0 ? std::min(force_k, cap) : (int)(force_n++ % (cap + 1));
            ++chose_[k];
            if (e_out) *e_out = 1.0;
            return k;
        }
        double best = -1.0, e_best = 1.0, e = 1.0, chain = 1.0;
        int k_best = 0;
        for (int k = 0; k <= cap; ++k) {
            if (k > 0) {
                chain *= p(k - 1, (double)z[k - 1]);
                e += chain;
            }
            const double t = cost((int)(rows_other + 1 + k));
            if (!(t > 0.0)) continue;
            const double y = (tok_other + e) / t;
            if (y > best * (1.0 + kTie)) { best = y; k_best = k; e_best = e; }
        }
        ++chose_[k_best];
        if (e_out) *e_out = e_best;
        return k_best;
    }

    int64_t chosen(int k) const { return (k >= 0 && k <= kPos) ? chose_[k] : 0; }
    int64_t scored() const { return scored_; }

    /* One line per position: outcomes, acceptance, and the reliability by logit bin (mean
     * sigmoid(z) the head claimed against the observed rate) where a bin holds >= 16 outcomes. */
    std::string report() const {
        std::string s;
        char buf[160];
        for (int j = 0; j < kPos; ++j) {
            if (pos_n_[j] == 0) continue;
            std::snprintf(buf, sizeof buf, "\n  draft %d: %lld scored, %.3f accepted |", j + 1,
                          (long long)pos_n_[j], (double)pos_hit_[j] / (double)pos_n_[j]);
            s += buf;
            for (int b = 0; b < kBins; ++b) {
                if (raw_n_[j][b] < 16) continue;
                std::snprintf(buf, sizeof buf, " z%+.1f:%.2f/%lld", center(b),
                              (double)raw_hit_[j][b] / (double)raw_n_[j][b], (long long)raw_n_[j][b]);
                s += buf;
            }
        }
        s += "\n  windows chosen:";
        for (int k = 0; k <= kPos; ++k)
            if (chose_[k]) { std::snprintf(buf, sizeof buf, " K%d=%lld", k, (long long)chose_[k]); s += buf; }
        if (!head_gate)
            std::snprintf(buf, sizeof buf, "\n  head always on (gate off; RADIANCE_DRAFT_HEAD_GATE=1 enables it): drafting %.4f tok/ms (%lld steps), plain %.4f (%lld)",
                          drafting_.rate(), (long long)drafting_.n, plain_.rate(), (long long)plain_.n);
        else
            std::snprintf(buf, sizeof buf, "\n  head %s: drafting %.4f tok/ms (%lld steps), plain %.4f (%lld), %lld switch(es), probe gap %d",
                          head_on() ? "on" : "off", drafting_.rate(), (long long)drafting_.n, plain_.rate(),
                          (long long)plain_.n, (long long)switches_, gap_);
        s += buf;
        s += "\n  step ms by rows:";
        for (int r = 1; r <= kMaxRows; ++r)
            if (cost_.samples(r) > 0) {
                std::snprintf(buf, sizeof buf, " %d:%.1f(%lld)", r, cost_.cost(r), (long long)cost_.samples(r));
                s += buf;
            }
        return s;
    }

private:
    /* Tokens a millisecond, as two moving sums (running mean first, half-life kRateHalfLife). */
    struct Rate {
        double tok = 0.0, ms = 0.0;
        int64_t n = 0;
        void add(double t, double m) {
            const double w = std::fmax(1.0 - std::exp2(-1.0 / kRateHalfLife), 1.0 / (double)(n + 1));
            tok = n ? tok + w * (t - tok) : t;
            ms = n ? ms + w * (m - ms) : m;
            ++n;
        }
        double rate() const { return ms > 0.0 ? tok / ms : 0.0; }
    };
    void start_probe(bool head) {
        probe_on_ = head;
        probe_left_ = kProbeSteps;
        probe_d_ = probe_p_ = Rate{};
    }
    void end_probe() {
        if (probe_on_) {
            /* A probe of the head from off: it stays on only if it beat plain. */
            const bool wins = probe_d_.n > 0 && probe_d_.rate() > plain_.rate() * (1.0 + kHeadHyst);
            if (wins) { on_ = true; gap_ = kProbeEvery; ++switches_; }
            else { gap_ = std::min(gap_ * 2, (int)kProbeMax); }
        }
        since_ = 0;
    }
    bool on_ = true, probe_on_ = true, plain_tried_ = false;
    int  probe_left_ = 0, gap_ = kProbeEvery, since_ = 0;
    int64_t cycles_ = 0, switches_ = 0;
    Rate drafting_, plain_, probe_d_, probe_p_;
    enum { kMaxRows = 128 };
    double  hit_[kPos][kBins], n_[kPos][kBins];
    int64_t raw_hit_[kPos][kBins] = {}, raw_n_[kPos][kBins] = {};
    int64_t pos_hit_[kPos] = {}, pos_n_[kPos] = {};
    StepCost cost_{kRowCost};
    int32_t warm_[kMaxRows + 1];
    /* The line over all widths: decaying sums (half-life kFitHalfLife samples). */
    static constexpr double kFitHalfLife = 256.0, kFitClip = 2.0;
    static constexpr int64_t kFitTrust = 16, kOwnTrust = 8, kOwnStale = 256;
    double  sw_ = 0, sx_ = 0, sy_ = 0, sxx_ = 0, sxy_ = 0;
    int64_t fit_n_ = 0, steps_ = 0;
    int64_t seen_at_[kMaxRows + 1];
    void fit_add(double x, double y) {
        const double d = std::exp2(-1.0 / kFitHalfLife);
        sw_ = sw_ * d + 1.0; sx_ = sx_ * d + x; sy_ = sy_ * d + y;
        sxx_ = sxx_ * d + x * x; sxy_ = sxy_ * d + x * y;
        ++fit_n_;
    }
    double fit(double x) const {
        if (sw_ <= 0.0) return -1.0;
        const double mx = sx_ / sw_, my = sy_ / sw_;
        const double vx = sxx_ / sw_ - mx * mx;
        if (vx < 0.25) return -1.0;               /* one width only: no slope */
        double b = (sxy_ / sw_ - mx * my) / vx;
        if (b < 0.0) b = 0.0;                     /* a wider window never costs less */
        return my + b * (x - mx);
    }
    int64_t chose_[kPos + 1];
    int64_t scored_ = 0;
    double  decay_ = 1.0;
};

}  /* namespace rad */
