/* filetier_relay_test.cpp -- the file tier's relayout on read.
 *
 * DeepSeek-V4.1's GGUF-block routed experts (iq3_xxs, iq2_xxs, iq1_s) lie in the container as
 * libquant's planes (lq_ggml_planes.h) and are read by libr4d's kernels as llama.cpp's native
 * blocks, which r4d_ds41_ggml_relayout packs at load. Such a weight is not stored as it is read, so
 * the file tier once refused it. It may now live there when its kernel has a relayout: the mover
 * reads the planes' container range and relays them on every read. These cases hold that:
 *
 *   - the planner places relaid experts that fit neither VRAM nor the host pool on the file tier
 *     with --weights-disk-tier and PlannerInput::file_relayout (as the engine sets it), and still
 *     refuses them without the tier, without file_relayout, without a relayout hook, or when a
 *     weight's planes and stored form cannot share one read window;
 *   - weight_relayout_planes over the planes as a container lays them out writes exactly what
 *     the loader's call to the hook writes, and that is the native blocks the planes came from;
 *   - end to end, from a container RadWriter wrote: the file stager's reads of three routed
 *     layers (one per type, a layer wider than one read window, residents between file-tier
 *     experts) and the scheduled stage of dense relaid layers (Mover::start_stage) publish the
 *     native blocks, byte for byte.
 */
#include "rad_test.h"

#include "device/device.h"
#include "device/directio.h"
#include "format/radfile.h"
#include "place/mover.h"
#include "place/planner.h"
#include "place/stager.h"

#include "lq_ggml_planes.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <map>
#include <string>
#include <vector>

/* libr4d's layout hooks for the native-block GEMMs (r4d_ds41_ggml_layout.cpp, compiled in). */
extern "C" int r4d_ds41_ggml_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                    const int* sel, const RadTensor* planes, int n_planes,
                                    RadLayout* out);
extern "C" int r4d_ds41_ggml_relayout(const RadParam* p, int n_p, int operand,
                                      const RadEncoding* enc, const int* sel,
                                      const RadTensor* planes, int n_planes, void* dst,
                                      int64_t dst_bytes);

using namespace rad;
namespace gg = lq::ggml;

namespace {

constexpr int64_t MiB = 1024 * 1024;

struct GgType {
    const char*   name;
    gg::ggml_type type;
};
const GgType kTypes[3] = { { "iq3_xxs", gg::GGML_TYPE_IQ3_XXS },
                           { "iq2_xxs", gg::GGML_TYPE_IQ2_XXS },
                           { "iq1_s", gg::GGML_TYPE_IQ1_S } };

/* The native-block GEMM's device row with libr4d's hooks, and the same row without a relayout
 * (a kernel whose stored form the file tier cannot make). */
RadKernelInfo make_info(bool relay) {
    RadKernelInfo k{};
    k.name = relay ? "fake_moe_gemm_ggml" : "fake_moe_gemm_ggml_norelay";
    k.op = "moe_gemm_ggml";
    k.family = "gemm";
    k.computes = k.shape = k.dtypes = "";
    k.domain = RAD_DOMAIN_DEVICE;
    k.layout = r4d_ds41_ggml_layout;
    k.relayout = relay ? r4d_ds41_ggml_relayout : nullptr;
    return k;
}
const RadKernelInfo g_relay_info = make_info(true);
const RadKernelInfo g_norelay_info = make_info(false);
KernelRow g_relay_row, g_norelay_row;

/* A Program as declare and the layout pass leave it, without a builder: identity weights, and
 * GGUF-block weights whose stored form the op's layout hook chose. */
struct Model {
    Program prog;

    Model() {
        g_relay_row.info = &g_relay_info;
        g_norelay_row.info = &g_norelay_info;
        prog.weights.resize(1);        /* index 0 is the sentinel */
        prog.ctx.rank = 0;
        prog.ctx.world_size = 1;
    }

    /* An op over GGUF blocks of `type` along `K` (moe_gemm_ggml's geometry), or a plain one. */
    int32_t op(const char* name, const char* type, int64_t K, bool relay = true) {
        OpInfo o;
        o.op = name;
        o.index = (int32_t)prog.ops.size();
        Band b;
        b.hi = 1 << 20;
        b.dom[RAD_DOMAIN_DEVICE].row = relay ? &g_relay_row : &g_norelay_row;
        if (type) {
            b.dom[RAD_DOMAIN_DEVICE].geom.set_s("type", type);
            b.dom[RAD_DOMAIN_DEVICE].geom.set_i("K", K);
        }
        b.miss[RAD_DOMAIN_HOST] = "no host kernel for this geometry";
        o.bands.push_back(b);
        prog.ops.push_back(o);
        return o.index;
    }

    void reads(int32_t op, rad_weight w) {
        OpInfo& o = prog.ops[(size_t)op];
        o.weights.push_back(w);
        WeightInfo& wi = prog.weights[w];
        if (wi.first_use_op < 0) wi.first_use_op = op;
        wi.last_use_op = op;
    }

    /* A weight stored as it lies, `bytes` of u8. */
    rad_weight plain(const std::string& name, int64_t bytes, int access, int32_t layer,
                     int32_t expert, int32_t op) {
        WeightInfo w;
        w.name = w.source = name;
        w.decl.dtype = RAD_U8;
        w.decl.rank = 1;
        w.decl.shape[0] = bytes;
        w.decl.access = access;
        w.decl.group.layer = layer;
        w.decl.group.expert = expert;
        w.logical_bytes = w.stored_bytes = bytes;
        w.enc = rad_enc_plain(RAD_U8);
        w.enc_known = true;
        w.n_sel = 1;
        w.sel_rows[0] = 1;
        w.sel_cols[0] = bytes;
        w.align = RAD_ALIGN_UNIT;
        prog.weights.push_back(w);
        const rad_weight h = (rad_weight)(prog.weights.size() - 1);
        reads(op, h);
        return h;
    }

    /* A [rows, K] weight of GGUF type `t`, every plane of the type's encoding selected, read by
     * `op` as operand 1; its stored form is what the op's layout hook answers, as the layout
     * pass records it. */
    rad_weight ggml(const std::string& name, gg::ggml_type t, int64_t rows, int64_t K, int access,
                    int32_t layer, int32_t expert, int32_t op) {
        WeightInfo w;
        w.name = w.source = name;
        w.enc = gg::encoding_of(t);
        w.enc_known = true;
        w.decl.dtype = w.enc.plane[0].dtype;
        w.decl.rank = 2;
        w.decl.shape[0] = rows;
        w.decl.shape[1] = K;
        w.decl.access = access;
        w.decl.shard = RAD_SHARD_NONE;
        w.decl.group.layer = layer;
        w.decl.group.expert = expert;
        w.logical_bytes = rows * K * 2;
        w.n_sel = w.enc.n_planes;
        for (int k = 0; k < w.n_sel; ++k) {
            w.sel[k] = k;
            rad_enc_plane_dims(&w.enc.plane[k], rows, K, &w.sel_rows[k], &w.sel_cols[k]);
        }
        const Resolved& r = prog.ops[(size_t)op].bands[0].dom[RAD_DOMAIN_DEVICE];
        RadTensor pt[RAD_ENC_MAX_PLANES];
        weight_planes(w, pt);
        RadLayout lay{};
        const int rc = r4d_ds41_ggml_layout(r.geom.params(), r.geom.n_params(), 1, &w.enc, w.sel,
                                            pt, w.n_sel, &lay);
        CHECK_OK(rc);
        w.layout_tag = lay.tag ? lay.tag : "";
        w.identity = false;
        w.lay_op = op;
        w.lay_band = 0;
        w.lay_dom = RAD_DOMAIN_DEVICE;
        w.lay_operand = 1;
        w.stored_dtype = lay.dtype;
        w.stored_rank = lay.rank;
        for (uint32_t i = 0; i < lay.rank; ++i) w.stored_shape[i] = lay.shape[i];
        w.stored_bytes = lay.bytes;
        w.align = lay.align > 0 ? lay.align : 64;
        prog.weights.push_back(w);
        const rad_weight h = (rad_weight)(prog.weights.size() - 1);
        reads(op, h);
        return h;
    }
};

/* DeepSeek-V4.1-shaped routed layers, scaled down: per layer a gate_up op and a down op, each
 * expert one unit of gate_up [2 * ff, embd] and down [embd, ff] of the layer's type. */
struct Routed {
    int64_t embd = 0, ff = 0;
    std::vector<gg::ggml_type> type;            /* by layer */
    std::vector<std::vector<rad_weight>> gu, dn; /* by layer, by expert */
};

Routed build_routed(Model& m, const std::vector<gg::ggml_type>& types, int n_expert, int64_t embd,
                    int64_t ff, bool relay = true, bool attn = false) {
    Routed r;
    r.embd = embd;
    r.ff = ff;
    r.type = types;
    const int32_t emb = m.op("embed", nullptr, 0);
    m.plain("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1, emb);
    for (size_t l = 0; l < types.size(); ++l) {
        const char* tn = gg::plane_kind((uint32_t)types[l])->name;
        /* `attn`: a layer's non-expert op ahead of its experts, as attention is: where the stager
         * prefetches the layer after the one whose experts were just issued. */
        if (attn) {
            const int32_t oa = m.op("attn", nullptr, 0);
            m.plain("blk." + std::to_string(l) + ".attn.weight", 64 * 1024, RAD_ACCESS_PER_TOKEN,
                    (int32_t)l, -1, oa);
        }
        const int32_t ogu = m.op("moe_gemm_ggml", tn, embd, relay);
        const int32_t odn = m.op("moe_gemm_ggml", tn, ff, relay);
        r.gu.emplace_back();
        r.dn.emplace_back();
        const std::string b = "blk." + std::to_string(l) + ".";
        for (int e = 0; e < n_expert; ++e)
            r.gu.back().push_back(m.ggml(b + "ffn_gate_up_exps." + std::to_string(e) + ".weight",
                                         types[l], 2 * ff, embd, RAD_ACCESS_CONDITIONAL,
                                         (int32_t)l, e, ogu));
        for (int e = 0; e < n_expert; ++e)
            r.dn.back().push_back(m.ggml(b + "ffn_down_exps." + std::to_string(e) + ".weight",
                                         types[l], embd, ff, RAD_ACCESS_CONDITIONAL, (int32_t)l, e,
                                         odn));
    }
    return r;
}

Config base_config() {
    Config c;
    c.placement = "expert_tiered";
    c.vram_weights_mib = 0;
    c.host_pool_mib = 0;
    return c;
}

/* ---- planes and native blocks ---------------------------------------------------------------- */

uint64_t mix(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

/* `rows` rows of K / block native blocks of `t`, every byte random. */
std::vector<uint8_t> random_blocks(gg::ggml_type t, int64_t rows, int64_t K, uint64_t seed) {
    const gg::PlaneKind* k = gg::plane_kind((uint32_t)t);
    std::vector<uint8_t> v((size_t)(rows * (K / k->block) * (int64_t)k->block_bytes));
    for (size_t i = 0; i < v.size(); i += 8) {
        const uint64_t x = mix(seed * 0x100000001b3ull + i);
        std::memcpy(v.data() + i, &x, std::min<size_t>(8, v.size() - i));
    }
    return v;
}

/* The planes a GGUF import writes for `blocks` (core/format/checkpoint.cpp: each row unpacked by
 * libquant, the shared planes written once), plane i at the type's encoding's size. */
std::vector<std::vector<uint8_t>> planes_of(gg::ggml_type t, int64_t rows, int64_t K,
                                            const std::vector<uint8_t>& blocks) {
    const gg::PlaneKind* k = gg::plane_kind((uint32_t)t);
    const RadEncoding enc = gg::encoding_of(t);
    const int64_t nb = K / k->block;
    std::vector<std::vector<uint8_t>> pl((size_t)enc.n_planes);
    std::vector<int64_t> row_bytes((size_t)enc.n_planes, 0);
    std::vector<bool> per_row((size_t)enc.n_planes, false);
    for (int i = 0; i < enc.n_planes; ++i) {
        const RadEncPlane& p = enc.plane[i];
        pl[(size_t)i].assign((size_t)rad_enc_plane_bytes(&p, rows, K), 0);
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&p, rows, K, &pr, &pc);
        row_bytes[(size_t)i] = rad_enc_row_bytes(p.dtype, pc);
        per_row[(size_t)i] = p.kind != RAD_PLANE_TABLE && !(p.block[0] == 0 && p.block[1] == 0);
    }
    std::vector<uint8_t*> row((size_t)enc.n_planes);
    for (int64_t r = 0; r < rows; ++r) {
        for (int i = 0; i < enc.n_planes; ++i)
            row[(size_t)i] = per_row[(size_t)i] ? pl[(size_t)i].data() + r * row_bytes[(size_t)i]
                                                : nullptr;
        k->unpack(blocks.data() + r * nb * (int64_t)k->block_bytes, nb, row.data());
    }
    std::vector<void*> all((size_t)enc.n_planes);
    for (int i = 0; i < enc.n_planes; ++i) all[(size_t)i] = pl[(size_t)i].data();
    gg::write_shared(t, enc, all.data());
    return pl;
}

/* What the loader writes for weight `w` from its planes: the hook's own call, every plane its own
 * dense buffer (RelayoutPool::run's input). */
std::vector<uint8_t> loader_relayout(const Program& prog, const WeightInfo& w,
                                     const std::vector<std::vector<uint8_t>>& pl) {
    const Resolved& r = prog.ops[(size_t)w.lay_op].bands[(size_t)w.lay_band].dom[w.lay_dom];
    RadTensor pt[RAD_ENC_MAX_PLANES];
    weight_planes(w, pt);
    std::vector<std::vector<uint8_t>> copy = pl;
    for (int k = 0; k < w.n_sel; ++k) pt[k].data = copy[(size_t)k].data();
    std::vector<uint8_t> out((size_t)w.stored_bytes, 0xA5);
    if (r4d_ds41_ggml_relayout(r.geom.params(), r.geom.n_params(), w.lay_operand, &w.enc, w.sel,
                               pt, w.n_sel, out.data(), w.stored_bytes) != RAD_OK)
        out.clear();
    return out;
}

/* ---- a container of the model's GGUF-block weights ------------------------------------------- */

std::string own_file(const char* leaf) {
    return std::string(leaf) + "." + std::to_string((long long)getpid());
}

/* Every weight of `m` but the plain ones written by RadWriter in declared order (layers' experts
 * consecutive, as the writer requires), each from random native blocks unpacked into its planes;
 * then WeightInfo::file_offset and file_plane_offset set from the container's directory, as the
 * load does. `want[w]` is the stored form the loader would write. False when the working directory
 * has no O_DIRECT (the caller skips). */
bool write_ggml_container(Model& m, const std::string& path,
                          std::map<rad_weight, std::vector<uint8_t>>* want) {
    RadWriter wr;
    if (wr.begin(path.c_str()) < 0) return false;
    wr.set_arch("radtest");
    wr.set_model_name("filetier-relay-test");
    /* Movement-unit order: by layer, expert, then slot (gate_up 0, down 1). */
    std::vector<std::pair<std::array<int64_t, 4>, rad_weight>> order;
    for (rad_weight h = 1; (size_t)h < m.prog.weights.size(); ++h) {
        const WeightInfo& w = m.prog.weights[h];
        if (w.identity) continue;
        const int64_t slot = w.name.find("down_exps") != std::string::npos ? 1 : 0;
        order.push_back({ { w.decl.group.layer, w.decl.group.expert, slot, (int64_t)h }, h });
    }
    std::sort(order.begin(), order.end());
    for (const auto& [key, h] : order) {
        const WeightInfo& w = m.prog.weights[h];
        gg::ggml_type t = gg::GGML_TYPE_IQ3_XXS;
        for (const GgType& g : kTypes)
            if (w.layout_tag == std::string("ggml_") + g.name) t = g.type;
        const int64_t rows = w.decl.shape[0], K = w.decl.shape[1];
        const std::vector<uint8_t> blocks = random_blocks(t, rows, K, 1000 + h);
        std::vector<std::vector<uint8_t>> pl = planes_of(t, rows, K, blocks);
        RadWriter::Weight x;
        x.name = w.name;
        x.enc = w.enc;
        x.rank = 2;
        x.shape[0] = rows;
        x.shape[1] = K;
        x.layer = w.decl.group.layer;
        x.expert = w.decl.group.expert;
        x.slot = (int32_t)key[2];
        std::vector<const void*> ptr;
        for (const auto& p : pl) ptr.push_back(p.data());
        if (wr.add_weight(x, ptr.data()) < 0) return false;
        (*want)[h] = loader_relayout(m.prog, w, pl);
        /* The planes were unpacked from these blocks, so the relayout is the identity on them. */
        CHECK((*want)[h] == blocks);
    }
    if (wr.finish() < 0) return false;

    RadFile f;
    if (f.open(path.c_str()) < 0) return false;
    for (rad_weight h = 1; (size_t)h < m.prog.weights.size(); ++h) {
        WeightInfo& w = m.prog.weights[h];
        if (w.identity) continue;
        const RadFileEntry* e = f.find(w.name);
        CHECK(e != nullptr);
        if (!e) return false;
        w.file_offset = f.plane(*e, w.sel[0]).offset;
        for (int k = 0; k < w.n_sel; ++k) {
            w.file_plane_offset[k] = f.plane(*e, w.sel[k]).offset;
            CHECK_EQ((int64_t)f.plane(*e, w.sel[k]).bytes, weight_plane_bytes(w, k));
        }
        /* One container range the planner's window price covers. */
        CHECK((int64_t)(f.plane(*e, w.sel[w.n_sel - 1]).offset +
                        f.plane(*e, w.sel[w.n_sel - 1]).bytes - w.file_plane_offset[0]) <=
              weight_relaid_input_bytes(w));
    }
    DirectFile probe;
    if (probe.open(path.c_str(), RAD_DIO_READ) < 0) return false;
    return true;
}

/* Whether weight `w` is published at bytes equal to `want`. */
bool published_is(Mover& m, rad_weight w, const std::vector<uint8_t>& want, RadStream s) {
    const WeightSlot* slot = m.residency()->lookup(w);
    if (!slot || !slot->ptr || want.empty()) return false;
    std::vector<uint8_t> got(want.size());
    rad_stream_sync(m.transfer_stream());
    if (rad_memcpy_async(got.data(), slot->ptr, (int64_t)got.size(), s) < 0) return false;
    rad_stream_sync(s);
    return got == want;
}

bool unfit_names(const Plan& p, const char* what) {
    for (const Plan::Unfit& u : p.unfit)
        if (u.why.find(what) != std::string::npos) return true;
    return false;
}

}  /* namespace */

/* ================================================================== the planner */

TEST(relaid_routed_experts_the_pools_cannot_hold_go_to_the_file_tier) {
    /* Four iq3_xxs routed layers of eight experts. The card holds 24 units' worth: with the file
     * tier, the stager's two buffers (a layer's file-tier part each) and the residents; the host
     * pool the file tier's reserve and two more. */
    Model m;
    build_routed(m, { gg::GGML_TYPE_IQ3_XXS, gg::GGML_TYPE_IQ3_XXS, gg::GGML_TYPE_IQ3_XXS,
                      gg::GGML_TYPE_IQ3_XXS }, 8, 1024, 512);
    for (rad_weight h = 1; (size_t)h < m.prog.weights.size(); ++h) {
        const WeightInfo& w = m.prog.weights[h];
        if (w.identity) continue;
        CHECK(!weight_file_direct(w, 1));
        CHECK(weight_file_relaid(m.prog, w, 1));
    }

    Config c = base_config();
    c.deterministic = true;          /* no shadow slots, so 24 units are 24 slots */
    c.weights_disk_tier = true;
    c.vram_weights_mib = 1 << 14;
    c.host_pool_mib = 1 << 14;
    int64_t widest = 0;
    {
        PlannerInput in{&m.prog, &c, 0, 1, nullptr, 0};
        in.file_relayout = true;
        Plan probe;
        CHECK_OK(Planner(in).plan(&probe));
        for (const MoveUnit& mu : probe.units)
            if (mu.expert >= 0)
                widest = std::max(widest, probe.classes[(size_t)mu.slab_class].stride);
    }
    c.vram_weights_mib = (1 * MiB + 24 * widest) / MiB + 1;   /* the embedding and 24 units */
    c.host_pool_mib = (file_stage_reserve(widest, true) + 2 * widest) / MiB + 1;

    PlannerInput in{&m.prog, &c, 0, 1, nullptr, 0};
    in.file_relayout = true;
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    CHECK(p.fits());
    CHECK_EQ(p.file_windows, (int64_t)RAD_PLACE_FILE_WINDOWS * RAD_PLACE_FILE_WINDOW_BYTES);
    int ssd = 0, pooled = 0, resident = 0;
    for (const MoveUnit& mu : p.units) {
        if (mu.expert < 0) continue;
        CHECK(mu.file_direct);       /* relaid, so file-capable */
        if (mu.tier == Tier::SSD) {
            ++ssd;
            CHECK(mu.site == Site::DeviceStaged);
            CHECK(!mu.movable);
        } else if (mu.tier == Tier::HostPinned) {
            ++pooled;
        } else if (mu.tier == Tier::VRAM) {
            ++resident;
        }
    }
    CHECK(ssd > 0);
    CHECK(pooled > 0);
    CHECK(resident > 0);
    CHECK_EQ(ssd + pooled + resident, 32);
    CHECK(p.file_stage_vram > 0);
    CHECK(p.totals.bytes[(int)Tier::VRAM] + p.slab_overhead + p.file_stage_vram <= p.vram_budget);

    /* What the engine planned before relayout on read (file_relayout unset): the same experts
     * strand, and the refusal says why. */
    PlannerInput old{&m.prog, &c, 0, 1, nullptr, 0};
    Plan q;
    CHECK_EQ(Planner(old).plan(&q), RAD_E_NOMEM);
    CHECK(unfit_names(q, "stored form is not the container's"));
    for (const MoveUnit& mu : q.units)
        if (mu.expert >= 0) CHECK(!mu.file_direct);

    /* Without the tier (and so without its reserve) they strand too, and the refusal names the
     * flag. */
    c.weights_disk_tier = false;
    c.host_pool_mib = 2 * widest / MiB + 1;
    PlannerInput off{&m.prog, &c, 0, 1, nullptr, 0};
    off.file_relayout = true;
    Plan r;
    CHECK_EQ(Planner(off).plan(&r), RAD_E_NOMEM);
    CHECK(unfit_names(r, "--weights-disk-tier"));
}

TEST(a_relaid_expert_with_no_relayout_hook_or_no_window_to_fit_stays_off_the_file_tier) {
    /* A kernel whose hook chose the stored form but cannot write it again is not file-capable. */
    {
        Model m;
        build_routed(m, { gg::GGML_TYPE_IQ2_XXS, gg::GGML_TYPE_IQ2_XXS }, 8, 1024, 512,
                     /*relay=*/false);
        Config c = base_config();
        c.vram_weights_mib = 2;
        c.host_pool_mib = (file_stage_reserve(1 * MiB, true)) / MiB + 1;
        c.weights_disk_tier = true;
        PlannerInput in{&m.prog, &c, 0, 1, nullptr, 0};
        in.file_relayout = true;
        Plan p;
        CHECK_EQ(Planner(in).plan(&p), RAD_E_NOMEM);
        CHECK(unfit_names(p, "stored form is not the container's"));
        for (const MoveUnit& mu : p.units)
            if (mu.expert >= 0) CHECK(!mu.file_direct);
    }
    /* An expert whose planes and stored form together exceed a read window (an iq3_xxs gate_up
     * of 8192 x 8192: about 26 MiB of each) cannot be relaid in one, so it is not file-capable
     * however its kernel relayouts; its smaller down projection would be, but a unit goes whole. */
    {
        Model m;
        const Routed r = build_routed(m, { gg::GGML_TYPE_IQ3_XXS }, 2, 8192, 4096);
        const WeightInfo& gu = m.prog.weights[r.gu[0][0]];
        const WeightInfo& dn = m.prog.weights[r.dn[0][0]];
        CHECK(weight_relaid_window_bytes(gu, gu.stored_bytes) > RAD_PLACE_FILE_WINDOW_BYTES);
        CHECK(weight_relaid_window_bytes(dn, dn.stored_bytes) <= RAD_PLACE_FILE_WINDOW_BYTES);
        Config c = base_config();
        c.vram_weights_mib = 1;
        c.host_pool_mib = 1 << 10;
        c.weights_disk_tier = true;
        PlannerInput in{&m.prog, &c, 0, 1, nullptr, 0};
        in.file_relayout = true;
        Plan p;
        (void)Planner(in).plan(&p);
        for (const MoveUnit& mu : p.units)
            if (mu.expert >= 0) CHECK(!mu.file_direct);
    }
}

/* ================================================================== the relayout */

TEST(relayout_on_read_writes_what_the_load_writes_for_every_served_iq_type) {
    for (const GgType& g : kTypes) {
        Model m;
        const int32_t o = m.op("moe_gemm_ggml", g.name, 1024);
        const int64_t rows = 96, K = 1024;
        const rad_weight h = m.ggml("blk.0.ffn_gate_up_exps.0.weight", g.type, rows, K,
                                    RAD_ACCESS_CONDITIONAL, 0, 0, o);
        WeightInfo& w = m.prog.weights[h];
        CHECK(weight_file_relaid(m.prog, w, 1));
        const std::vector<uint8_t> blocks = random_blocks(g.type, rows, K, 7);
        const std::vector<std::vector<uint8_t>> pl = planes_of(g.type, rows, K, blocks);
        CHECK_EQ((int64_t)blocks.size(), w.stored_bytes);
        for (int k = 0; k < w.n_sel; ++k)
            CHECK_EQ((int64_t)pl[(size_t)k].size(), weight_plane_bytes(w, k));

        /* The planes where a container entry puts them, one after another on RAD_ALIGN_SUB, at
         * an offset that is not a page's, and the read relaid from there. */
        std::vector<uint8_t> range((size_t)(weight_relaid_input_bytes(w) + 4096), 0x5A);
        const uint8_t* src[RAD_ENC_MAX_PLANES] = {};
        int64_t at = 768;
        for (int k = 0; k < w.n_sel; ++k) {
            std::memcpy(range.data() + at, pl[(size_t)k].data(), pl[(size_t)k].size());
            src[k] = range.data() + at;
            at = align_up(at + (int64_t)pl[(size_t)k].size(), (int64_t)RAD_ALIGN_SUB);
        }
        std::vector<uint8_t> read((size_t)w.stored_bytes, 0xC3);
        CHECK_OK(weight_relayout_planes(m.prog, w, src, read.data(), w.stored_bytes));

        const std::vector<uint8_t> load = loader_relayout(m.prog, w, pl);
        CHECK(!load.empty());
        CHECK(read == load);
        CHECK(read == blocks);

        /* By rows (the relay pool's jobs): native blocks are their rows packed apart, so any
         * split into row ranges writes the same bytes, uneven ranges and a one-row range too. */
        CHECK(weight_relaid_by_rows(w));
        std::vector<uint8_t> rows_out((size_t)w.stored_bytes, 0x3C);
        for (const auto& [r0, r1] : std::vector<std::pair<int64_t, int64_t>>{
                 { 0, 1 }, { 1, 37 }, { 37, 64 }, { 64, rows } })
            CHECK_OK(weight_relayout_planes(m.prog, w, src, rows_out.data(), w.stored_bytes, r0, r1));
        CHECK(rows_out == load);
        CHECK_EQ(weight_relayout_planes(m.prog, w, src, rows_out.data(), w.stored_bytes, 5, 5),
                 RAD_E_INVAL);
        if (read != load) fprintf(stderr, "  %s: relayout on read differs from the load's\n", g.name);
    }
}

/* ================================================================== end to end */

TEST(the_file_stager_reads_relaid_experts_as_the_native_blocks) {
    /* Six routed layers of sixteen experts, two per type. The card holds the file
     * stager's two buffers and a few residents, the popular even experts; the host pool only the
     * file tier's reserve. So every layer reads most of its experts from the container, the
     * iq3_xxs layer more than one 32 MiB read window's worth to relay (planes and stored form side
     * by side, so the packing moves a relaid weight whole to the next window), and a layer with a
     * resident between file-tier experts skips it. */
    Model m;
    const int E = 16;
    build_routed(m, { gg::GGML_TYPE_IQ3_XXS, gg::GGML_TYPE_IQ2_XXS, gg::GGML_TYPE_IQ1_S,
                      gg::GGML_TYPE_IQ3_XXS, gg::GGML_TYPE_IQ2_XXS, gg::GGML_TYPE_IQ1_S }, E,
                 2048, 1024);
    const int L = 6;
    const std::string path = own_file("filetier_relay_test.rad");
    std::map<rad_weight, std::vector<uint8_t>> want;
    if (!write_ggml_container(m, path, &want)) {
        std::remove(path.c_str());
        SKIP("the working directory has no O_DIRECT, or the container could not be written");
    }

    std::vector<RadFileProfile> prof;
    for (int l = 0; l < L; ++l)
        for (int e = 0; e < E; ++e)
            prof.push_back(RadFileProfile{l, e, (e & 1) ? 0.01f : 0.5f, 0.0f});

    Config c = base_config();
    c.deterministic = true;          /* no shadow slots: the residents are exactly the fill's */
    c.weights_disk_tier = true;
    c.host_pool_mib = 1 << 14;
    c.vram_weights_mib = 1 << 14;
    int64_t widest = 0, resident = 0, layer_max = 0;
    {
        PlannerInput in{&m.prog, &c, 0, 1, prof.data(), (int64_t)prof.size()};
        in.file_relayout = true;
        Plan probe;
        CHECK_OK(Planner(in).plan(&probe));
        std::vector<int64_t> per_layer((size_t)L, 0);
        for (const MoveUnit& mu : probe.units) {
            if (mu.expert < 0) continue;
            const int64_t stride = probe.classes[(size_t)mu.slab_class].stride;
            widest = std::max(widest, stride);
            per_layer[(size_t)mu.layer] += align_up(mu.bytes, RAD_ALIGN_UNIT);
            if (!(mu.expert & 1)) resident += stride;
        }
        for (int64_t b : per_layer) layer_max = std::max(layer_max, b);
    }
    c.vram_weights_mib = (2 * layer_max + resident / 4 + 2 * MiB) / MiB + 1;
    c.host_pool_mib = file_stage_reserve(widest, true) / MiB + 1;
    PlannerInput in{&m.prog, &c, 0, 1, prof.data(), (int64_t)prof.size()};
    in.file_relayout = true;
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    std::vector<std::vector<rad_weight>> file_w((size_t)L);
    std::vector<int64_t> need((size_t)L, 0);
    int n_ssd = 0, n_res = 0;
    for (const MoveUnit& mu : p.units) {
        if (mu.expert < 0) continue;
        CHECK(mu.tier == Tier::SSD || mu.tier == Tier::VRAM);
        if (mu.tier != Tier::SSD) { ++n_res; continue; }
        ++n_ssd;
        for (rad_weight w : mu.weights) {
            file_w[(size_t)mu.layer].push_back(w);
            const WeightInfo& wi = m.prog.weights[w];
            need[(size_t)mu.layer] += weight_relaid_window_bytes(wi, wi.stored_bytes) -
                                      (int64_t)RAD_ALIGN_UNIT;
        }
    }
    for (int l = 0; l < L; ++l) CHECK(!file_w[(size_t)l].empty());
    CHECK(n_res > 0);
    CHECK(need[0] > (int64_t)RAD_PLACE_FILE_WINDOW_BYTES);

    /* Inline (one thread), and on relay pools of four and seven: the pool relays a window's
     * weights while the next window is read and issues its copies when they finish, so a layer
     * spanning several windows has several windows' relays out at once. Every count must publish
     * the same bytes. */
    for (const int threads : { 1, 4, 7 }) {
        Mover mv;
        MoverConfig mc;
        mc.container_path = path;
        mc.relay_threads = threads;
        CHECK_OK(mv.init(m.prog, p, mc));
        CHECK_EQ(mv.relay_threads(), threads);
        RadStream s = nullptr;
        CHECK_OK(rad_stream_create(&s, 0));
        CHECK_OK(mv.bind_compute_stream(s));
        FileStager fs;
        CHECK_OK(fs.init(m.prog, p, &mv));
        CHECK(fs.enabled());
        CHECK_EQ(fs.n_layers(), (size_t)L);

        auto all = [&](int l) {
            int ok = 0;
            for (rad_weight w : file_w[(size_t)l]) {
                if (published_is(mv, w, want[w], s)) ++ok;
                else fprintf(stderr, "  %d thread(s), layer %d: '%s' is not published as its "
                             "native blocks\n", threads, l, m.prog.weights[w].name.c_str());
            }
            return ok == (int)file_w[(size_t)l].size() && ok > 0;
        };
        /* Op 0 is the embedding, layer l's expert ops are 2l+1 and 2l+2. */
        for (int pass = 0; pass < 2; ++pass) {
            RadBatch b{};
            CHECK(fs.begin_pass(&b));
            bool resync = false;
            CHECK_OK(fs.before_op(0, s, &resync));
            for (int l = 0; l < L; ++l) {
                CHECK_OK(fs.before_op(2 * l + 1, s, &resync));
                CHECK(all(l));
                CHECK_OK(fs.before_op(2 * l + 2, s, &resync));
            }
            CHECK_OK(fs.end_pass(s));
        }
        /* Two passes of every layer, every file-tier unit read once a pass, both its weights
         * relaid. */
        const MoverStats st = mv.stats();
        CHECK_EQ(st.ssd_layers, (uint64_t)(2 * L));
        CHECK_EQ(st.ssd_units, (uint64_t)(2 * n_ssd));
        CHECK_EQ(st.ssd_relaid, (uint64_t)(2 * 2 * n_ssd));
        /* A pass reads at least one run a layer, and the first iq3_xxs layer two windows. */
        CHECK(st.ssd_preads >= (uint64_t)(2 * (L + 1)));
        if (threads == 1) CHECK_EQ(st.ssd_relay_wait_ns, (uint64_t)0);
        fprintf(stderr, "  %d thread(s): %llu relaid in %.3f s host time (%.2f GB/s of stored "
                "form a thread), %.3f s waited on, %llu preads\n", threads,
                (unsigned long long)st.ssd_relaid, (double)st.ssd_relay_ns * 1e-9,
                st.ssd_relay_ns ? (double)st.ssd_read_bytes / (double)st.ssd_relay_ns : 0.0,
                (double)st.ssd_relay_wait_ns * 1e-9, (unsigned long long)st.ssd_preads);
        rad_stream_sync(mv.transfer_stream());
        rad_stream_destroy(s);
    }
    std::remove(path.c_str());
}

TEST(a_scheduled_stage_of_a_dense_relaid_layer_lands_its_native_blocks) {
    /* Dense iq3_xxs layers on the file tier under layer offload: the prefetch schedule stages each
     * through Mover::start_stage, which reads the planes and relays them into the staging slot. */
    Model m;
    const int L = 6;
    const int32_t emb = m.op("embed", nullptr, 0);
    m.plain("token_embd.weight", 1 * MiB, RAD_ACCESS_VOCAB, -1, -1, emb);
    std::vector<rad_weight> lw;
    for (int l = 0; l < L; ++l) {
        const int32_t o = m.op("gemm_nt_ggml", "iq3_xxs", 2048);
        lw.push_back(m.ggml("blk." + std::to_string(l) + ".ffn_down.weight",
                            gg::GGML_TYPE_IQ3_XXS, 512, 2048, RAD_ACCESS_PER_TOKEN, l, -1, o));
    }
    const std::string path = own_file("filetier_relay_dense.rad");
    std::map<rad_weight, std::vector<uint8_t>> want;
    if (!write_ggml_container(m, path, &want)) {
        std::remove(path.c_str());
        SKIP("the working directory has no O_DIRECT, or the container could not be written");
    }

    Config c = base_config();
    c.placement = "layer_offload";
    c.vram_weights_mib = 3;
    c.weights_disk_tier = true;
    const int64_t stored = m.prog.weights[lw[0]].stored_bytes;
    c.host_pool_mib = file_stage_reserve(align_up(stored, RAD_ALIGN_UNIT), false) / MiB + 1;
    PlannerInput in{&m.prog, &c, 0, 1, nullptr, 0};
    in.file_relayout = true;
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    int on_disk = 0;
    for (rad_weight w : lw)
        if (p.weight[w].tier == Tier::SSD) ++on_disk;
    CHECK(on_disk > 0);
    if (!on_disk) {
        fputs(p.report(m.prog).c_str(), stderr);
        std::remove(path.c_str());
        return;
    }

    Mover mv;
    MoverConfig mc;
    mc.container_path = path;
    CHECK_OK(mv.init(m.prog, p, mc));
    RadStream compute = nullptr;
    CHECK_OK(rad_stream_create(&compute, 0));
    CHECK_OK(mv.bind_compute_stream(compute));

    int landed = 0, dispatch = 0;
    for (const Plan::Prefetch& pf : p.prefetch) {
        const rad_weight w = p.units[(size_t)pf.unit].weights.front();
        if (p.weight[w].tier != Tier::SSD) continue;
        bool ok = false;
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (!ok && std::chrono::steady_clock::now() < end) {
            CHECK_OK(mv.begin_dispatch(dispatch++, nullptr));
            CHECK_OK(mv.prefetch_to_op(pf.at_op));
            const WeightSlot* sl = mv.residency()->lookup(w);
            ok = sl && sl->ptr && sl->ready == nullptr && published_is(mv, w, want[w], compute);
        }
        CHECK(ok);
        if (ok) ++landed;
    }
    CHECK_EQ(landed, on_disk);
    CHECK(mv.stats().ssd_relaid >= (uint64_t)on_disk);
    rad_stream_sync(mv.transfer_stream());
    rad_stream_destroy(compute);
    std::remove(path.c_str());
}

/* ================================================================== predicted next-layer prefetch */

namespace {
/* A layer's routing counts as its router leaves them: a row of n_expert i32 a layer on the device,
 * written before the layer's trigger. The predictor's source is another such table, for the
 * layer after the one whose trigger copies it. */
struct CountTable {
    int32_t* dev = nullptr;
    int64_t  n = 0, layers = 0;
    CountTable(int64_t n_layers, int64_t n_expert) : n(n_expert), layers(n_layers) {
        dev = (int32_t*)rad_dev_alloc(n_layers * n_expert * (int64_t)sizeof(int32_t), RAD_MEM_DEVICE);
    }
    ~CountTable() { if (dev) rad_dev_free(dev, RAD_MEM_DEVICE); }
    int set(int l, const std::vector<int>& routed, RadStream s) {
        std::vector<int32_t> c((size_t)n, 0);
        for (int e : routed) c[(size_t)e] = 1;
        RAD_TRY(rad_memcpy_async(dev + l * n, c.data(), n * (int64_t)sizeof(int32_t), s));
        return rad_stream_sync(s);
    }
    static const int32_t* get(void* ud, int32_t layer, int64_t* n_expert) {
        CountTable& t = *(CountTable*)ud;
        *n_expert = 0;
        if (layer < 0 || layer >= t.layers) return nullptr;
        *n_expert = t.n;
        return t.dev + layer * t.n;
    }
};
/* A router-ahead source (rad_route_ahead): per layer one row of `k` model expert ids, best first,
 * -1 past the prediction's end; this rank holds every expert (base 0). */
struct IdTable {
    int32_t* dev = nullptr;
    int64_t  k = 0, layers = 0, n_local = 0;
    IdTable(int64_t n_layers, int64_t k_, int64_t n_expert) : k(k_), layers(n_layers), n_local(n_expert) {
        dev = (int32_t*)rad_dev_alloc(n_layers * k_ * (int64_t)sizeof(int32_t), RAD_MEM_DEVICE);
    }
    ~IdTable() { if (dev) rad_dev_free(dev, RAD_MEM_DEVICE); }
    int set(int l, const std::vector<int>& ids, RadStream s) {
        std::vector<int32_t> row((size_t)k, -1);
        for (size_t j = 0; j < ids.size() && (int64_t)j < k; ++j) row[j] = ids[j];
        RAD_TRY(rad_memcpy_async(dev + l * k, row.data(), k * (int64_t)sizeof(int32_t), s));
        return rad_stream_sync(s);
    }
    static bool get(void* ud, int32_t layer, RouteAheadInfo* out) {
        IdTable& t = *(IdTable*)ud;
        if (layer < 0 || layer >= t.layers) return false;
        out->ids = t.dev + layer * t.k;
        out->rows_cap = 1;
        out->k = t.k;
        out->base = 0;
        out->n_local = t.n_local;
        return true;
    }
};
}  /* namespace */

TEST(prefetch_reads_ahead_what_it_predicts_and_publishes_what_prefetch_off_publishes) {
    /* Six routed layers (iq3/iq2/iq1 twice), sixteen experts, an attention op ahead of each
     * layer's experts. Five decode passes route a scripted set per layer: A, A again (the
     * `recent` predictor hits), B (mispredicted: wasted reads and trigger reads), every expert
     * (the iq3_xxs layers' reads span several windows), every expert again (a prefetch that
     * spans several windows). Prefetch off, and on with each predictor (`router` from a source
     * that predicts A and every expert right and B wrong), relayed on four threads: at every
     * trigger each routed expert is published as the loader's stored form, the same bytes in
     * every mode, and the counters add up. */
    Model m;
    const int E = 16, L = 6;
    build_routed(m, { gg::GGML_TYPE_IQ3_XXS, gg::GGML_TYPE_IQ2_XXS, gg::GGML_TYPE_IQ1_S,
                      gg::GGML_TYPE_IQ3_XXS, gg::GGML_TYPE_IQ2_XXS, gg::GGML_TYPE_IQ1_S }, E,
                 2048, 1024, true, /*attn=*/true);
    m.prog.meta.n_expert = E;
    m.prog.meta.n_expert_used = 6;
    const std::string path = own_file("filetier_prefetch_test.rad");
    std::map<rad_weight, std::vector<uint8_t>> want;
    if (!write_ggml_container(m, path, &want)) {
        std::remove(path.c_str());
        SKIP("the working directory has no O_DIRECT, or the container could not be written");
    }
    std::vector<RadFileProfile> prof;
    for (int l = 0; l < L; ++l)
        for (int e = 0; e < E; ++e)
            prof.push_back(RadFileProfile{l, e, (e & 1) ? 0.01f : 0.5f, 0.0f});
    Config c = base_config();
    c.deterministic = true;
    c.weights_disk_tier = true;
    c.host_pool_mib = 1 << 14;
    c.vram_weights_mib = 1 << 14;
    int64_t widest = 0, resident = 0, layer_max = 0;
    {
        PlannerInput in{&m.prog, &c, 0, 1, prof.data(), (int64_t)prof.size()};
        in.file_relayout = true;
        Plan probe;
        CHECK_OK(Planner(in).plan(&probe));
        std::vector<int64_t> per_layer((size_t)L, 0);
        for (const MoveUnit& mu : probe.units) {
            if (mu.expert < 0) continue;
            const int64_t stride = probe.classes[(size_t)mu.slab_class].stride;
            widest = std::max(widest, stride);
            per_layer[(size_t)mu.layer] += align_up(mu.bytes, RAD_ALIGN_UNIT);
            if (!(mu.expert & 1)) resident += stride;
        }
        for (int64_t b : per_layer) layer_max = std::max(layer_max, b);
    }
    c.vram_weights_mib = (2 * layer_max + resident / 4 + 3 * MiB) / MiB + 1;
    c.host_pool_mib = file_stage_reserve(widest, true) / MiB + 1;
    PlannerInput in{&m.prog, &c, 0, 1, prof.data(), (int64_t)prof.size()};
    in.file_relayout = true;
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    /* unit by (layer, expert), and whether it is on the file tier */
    std::vector<std::vector<int32_t>> unit((size_t)L, std::vector<int32_t>((size_t)E, -1));
    std::vector<std::vector<bool>> on_file((size_t)L, std::vector<bool>((size_t)E, false));
    for (int32_t u = 0; u < (int32_t)p.units.size(); ++u) {
        const MoveUnit& mu = p.units[(size_t)u];
        if (mu.expert < 0) continue;
        unit[(size_t)mu.layer][(size_t)mu.expert] = u;
        on_file[(size_t)mu.layer][(size_t)mu.expert] = mu.tier == Tier::SSD;
    }

    const std::vector<int> A = { 1, 3, 5, 7, 9, 11 }, B = { 2, 3, 4, 13, 14, 15 };
    std::vector<int> all;
    for (int e = 0; e < E; ++e) all.push_back(e);
    const std::vector<const std::vector<int>*> script = { &A, &A, &B, &all, &all };
    const int P = (int)script.size();
    uint64_t routed_file = 0;          /* routed file-tier units over the run */
    for (int q = 0; q < P; ++q)
        for (int l = 0; l < L; ++l)
            for (int e : *script[(size_t)q]) routed_file += on_file[(size_t)l][(size_t)e] ? 1 : 0;

    /* `whole`: no routing source, as when the counts are refused (a transient counts buffer,
     * Ctx::route_counts_device): every layer read whole, the reference the counted modes must
     * match byte for byte while reading only what routes. */
    struct Mode { const char* name; bool on; FilePrefetch::Predictor pr; bool source; bool whole = false; };
    uint64_t whole_bytes = 0, counted_bytes = 0;
    const Mode modes[] = { { "whole", false, FilePrefetch::Router, false, true },
                           { "off", false, FilePrefetch::Router, false },
                           { "recent", true, FilePrefetch::Recent, false },
                           { "same", true, FilePrefetch::Same, false },
                           { "router", true, FilePrefetch::Router, true } };
    for (const Mode& md : modes) {
        Mover mv;
        MoverConfig mc;
        mc.container_path = path;
        mc.relay_threads = 4;
        CHECK_OK(mv.init(m.prog, p, mc));
        RadStream s = nullptr;
        CHECK_OK(rad_stream_create(&s, 0));
        CHECK_OK(mv.bind_compute_stream(s));
        CountTable routes(L, E);
        IdTable pred(L, 8, E);
        FileStager fs;
        CHECK_OK(fs.init(m.prog, p, &mv, md.whole ? nullptr : CountTable::get,
                         md.whole ? nullptr : &routes));
        FilePrefetch pf;
        pf.on = md.on;
        pf.predictor = md.pr;
        pf.margin = md.on ? 1 : 0;
        fs.set_prefetch(pf, md.source ? IdTable::get : nullptr, md.source ? &pred : nullptr);
        CHECK_EQ(fs.prefetch().on, md.on);
        CHECK_EQ(fs.whole_rows() == 0, md.whole);
        /* Timing on in one mode (it must not change what is read), tapes left on (default). */
        if (md.pr == FilePrefetch::Recent) fs.set_timing(2, 0);

        int bad = 0;
        for (int q = 0; q < P; ++q) {
            RadBatch b{};
            b.n_tok = 1;
            CHECK(fs.begin_pass(&b));
            /* A counted pass may be played from a tape, and names its hook ops: the pass's
             * first op, each trigger, the prefetch points with prefetch on; a whole pass may
             * not. Pass 0 has no counts reported yet only in the real engine; here the source
             * always has them. */
            CHECK_EQ(fs.tape_ok(), !md.whole);
            if (!md.whole) CHECK(fs.wants(0));                     /* the pass's first op */
            bool resync = false;
            CHECK_OK(fs.before_op(0, s, &resync));
            if (!md.whole) {
                CHECK(!fs.wants(0));                               /* ...and only then */
                CHECK(fs.wants(2));                                /* layer 0's trigger */
                CHECK_EQ(fs.wants(4), md.on);                      /* after layer 0's last op */
                CHECK(!fs.wants(3));                               /* layer 0's down GEMM */
                CHECK_EQ(fs.wants_after(3), md.pr == FilePrefetch::Recent);   /* timing only */
            }
            for (int l = 0; l < L; ++l) {
                CHECK_OK(fs.before_op(3 * l + 1, s, &resync));     /* attention */
                /* The router: this layer's counts, and (the source) the next layer's predicted
                 * ones -- right for A and every expert, wrong for B. */
                CHECK_OK(routes.set(l, *script[(size_t)q], s));
                if (l + 1 < L)
                    CHECK_OK(pred.set(l + 1, script[(size_t)q] == &B ? A : *script[(size_t)q], s));
                CHECK_OK(fs.before_op(3 * l + 2, s, &resync));     /* the trigger */
                for (int e : *script[(size_t)q]) {
                    if (!on_file[(size_t)l][(size_t)e]) continue;
                    for (rad_weight w : p.units[(size_t)unit[(size_t)l][(size_t)e]].weights)
                        if (!published_is(mv, w, want[w], s)) {
                            if (++bad <= 4)
                                fprintf(stderr, "  %s, pass %d: '%s' is not its native blocks\n",
                                        md.name, q, m.prog.weights[w].name.c_str());
                        }
                }
                CHECK_OK(fs.before_op(3 * l + 3, s, &resync));
                CHECK_OK(fs.after_op(3 * l + 3, s));
            }
            CHECK_OK(fs.end_pass(s));
        }
        CHECK_EQ(bad, 0);
        fs.set_tape(false);
        {
            RadBatch b{};
            b.n_tok = 1;
            CHECK(fs.begin_pass(&b));
            CHECK(!fs.tape_ok());                                  /* RADIANCE_FILE_TAPE=0 */
            CHECK_OK(fs.end_pass(s));
        }

        const FilePrefetchStats& st = fs.prefetch_stats();
        fprintf(stderr, "  %s: %s; %.3f GB read\n", md.name, st.report().c_str(),
                (double)mv.stats().ssd_bytes * 1e-9);
        if (md.whole) {
            whole_bytes = mv.stats().ssd_bytes;
            CHECK_EQ(st.sync, (uint64_t)0);             /* nothing counted */
            rad_stream_sync(mv.transfer_stream());
            rad_stream_destroy(s);
            continue;
        }
        if (!md.on) counted_bytes = mv.stats().ssd_bytes;
        CHECK_EQ(st.hits + st.wasted, st.prefetched);
        CHECK_EQ(st.hits + st.sync, routed_file);      /* every routed unit read exactly once */
        if (!md.on) {
            CHECK_EQ(st.prefetched, (uint64_t)0);
            CHECK_EQ(st.sync, routed_file);
        } else {
            CHECK(st.prefetched > 0);
            CHECK(st.hits > 0);
            CHECK(st.wasted > 0);                       /* pass 2 (B) mispredicts */
            CHECK(st.sync < routed_file);
        }
        rad_stream_sync(mv.transfer_stream());
        rad_stream_destroy(s);
    }
    /* Counted reads take only what routes: the script routes 6, 6, 6, 16 and 16 of 16 experts a
     * layer, so well under the whole reads' bytes. */
    CHECK(counted_bytes > 0);
    CHECK(counted_bytes * 10 < whole_bytes * 9);
    std::remove(path.c_str());
}

TEST(pool_staging_reads_predicted_pooled_experts_from_vram_with_the_same_bytes) {
    /* Four routed layers of sixteen experts with residents, pooled experts and file-tier ones;
     * five decode passes routing a scripted set; a router source that predicts it right on two
     * passes and wrong on one. Off, pool staging, and pool staging with the disk prefetch: at every
     * trigger each routed expert -- on the card, in the pool (its slot filled with its stored
     * form), staged, or read from the drive -- is published as its stored form; the staged copies
     * are released to their slots at the next layer; the counters add up. */
    Model m;
    const int E = 16, L = 4;
    build_routed(m, { gg::GGML_TYPE_IQ3_XXS, gg::GGML_TYPE_IQ2_XXS, gg::GGML_TYPE_IQ1_S,
                      gg::GGML_TYPE_IQ3_XXS }, E, 2048, 1024, true, /*attn=*/true);
    m.prog.meta.n_expert = E;
    m.prog.meta.n_expert_used = 6;
    const std::string path = own_file("filetier_stage_test.rad");
    std::map<rad_weight, std::vector<uint8_t>> want;
    if (!write_ggml_container(m, path, &want)) {
        std::remove(path.c_str());
        SKIP("the working directory has no O_DIRECT, or the container could not be written");
    }
    std::vector<RadFileProfile> prof;
    for (int l = 0; l < L; ++l)
        for (int e = 0; e < E; ++e)
            prof.push_back(RadFileProfile{ l, e, e < 4 ? 0.5f : e < 10 ? 0.1f : 0.01f, 0.0f });
    Config c = base_config();
    c.deterministic = true;
    c.weights_disk_tier = true;
    c.host_pool_mib = 1 << 14;
    c.vram_weights_mib = 1 << 14;
    int64_t widest = 0, layer_max = 0;
    {
        PlannerInput in{&m.prog, &c, 0, 1, prof.data(), (int64_t)prof.size()};
        in.file_relayout = true;
        Plan probe;
        CHECK_OK(Planner(in).plan(&probe));
        std::vector<int64_t> per((size_t)L, 0);
        for (const MoveUnit& mu : probe.units) {
            if (mu.expert < 0) continue;
            widest = std::max(widest, probe.classes[(size_t)mu.slab_class].stride);
            per[(size_t)mu.layer] += align_up(mu.bytes, RAD_ALIGN_UNIT);
        }
        for (int64_t b : per) layer_max = std::max(layer_max, b);
    }
    /* The card: the two buffers and a few residents; the pool: the reserve and about 16 units. */
    c.vram_weights_mib = (2 * layer_max + 4 * widest + 2 * MiB) / MiB + 1;
    c.host_pool_mib = (file_stage_reserve(widest, true) + 8 * widest) / MiB + 1;
    PlannerInput in{&m.prog, &c, 0, 1, prof.data(), (int64_t)prof.size()};
    in.file_relayout = true;
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    std::vector<std::vector<int32_t>> unit((size_t)L, std::vector<int32_t>((size_t)E, -1));
    int n_pool = 0, n_file = 0;
    for (int32_t u = 0; u < (int32_t)p.units.size(); ++u) {
        const MoveUnit& mu = p.units[(size_t)u];
        if (mu.expert < 0) continue;
        unit[(size_t)mu.layer][(size_t)mu.expert] = u;
        n_pool += mu.tier == Tier::HostPinned;
        n_file += mu.tier == Tier::SSD;
    }
    CHECK(n_pool > 0);
    CHECK(n_file > 0);

    /* Experts 0-3 are the popular ones (residents and pooled), the rest mostly on the drive. */
    const std::vector<int> A = { 0, 1, 5, 7, 9, 11 }, B = { 2, 3, 4, 6, 8, 10 };
    const std::vector<const std::vector<int>*> script = { &A, &A, &B, &A, &B };
    /* Staging that waits for its copies (the bytes of a staged unit), staging that drops late
     * copies (on the host backend the trigger comes before they land: the pool's bytes), both
     * with the disk prefetch on the I/O thread, and both on the issuing thread. */
    struct Mode { const char* name; bool stage, disk, drop, async; };
    const Mode modes[] = { { "off", false, false, true, true }, { "stage", true, false, false, true },
                           { "stage-drop", true, false, true, true },
                           { "both", true, true, false, true },
                           { "both-sync", true, true, false, false } };
    for (const Mode& md : modes) {
        Mover mv;
        MoverConfig mc;
        mc.container_path = path;
        mc.relay_threads = 4;
        CHECK_OK(mv.init(m.prog, p, mc));
        RadStream s = nullptr;
        CHECK_OK(rad_stream_create(&s, 0));
        CHECK_OK(mv.bind_compute_stream(s));
        /* The residents' and pooled units' slots hold their stored form, as the load leaves
         * them. */
        for (const MoveUnit& mu : p.units) {
            if (mu.expert < 0 || mu.tier == Tier::SSD) continue;
            for (rad_weight w : mu.weights) {
                const WeightSlot* sl = mv.residency()->lookup(w);
                REQUIRE(sl && sl->ptr);
                CHECK_OK(rad_memcpy_async(sl->ptr, want[w].data(), (int64_t)want[w].size(), s));
            }
        }
        CHECK_OK(rad_stream_sync(s));
        CountTable routes(L, E);
        IdTable pred(L, 8, E);
        FileStager fs;
        CHECK_OK(fs.init(m.prog, p, &mv, CountTable::get, &routes));
        FilePrefetch pf;
        pf.on = md.disk;
        pf.predictor = FilePrefetch::Router;
        pf.margin = 2;
        pf.stage_pool = md.stage;
        pf.stage_margin = 2;
        pf.min_hit = 0;
        pf.drop_late = md.drop;
        pf.async = md.async;
        fs.set_prefetch(pf, IdTable::get, &pred);
        int bad = 0;
        for (size_t q = 0; q < script.size(); ++q) {
            RadBatch b{};
            b.n_tok = 1;
            CHECK(fs.begin_pass(&b));
            bool resync = false;
            CHECK_OK(fs.before_op(0, s, &resync));
            for (int l = 0; l < L; ++l) {
                CHECK_OK(fs.before_op(3 * l + 1, s, &resync));
                CHECK_OK(routes.set(l, *script[q], s));
                /* Right on passes 0, 1 and 3, wrong (the other set) on 2 and 4. */
                if (l + 1 < L) CHECK_OK(pred.set(l + 1, (q == 2 || q == 4) ? A : *script[q], s));
                CHECK_OK(fs.before_op(3 * l + 2, s, &resync));
                for (int e : *script[q]) {
                    const int32_t u = unit[(size_t)l][(size_t)e];
                    for (rad_weight w : p.units[(size_t)u].weights)
                        if (!published_is(mv, w, want[w], s) && ++bad <= 4)
                            fprintf(stderr, "  %s pass %zu: '%s' (%s) is not its stored form\n",
                                    md.name, q, m.prog.weights[w].name.c_str(),
                                    tier_name(p.units[(size_t)u].tier));
                }
                CHECK_OK(fs.before_op(3 * l + 3, s, &resync));
            }
            CHECK_OK(fs.end_pass(s));
        }
        CHECK_EQ(bad, 0);
        /* Released: every pooled unit is published at its pool slot again. */
        for (const MoveUnit& mu : p.units)
            if (mu.expert >= 0 && mu.tier == Tier::HostPinned)
                for (rad_weight w : mu.weights) CHECK(published_is(mv, w, want[w], s));
        const FilePrefetchStats& st = fs.prefetch_stats();
        fprintf(stderr, "  %s: %s\n", md.name, st.report().c_str());
        CHECK_EQ(st.pool_hits + st.pool_wasted + st.pool_dropped, st.pool_staged);
        if (md.stage && !md.drop) {
            CHECK(st.pool_staged > 0);
            CHECK(st.pool_hits > 0);
            CHECK(st.pool_wasted > 0);
            CHECK_EQ(st.pool_dropped, (uint64_t)0);
        } else if (md.stage) {
            CHECK(st.pool_staged > 0);
        } else {
            CHECK_EQ(st.pool_staged, (uint64_t)0);
        }
        CHECK_EQ(st.prefetched > 0, md.disk);
        rad_stream_sync(mv.transfer_stream());
        rad_stream_destroy(s);
    }
    std::remove(path.c_str());
}

/* ================================================================== the number */

/* Read + relay throughput of the file stager for DeepSeek-V4.1-Flash's iq3_xxs experts at their
 * real shapes (gate_up [2 x 2304, 5120], down [5120, 2304]: 13.5 MB a unit), from a container in
 * the working directory, read with O_DIRECT, inline and on relay pools. Reports, never fails on
 * time. About 1.3 GB on disk, removed after. Run it where the model will live, e.g. from the build
 * directory on an NVMe drive: `filetier_relay_test perf_`. RAD_RELAY_BENCH_THREADS="1,2,4,8" picks
 * the counts. */
TEST(perf_relay_read_throughput_of_deepseek41_iq3_xxs_experts) {
    Model m;
    const int L = 4, E = 24;
    build_routed(m, { gg::GGML_TYPE_IQ3_XXS, gg::GGML_TYPE_IQ3_XXS, gg::GGML_TYPE_IQ3_XXS,
                      gg::GGML_TYPE_IQ3_XXS }, E, 5120, 2304);
    m.prog.meta.n_expert = E;
    m.prog.meta.n_expert_used = 6;
    const std::string path = own_file("filetier_relay_bench.rad");
    std::map<rad_weight, std::vector<uint8_t>> want;
    const auto tw = std::chrono::steady_clock::now();
    if (!write_ggml_container(m, path, &want)) {
        std::remove(path.c_str());
        SKIP("the working directory has no O_DIRECT, or the container could not be written");
    }
    fprintf(stderr, "  container %s written in %.1f s\n", path.c_str(),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count());

    /* One resident expert a layer; the rest of each layer on the file tier. */
    Config c = base_config();
    c.deterministic = true;
    c.weights_disk_tier = true;
    c.host_pool_mib = 1 << 14;
    c.vram_weights_mib = 1 << 15;
    int64_t widest = 0;
    {
        PlannerInput in{&m.prog, &c, 0, 1, nullptr, 0};
        in.file_relayout = true;
        Plan probe;
        CHECK_OK(Planner(in).plan(&probe));
        for (const MoveUnit& mu : probe.units)
            if (mu.expert >= 0) widest = std::max(widest, probe.classes[(size_t)mu.slab_class].stride);
    }
    c.vram_weights_mib = (1 * MiB + (2 * E + 2 + 1) * widest) / MiB + 1;
    c.host_pool_mib = file_stage_reserve(widest, true) / MiB + 1;
    PlannerInput in{&m.prog, &c, 0, 1, nullptr, 0};
    in.file_relayout = true;
    Plan p;
    CHECK_OK(Planner(in).plan(&p));
    std::vector<rad_weight> sample;          /* the first file-tier unit's weights a layer */
    std::vector<int> seen((size_t)L, 0);
    int64_t ssd_bytes = 0;
    for (const MoveUnit& mu : p.units) {
        if (mu.expert < 0 || mu.tier != Tier::SSD) continue;
        ssd_bytes += mu.bytes;
        if (!seen[(size_t)mu.layer]++)
            for (rad_weight w : mu.weights) sample.push_back(w);
    }
    CHECK(ssd_bytes > 0);
    fprintf(stderr, "  %d layers x %d experts, %.2f GB of stored form a pass on the file tier\n",
            L, E, (double)ssd_bytes * 1e-9);

    std::vector<int> counts = { 1, 2, 4, 8, 14 };
    if (const char* env = std::getenv("RAD_RELAY_BENCH_THREADS")) {
        counts.clear();
        for (const char* q = env; *q;) {
            const int n = std::atoi(q);
            if (n > 0) counts.push_back(n);
            while (*q && *q != ',') ++q;
            if (*q == ',') ++q;
        }
    }
    std::vector<std::pair<int, int>> arms;     /* threads, split (1 on, -1 off) */
    for (const int t : counts) {
        arms.push_back({ t, -1 });
        if (t > 1) arms.push_back({ t, 1 });
    }
    for (const auto& [threads, split] : arms) {
        Mover mv;
        MoverConfig mc;
        mc.container_path = path;
        mc.relay_threads = threads;
        mc.relay_split = split;
        CHECK_OK(mv.init(m.prog, p, mc));
        RadStream s = nullptr;
        CHECK_OK(rad_stream_create(&s, 0));
        CHECK_OK(mv.bind_compute_stream(s));
        FileStager fs;
        CHECK_OK(fs.init(m.prog, p, &mv));
        const int passes = 3;
        double best = 1e30;
        for (int pass = 0; pass < passes; ++pass) {
            const auto t0 = std::chrono::steady_clock::now();
            RadBatch b{};
            CHECK(fs.begin_pass(&b));
            bool resync = false;
            CHECK_OK(fs.before_op(0, s, &resync));
            for (int l = 0; l < L; ++l) {
                CHECK_OK(fs.before_op(2 * l + 1, s, &resync));
                CHECK_OK(fs.before_op(2 * l + 2, s, &resync));
            }
            CHECK_OK(fs.end_pass(s));
            rad_stream_sync(mv.transfer_stream());
            best = std::min(best, std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - t0).count());
        }
        /* The sample read back after a last read of its layer. */
        int ok = 0;
        {
            RadBatch b{};
            CHECK(fs.begin_pass(&b));
            bool resync = false;
            CHECK_OK(fs.before_op(0, s, &resync));
            CHECK_OK(fs.before_op(1, s, &resync));
            for (rad_weight w : sample)
                if (m.prog.weights[w].decl.group.layer == 0 && published_is(mv, w, want[w], s)) ++ok;
            CHECK_OK(fs.end_pass(s));
        }
        CHECK_EQ(ok, 2);
        const MoverStats st = mv.stats();
        fprintf(stderr, "  %2d thread(s)%s: read+relay %.2f GB/s (best of %d passes, %.3f s a pass); "
                "drive %.2f GB/s in preads; relay %.2f s host time, %.2f s waited on\n",
                threads, split > 0 ? " split" : "", (double)ssd_bytes / best * 1e-9, passes, best,
                st.ssd_read_ns ? (double)st.ssd_bytes / (double)st.ssd_read_ns : 0.0,
                (double)st.ssd_relay_ns * 1e-9, (double)st.ssd_relay_wait_ns * 1e-9);

        /* Decode's shape: a counted read of ONE routed file-tier expert a layer (another one each
         * pass, so nothing is still in a window), from its trigger to its copies landed -- the
         * latency the card waits behind at every routed layer with a miss. */
        {
            CountTable routes(L, E);
            FileStager fd;
            CHECK_OK(fd.init(m.prog, p, &mv, CountTable::get, &routes));
            std::vector<std::vector<int>> file_e((size_t)L);
            for (const MoveUnit& mu : p.units)
                if (mu.expert >= 0 && mu.tier == Tier::SSD) file_e[(size_t)mu.layer].push_back(mu.expert);
            double sum = 0;
            int n = 0;
            for (int pass = 0; pass < 8; ++pass) {
                RadBatch b{};
                b.n_tok = 1;
                CHECK(fd.begin_pass(&b));
                bool resync = false;
                CHECK_OK(fd.before_op(0, s, &resync));
                for (int l = 0; l < L; ++l) {
                    const std::vector<int>& fe = file_e[(size_t)l];
                    if (fe.empty()) continue;
                    CHECK_OK(routes.set(l, { fe[(size_t)pass % fe.size()] }, s));
                    const auto t0 = std::chrono::steady_clock::now();
                    CHECK_OK(fd.before_op(2 * l + 1, s, &resync));
                    rad_stream_sync(s);                     /* behind the copies' wait */
                    sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    ++n;
                    CHECK_OK(fd.before_op(2 * l + 2, s, &resync));
                }
                CHECK_OK(fd.end_pass(s));
            }
            if (n) fprintf(stderr, "  %2d thread(s)%s: one routed file-tier expert a layer: %.2f ms "
                           "from trigger to landed (%d reads)\n", threads,
                           split > 0 ? " split" : "", sum / n * 1e3, n);
        }
        rad_stream_sync(mv.transfer_stream());
        rad_stream_destroy(s);
    }
    std::remove(path.c_str());
}

RAD_TEST_MAIN()
