// Exact score selection. A thread owns up to 32 adjacent uint keys.
// One 1024-thread group per column or, with XTX_SLICE, per 32K slice.
// XTX_MERGE reads the same per-slice candidates as attn_topk_wide2.
// The first pass refines the common positive-f32 range. If the k-th
// key lies outside that range, all 32 bits are selected as usual.
#extension GL_KHR_shader_subgroup_shuffle : require
#include "common.glsl"
layout(local_size_x = 1024) in;

layout(push_constant, scalar) uniform P {
    U32Buf step;
    U32Buf score;
    U32Buf sel;
    U32Buf nsel;
    uint k;
    uint stride;
} p;

const uint SLICE = 32768u;
#ifdef XTX_MERGE
const uint MAXPER = 8u; // 16 slices of 512, 1024 threads
const uint K = 512u;

uint candidate(uint sco, uint i) {
    return sco + (i / K) * SLICE + i % K;
}
#else
const uint MAXPER = 32u;
#endif
shared uint hist[2048];
shared uint digit, left, count_at_digit;
shared uint wsum[32];

uint scan_excl(uint v) {
    uint inc = subgroupInclusiveAdd(v);
    if (gl_SubgroupInvocationID == 31u) wsum[gl_SubgroupID] = inc;
    barrier();
    uint w = wsum[gl_SubgroupInvocationID];
    uint prior = subgroupShuffle(subgroupExclusiveAdd(w), gl_SubgroupID);
    barrier();
    return prior + inc - v;
}

// Select the descending rank 'need', counting bins in pairs. A missing
// rank in the first pass implies the clamped low bucket (not counted).
void pick(uint lid, uint bins, uint need) {
    bool own = 2u * lid < bins;
    uint hi = own ? bins - 1u - 2u * lid : 1u;
    uint a = own ? hist[hi] : 0u;
    uint b = own ? hist[hi - 1u] : 0u;
    uint prior = scan_excl(a + b);
    if (prior < need && need <= prior + a + b) {
        bool high = prior + a >= need;
        digit = high ? hi : hi - 1u;
        left = need - prior - (high ? 0u : a);
        count_at_digit = high ? a : b;
    }
    barrier();
}

void main() {
    uint col = gl_WorkGroupID.x;
    uint lid = gl_LocalInvocationIndex;
    uint sb = gl_WorkGroupID.y * SLICE;
    uint sco = col * p.stride + sb;
    uint so = col * (p.k + 4u);
    uint visible = (p.step.v[0] + col + 1u) / 4u;
#ifdef XTX_MERGE
    // Omit empty slices and the padding of the last one. Among
    // tied keys all the real entries precede the padding.
    if (visible <= SLICE) {
        uint count = min(K, visible);
        if (lid < count)
            p.sel.v[so + lid] = visible <= K ? lid : p.score.v[sco + K + lid];
        if (lid == 0u) p.nsel.v[so] = count;
        return;
    }
    uint last = visible - 1u;
    uint nv = (last / SLICE) * K + min(K, last % SLICE + 1u);
#else
    uint nv = min(visible - min(visible, sb), SLICE);
    if (nv <= p.k) {
#ifdef XTX_SLICE
        // Preserve the merge ABI. All real candidates precede padding.
        if (lid < p.k) {
            if (lid >= nv) p.score.v[sco + lid] = 0u;
            p.score.v[sco + p.k + lid] = lid < nv ? sb + lid : 0xffffffffu;
        }
#else
        if (lid < nv) p.sel.v[so + lid] = lid;
        if (lid == 0u) p.nsel.v[so] = nv;
#endif
        return;
    }
#endif
    uint per = (nv + 1023u) / 1024u;
    uint b0 = min(lid * per, nv);
    uint n = min(b0 + per, nv) - b0;
    uint key[MAXPER];
#ifdef XTX_MERGE
    [[unroll]] for (uint j = 0u; j < MAXPER; j++)
        key[j] = j < per ? p.score.v[candidate(sco, min(b0 + j, nv - 1u))] : 0u;
#else
    [[unroll]] for (uint g = 0u; g < MAXPER; g += 8u) {
        if (g < per) {
            [[unroll]] for (uint j = g; j < g + 8u; j++)
                key[j] = p.score.v[sco + min(b0 + j, nv - 1u)];
        } else {
            [[unroll]] for (uint j = g; j < g + 8u; j++) key[j] = 0u;
        }
    }
#endif

    hist[lid] = 0u;
    hist[lid + 1024u] = 0u;
    if (lid == 0u) {
        digit = 0u;
        left = p.k;
        count_at_digit = 0u;
    }
    barrier();
    [[unroll]] for (uint j = 0u; j < MAXPER; j++) {
        uint bucket = clamp(key[j] >> 16u, 0x3c00u, 0x43ffu) - 0x3c00u;
        if (j < n && bucket != 0u) atomicAdd(hist[bucket], 1u);
    }
    barrier();
    pick(lid, 2048u, p.k);
    bool inner = digit != 0u && digit != 2047u;
    uint prefix = inner ? (digit + 0x3c00u) << 16u : 0u;
    uint mask = inner ? 0xffff0000u : 0u;
    uint need = inner ? left : p.k;
    uint count = inner ? count_at_digit : 0u;
    barrier();

    // If every key under a prefix is needed, use its lower endpoint.
    // The following compaction then keeps every matching key, including
    // the ones exactly equal to that endpoint.
    for (uint pass = inner ? 1u : 0u; pass < 3u && count != need; pass++) {
        uint shift = pass == 0u ? 21u : (pass == 1u ? (inner ? 8u : 10u) : 0u);
        uint bins = inner ? 256u : (pass == 2u ? 1024u : 2048u);
        hist[lid] = 0u;
        hist[lid + 1024u] = 0u;
        barrier();
        [[unroll]] for (uint j = 0u; j < MAXPER; j++)
            if (j < n && (key[j] & mask) == prefix)
                atomicAdd(hist[(key[j] >> shift) & (bins - 1u)], 1u);
        barrier();
        pick(lid, bins, need);
        prefix |= digit << shift;
        need = left;
        count = count_at_digit;
        mask |= (bins - 1u) << shift;
    }

    // One scan of two packed counts, each bounded by 32768. On ties
    // keep the lowest block indices. Emit in ascending block order.
    uint eq = 0u, gt = 0u;
    [[unroll]] for (uint j = 0u; j < MAXPER; j++) {
        eq |= uint(key[j] == prefix) << j;
        gt |= uint(key[j] > prefix) << j;
    }
    uint live = n == 32u ? 0xffffffffu : (1u << (n & 31u)) - 1u;
    eq &= live;
    gt &= live;
    uint equal = bitCount(eq);
    uint prior = scan_excl(equal | (uint(bitCount(gt)) << 16u));
    uint taken = min(prior & 0xffffu, need);
    uint off = (prior >> 16u) + taken;
    uint keep = gt | eq;
    if (need - taken < equal) {
        keep = gt;
        for (uint i = taken; i < need; i++) {
            keep |= eq & (-eq);
            eq &= eq - 1u;
        }
    }
    while (keep != 0u) {
        uint idx = b0 + uint(findLSB(keep));
#ifdef XTX_SLICE
        hist[off++] = idx;
#elif defined(XTX_MERGE)
        p.sel.v[so + off++] = p.score.v[candidate(sco, idx) + K];
#else
        p.sel.v[so + off++] = idx;
#endif
        keep &= keep - 1u;
    }
#ifdef XTX_SLICE
    // All reads must finish before overwriting the first 2k score words.
    barrier();
    uint idx = lid < p.k ? hist[lid] : 0u;
    uint value = lid < p.k ? p.score.v[sco + idx] : 0u;
    groupMemoryBarrier();
    barrier();
    if (lid < p.k) {
        p.score.v[sco + lid] = value;
        p.score.v[sco + p.k + lid] = sb + idx;
    }
#else
    if (lid == 0u) p.nsel.v[so] = p.k;
#endif
}
