// Window arguments and gate arithmetic for both wave32 schedules.
#include "common.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer V4Buf { vec4 v[]; };
layout(push_constant, scalar) uniform P {
    V4Buf s;        // f32[32 × 128 × 128]
    U32Buf step;    // u32[2] = columns of the previous window to commit (0..4)
    V4Buf qkv;      // f32[cols][8192] conv output of this window: q | k | v
    F32Buf ba;      // f32[cols][64]
    V4Buf st_qkv;   // f32[4][8192] conv output of the previous window
    F32Buf st_ba;   // f32[4][64]
    F32Buf dt_bias; // f32[32]
    F32Buf a;       // f32[32]
    F32Buf o;       // out f32[cols][4096]
    uint cols;
    uint pad;
} p;
void gate(F32Buf ba, uint col, uint j, out float beta, out float decay) {
    beta = 1.0 / (1.0 + exp(-ba.v[64u * col + j]));
    precise float sx = ba.v[64u * col + 32u + j] + p.dt_bias.v[j];
    precise float sp = sx > 20.0 ? sx : log(1.0 + exp(sx));
    decay = exp(sp * p.a.v[j]);
}
