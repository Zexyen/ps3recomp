#include "rsx_vertex_compact.h"
#include "rsx_commands.h"
#include "rsx_vertex_formats.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>
#if defined(__SSE4_1__) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
#include <cpuid.h>
#endif

static inline float rsx_compact_be_f32(const u8* p)
{
    u32 w;
    memcpy(&w, p, sizeof(w));
#if defined(__GNUC__) || defined(__clang__)
    w = __builtin_bswap32(w);
#else
    w = ((u32)p[0] << 24) | ((u32)p[1] << 16) | ((u32)p[2] << 8) | (u32)p[3];
#endif
    float f;
    memcpy(&f, &w, sizeof(f));
    return f;
}

static float s_rsx_f16_lut[65536];
static int   s_rsx_f16_lut_ready;

static void rsx_compact_init_f16_lut(void)
{
    for (u32 h = 0; h < 65536u; h++) {
        const u32 sign = (h >> 15) << 31;
        const u32 exp = (h >> 10) & 0x1Fu;
        const u32 man = h & 0x3FFu;
        u32 out;
        if (exp == 0) {   /* zero or denormal, exact as a float */
            const float v = (float)man * (1.0f / 16777216.0f);
            memcpy(&out, &v, sizeof(out));
            out |= sign;
        } else if (exp == 31)   /* a NaN comes out quiet, as from vcvtph2ps */
            out = sign | 0x7F800000u | (man << 13) | (man ? 0x00400000u : 0u);
        else
            out = sign | ((exp + 112u) << 23) | (man << 13);
        memcpy(&s_rsx_f16_lut[h], &out, sizeof(float));
    }
    s_rsx_f16_lut_ready = 1;
}

static inline float rsx_compact_be_f16(const u8* p)
{
    if (!s_rsx_f16_lut_ready) rsx_compact_init_f16_lut();
    const u16 h = (u16)((p[0] << 8) | p[1]);
    return s_rsx_f16_lut[h];
}

#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
/* CPUID by hand: __builtin_cpu_supports needs compiler-rt's __cpu_model, which
 * a clang-cl link does not bring in. AVX features also need the OS to save the
 * YMM registers (OSXSAVE, then XCR0 bits 1 and 2). */
#define RSX_CPU_FMA  1
#define RSX_CPU_F16C 2
#define RSX_CPU_AVX2 4
static int rsx_cpu_features(void)
{
    unsigned a, b, c, d, xcr0, hi;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1u << 27))) return 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0), "=d"(hi) : "c"(0));
    if ((xcr0 & 6u) != 6u) return 0;
    int f = ((c >> 12) & 1u ? RSX_CPU_FMA : 0) | ((c >> 29) & 1u ? RSX_CPU_F16C : 0);
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d) && ((b >> 5) & 1u)) f |= RSX_CPU_AVX2;
    return f;
}
static int rsx_has_f16c(void)
{
    static int s_f16c = -1;
    if (__builtin_expect(s_f16c < 0, 0))
        s_f16c = (rsx_cpu_features() & RSX_CPU_F16C) != 0;
    return s_f16c;
}
static int rsx_has_avx2(void)
{
    static int s_avx2 = -1;
    if (__builtin_expect(s_avx2 < 0, 0))
        s_avx2 = (rsx_cpu_features() & RSX_CPU_AVX2) != 0;
    return s_avx2;
}
static int rsx_has_avx2_fma(void)
{
    static int s_af = -1;
    if (__builtin_expect(s_af < 0, 0))
        s_af = (rsx_cpu_features() & (RSX_CPU_AVX2 | RSX_CPU_FMA)) == (RSX_CPU_AVX2 | RSX_CPU_FMA);
    return s_af;
}
/* 256-bit AVX2+FMA UNORM8x4: computes b * inv255 + b * rem255 (hi/lo split of
 * 1/255), verified bit-exact to IEEE-754 (float)b / 255.0f for all 256 byte
 * values 0..255 while replacing vdivps with full-rate vmulps+vfmadd231ps.
 * Unrolled 4 vertices per iteration to overlap gathered source loads. */
__attribute__((target("avx2,fma")))
static void rsx_fetch_unorm8_4_avx2_fma(
    const u8* base, u32 first, u32 fstride,
    const rsx_vertex_ref* refs, u32 count,
    u8* dst, u32 stride)
{
    const float inv255_f = 1.0f / 255.0f; /* 0x3B808081 */
    const float rem255_f = (float)((1.0 / 255.0) - (double)inv255_f); /* 0xAF7EFEFF */
    const __m256 v_inv = _mm256_set1_ps(inv255_f);
    const __m256 v_rem = _mm256_set1_ps(rem255_f);
    const u64 fstr = fstride;
    const size_t str = stride;
    u32 i = 0;
    for (; i + 4u <= count; i += 4u, dst += str * 4u) {
        const u32 el0 = (refs[i + 0u].vertex_id + refs[i + 0u].base_index) & 0x000FFFFFu;
        const u32 el1 = (refs[i + 1u].vertex_id + refs[i + 1u].base_index) & 0x000FFFFFu;
        const u32 el2 = (refs[i + 2u].vertex_id + refs[i + 2u].base_index) & 0x000FFFFFu;
        const u32 el3 = (refs[i + 3u].vertex_id + refs[i + 3u].base_index) & 0x000FFFFFu;
        u32 w0, w1, w2, w3;
        memcpy(&w0, base + (u64)(el0 - first) * fstr, 4);
        memcpy(&w1, base + (u64)(el1 - first) * fstr, 4);
        memcpy(&w2, base + (u64)(el2 - first) * fstr, 4);
        memcpy(&w3, base + (u64)(el3 - first) * fstr, 4);
        const u64 pair0 = (u64)w0 | ((u64)w1 << 32);
        const u64 pair1 = (u64)w2 | ((u64)w3 << 32);
        __m256 f8_0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)pair0)));
        __m256 f8_1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)pair1)));
        __m256 r8_0 = _mm256_fmadd_ps(f8_0, v_inv, _mm256_mul_ps(f8_0, v_rem));
        __m256 r8_1 = _mm256_fmadd_ps(f8_1, v_inv, _mm256_mul_ps(f8_1, v_rem));
        _mm_storeu_ps((float*)(dst + str * 0u), _mm256_castps256_ps128(r8_0));
        _mm_storeu_ps((float*)(dst + str * 1u), _mm256_extractf128_ps(r8_0, 1));
        _mm_storeu_ps((float*)(dst + str * 2u), _mm256_castps256_ps128(r8_1));
        _mm_storeu_ps((float*)(dst + str * 3u), _mm256_extractf128_ps(r8_1, 1));
    }
    for (; i + 2u <= count; i += 2u, dst += str * 2u) {
        const u32 el0 = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
        const u32 el1 = (refs[i + 1u].vertex_id + refs[i + 1u].base_index) & 0x000FFFFFu;
        u32 w0, w1;
        memcpy(&w0, base + (u64)(el0 - first) * fstr, 4);
        memcpy(&w1, base + (u64)(el1 - first) * fstr, 4);
        const u64 pair = (u64)w0 | ((u64)w1 << 32);
        __m256 f8 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)pair)));
        __m256 r8 = _mm256_fmadd_ps(f8, v_inv, _mm256_mul_ps(f8, v_rem));
        _mm_storeu_ps((float*)dst, _mm256_castps256_ps128(r8));
        _mm_storeu_ps((float*)(dst + str), _mm256_extractf128_ps(r8, 1));
    }
    if (i < count) {
        const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
        u32 w; memcpy(&w, base + (u64)(el - first) * fstr, 4);
        __m128 f4 = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)w)));
        __m128 r4 = _mm_fmadd_ps(f4, _mm256_castps256_ps128(v_inv),
                                 _mm_mul_ps(f4, _mm256_castps256_ps128(v_rem)));
        _mm_storeu_ps((float*)dst, r4);
    }
}
/* 256-bit AVX2+FMA SNORM16 (n=4 or n=2): s * inv32767 + s * rem32767 is
 * verified bit-exact to (float)s / 32767.0f for all 65,536 int16 values. */
__attribute__((target("avx2,fma")))
static void rsx_fetch_snorm16_avx2_fma(
    const u8* base, u32 first, u32 fstride,
    const rsx_vertex_ref* refs, u32 count,
    u8* dst, u32 stride, u32 n)
{
    const float inv32_f = 1.0f / 32767.0f;
    const float rem32_f = (float)((1.0 / 32767.0) - (double)inv32_f);
    const __m256 v_inv = _mm256_set1_ps(inv32_f);
    const __m256 v_rem = _mm256_set1_ps(rem32_f);
    const u64 fstr = fstride;
    const size_t str = stride;
    if (n == 4u) {
        const __m128i bswap16 = _mm_setr_epi8(1,0, 3,2, 5,4, 7,6, 9,8, 11,10, 13,12, 15,14);
        u32 i = 0;
        for (; i + 2u <= count; i += 2u, dst += str * 2u) {
            const u32 el0 = (refs[i + 0u].vertex_id + refs[i + 0u].base_index) & 0x000FFFFFu;
            const u32 el1 = (refs[i + 1u].vertex_id + refs[i + 1u].base_index) & 0x000FFFFFu;
            __m128i raw0 = _mm_loadl_epi64((const __m128i*)(base + (u64)(el0 - first) * fstr));
            __m128i raw1 = _mm_loadl_epi64((const __m128i*)(base + (u64)(el1 - first) * fstr));
            __m128i s8 = _mm_shuffle_epi8(_mm_unpacklo_epi64(raw0, raw1), bswap16);
            __m256 f8 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s8));
            __m256 r8 = _mm256_fmadd_ps(f8, v_inv, _mm256_mul_ps(f8, v_rem));
            _mm_storeu_ps((float*)dst, _mm256_castps256_ps128(r8));
            _mm_storeu_ps((float*)(dst + str), _mm256_extractf128_ps(r8, 1));
        }
        if (i < count) {
            const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
            __m128i s4 = _mm_shuffle_epi8(_mm_loadl_epi64((const __m128i*)(base + (u64)(el - first) * fstr)), bswap16);
            __m128 f4 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(s4));
            __m128 r4 = _mm_fmadd_ps(f4, _mm256_castps256_ps128(v_inv),
                                     _mm_mul_ps(f4, _mm256_castps256_ps128(v_rem)));
            _mm_storeu_ps((float*)dst, r4);
        }
    } else {
        const __m128i bswap16 = _mm_setr_epi8(1,0, 3,2, 5,4, 7,6, 9,8, 11,10, 13,12, 15,14);
        const __m128 zw_const = _mm_setr_ps(0.0f, 1.0f, 0.0f, 1.0f); /* (z, w) in either half */
        u32 i = 0;
        for (; i + 4u <= count; i += 4u, dst += str * 4u) {
            const u32 el0 = (refs[i + 0u].vertex_id + refs[i + 0u].base_index) & 0x000FFFFFu;
            const u32 el1 = (refs[i + 1u].vertex_id + refs[i + 1u].base_index) & 0x000FFFFFu;
            const u32 el2 = (refs[i + 2u].vertex_id + refs[i + 2u].base_index) & 0x000FFFFFu;
            const u32 el3 = (refs[i + 3u].vertex_id + refs[i + 3u].base_index) & 0x000FFFFFu;
            u32 w0, w1, w2, w3;
            memcpy(&w0, base + (u64)(el0 - first) * fstr, 4);
            memcpy(&w1, base + (u64)(el1 - first) * fstr, 4);
            memcpy(&w2, base + (u64)(el2 - first) * fstr, 4);
            memcpy(&w3, base + (u64)(el3 - first) * fstr, 4);
            __m128i raw = _mm_setr_epi32((int)w0, (int)w1, (int)w2, (int)w3);
            __m128i s8 = _mm_shuffle_epi8(raw, bswap16);
            __m256 f8 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s8));
            __m256 r8 = _mm256_fmadd_ps(f8, v_inv, _mm256_mul_ps(f8, v_rem));
            __m128 lo = _mm256_castps256_ps128(r8);
            __m128 hi = _mm256_extractf128_ps(r8, 1);
            _mm_storeu_ps((float*)(dst + str * 0u), _mm_movelh_ps(lo, zw_const));
            _mm_storeu_ps((float*)(dst + str * 1u), _mm_shuffle_ps(lo, zw_const, _MM_SHUFFLE(3, 2, 3, 2)));
            _mm_storeu_ps((float*)(dst + str * 2u), _mm_movelh_ps(hi, zw_const));
            _mm_storeu_ps((float*)(dst + str * 3u), _mm_shuffle_ps(hi, zw_const, _MM_SHUFFLE(3, 2, 3, 2)));
        }
        for (; i < count; i++, dst += str) {
            const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
            u32 w; memcpy(&w, base + (u64)(el - first) * fstr, 4);
            __m128i s = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)w), bswap16);
            __m128 f = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(s));
            __m128 r = _mm_fmadd_ps(f, _mm256_castps256_ps128(v_inv),
                                    _mm_mul_ps(f, _mm256_castps256_ps128(v_rem)));
            _mm_storeu_ps((float*)dst, _mm_movelh_ps(r, zw_const));
        }
    }
}
/* AVX2+FMA CMP32 (11/11/10-bit signed normalized): exact FMA for 1/1023 & 1/511. */
__attribute__((target("avx2,fma")))
static void rsx_fetch_cmp32_avx2_fma(
    const u8* base, u32 first, u32 fstride,
    const rsx_vertex_ref* refs, u32 count,
    u8* dst, u32 stride)
{
    const float i10 = 1.0f / 1023.0f, r10 = (float)((1.0 / 1023.0) - (double)i10);
    const float i9  = 1.0f / 511.0f,  r9  = (float)((1.0 / 511.0)  - (double)i9);
    const __m256 v_inv = _mm256_setr_ps(i10, i10, i9, 0.0f, i10, i10, i9, 0.0f);
    const __m256 v_rem = _mm256_setr_ps(r10, r10, r9, 0.0f, r10, r10, r9, 0.0f);
    const __m256 v_one = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f);
    const u64 fstr = fstride;
    const size_t str = stride;
    u32 i = 0;
    for (; i + 2u <= count; i += 2u, dst += str * 2u) {
        const u32 el0 = (refs[i + 0u].vertex_id + refs[i + 0u].base_index) & 0x000FFFFFu;
        const u32 el1 = (refs[i + 1u].vertex_id + refs[i + 1u].base_index) & 0x000FFFFFu;
        u32 w0, w1;
        memcpy(&w0, base + (u64)(el0 - first) * fstr, 4);
        memcpy(&w1, base + (u64)(el1 - first) * fstr, 4);
        w0 = __builtin_bswap32(w0);
        w1 = __builtin_bswap32(w1);
        __m256i iv = _mm256_setr_epi32(
            ((s32)(w0 << 21)) >> 21, ((s32)(w0 << 10)) >> 21, ((s32)w0) >> 22, 0,
            ((s32)(w1 << 21)) >> 21, ((s32)(w1 << 10)) >> 21, ((s32)w1) >> 22, 0);
        __m256 f8 = _mm256_cvtepi32_ps(iv);
        __m256 r8 = _mm256_add_ps(_mm256_fmadd_ps(f8, v_inv, _mm256_mul_ps(f8, v_rem)), v_one);
        _mm_storeu_ps((float*)dst, _mm256_castps256_ps128(r8));
        _mm_storeu_ps((float*)(dst + str), _mm256_extractf128_ps(r8, 1));
    }
    if (i < count) {
        const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
        u32 w; memcpy(&w, base + (u64)(el - first) * fstr, 4);
        w = __builtin_bswap32(w);
        __m128i iv = _mm_setr_epi32(((s32)(w << 21)) >> 21, ((s32)(w << 10)) >> 21, ((s32)w) >> 22, 0);
        __m128 f4 = _mm_cvtepi32_ps(iv);
        __m128 r4 = _mm_add_ps(_mm_fmadd_ps(f4, _mm256_castps256_ps128(v_inv),
                                            _mm_mul_ps(f4, _mm256_castps256_ps128(v_rem))),
                               _mm256_castps256_ps128(v_one));
        _mm_storeu_ps((float*)dst, r4);
    }
}
/* 256-bit AVX2 UNORM8x4 fallback when FMA is unavailable. */
__attribute__((target("avx2")))
static void rsx_fetch_unorm8_4_avx2(
    const u8* base, u32 first, u32 fstride,
    const rsx_vertex_ref* refs, u32 count,
    u8* dst, u32 stride)
{
    const __m256 div8 = _mm256_set1_ps(255.0f);
    u32 i = 0;
    for (; i + 2u <= count; i += 2u, dst += (size_t)stride * 2u) {
        const u32 el0 = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
        const u32 el1 = (refs[i + 1u].vertex_id + refs[i + 1u].base_index) & 0x000FFFFFu;
        u32 w0, w1;
        memcpy(&w0, base + (u64)(el0 - first) * fstride, 4);
        memcpy(&w1, base + (u64)(el1 - first) * fstride, 4);
        const u64 pair = (u64)w0 | ((u64)w1 << 32);
        __m256i i8 = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)pair));
        __m256 f8 = _mm256_div_ps(_mm256_cvtepi32_ps(i8), div8);
        _mm_storeu_ps((float*)dst, _mm256_castps256_ps128(f8));
        _mm_storeu_ps((float*)(dst + stride), _mm256_extractf128_ps(f8, 1));
    }
    if (i < count) {
        const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
        u32 w; memcpy(&w, base + (u64)(el - first) * fstride, 4);
        __m128 f = _mm_div_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)w))),
                              _mm256_castps256_ps128(div8));
        _mm_storeu_ps((float*)dst, f);
    }
}
__attribute__((target("ssse3,sse4.1,avx,avx2,f16c")))
static void rsx_fetch_half_f16c(
    const u8* base, u32 first, u32 fstride,
    const rsx_vertex_ref* refs, u32 count,
    u8* dst, u32 stride, u32 n)
{
    const __m128i bswap16 = _mm_setr_epi8(1,0, 3,2, 5,4, 7,6, 9,8, 11,10, 13,12, 15,14);
    const u64 fstr = fstride;
    const size_t str = stride;
    if (n == 2u) {
        const __m128 zw_const = _mm_setr_ps(0.0f, 1.0f, 0.0f, 1.0f); /* (z, w) in either half */
        u32 i = 0;
        for (; i + 4u <= count; i += 4u, dst += str * 4u) {
            const u32 el0 = (refs[i + 0u].vertex_id + refs[i + 0u].base_index) & 0x000FFFFFu;
            const u32 el1 = (refs[i + 1u].vertex_id + refs[i + 1u].base_index) & 0x000FFFFFu;
            const u32 el2 = (refs[i + 2u].vertex_id + refs[i + 2u].base_index) & 0x000FFFFFu;
            const u32 el3 = (refs[i + 3u].vertex_id + refs[i + 3u].base_index) & 0x000FFFFFu;
            u32 w0, w1, w2, w3;
            memcpy(&w0, base + (u64)(el0 - first) * fstr, 4);
            memcpy(&w1, base + (u64)(el1 - first) * fstr, 4);
            memcpy(&w2, base + (u64)(el2 - first) * fstr, 4);
            memcpy(&w3, base + (u64)(el3 - first) * fstr, 4);
            __m128i h8 = _mm_shuffle_epi8(_mm_setr_epi32((int)w0, (int)w1, (int)w2, (int)w3), bswap16);
            __m256 f8 = _mm256_cvtph_ps(h8);
            __m128 lo = _mm256_castps256_ps128(f8);
            __m128 hi = _mm256_extractf128_ps(f8, 1);
            _mm_storeu_ps((float*)(dst + str * 0u), _mm_movelh_ps(lo, zw_const));
            _mm_storeu_ps((float*)(dst + str * 1u), _mm_shuffle_ps(lo, zw_const, _MM_SHUFFLE(3, 2, 3, 2)));
            _mm_storeu_ps((float*)(dst + str * 2u), _mm_movelh_ps(hi, zw_const));
            _mm_storeu_ps((float*)(dst + str * 3u), _mm_shuffle_ps(hi, zw_const, _MM_SHUFFLE(3, 2, 3, 2)));
        }
        for (; i < count; i++, dst += str) {
            const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
            u32 w; memcpy(&w, base + (u64)(el - first) * fstr, 4);
            __m128i h = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)w), bswap16);
            _mm_storeu_ps((float*)dst, _mm_movelh_ps(_mm_cvtph_ps(h), zw_const));
        }
    } else if (n == 3u) {
        const __m128i bswap3 = _mm_setr_epi8(1,0, 3,2, 5,4, -1,-1, 9,8, 11,10, 13,12, -1,-1);
        const __m256 one_w = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f);
        u32 i = 0;
        for (; i + 2u <= count; i += 2u, dst += str * 2u) {
            const u32 el0 = (refs[i + 0u].vertex_id + refs[i + 0u].base_index) & 0x000FFFFFu;
            const u32 el1 = (refs[i + 1u].vertex_id + refs[i + 1u].base_index) & 0x000FFFFFu;
            const u8* s0 = base + (u64)(el0 - first) * fstr;
            const u8* s1 = base + (u64)(el1 - first) * fstr;
            u32 a0, b0; u16 a1, b1;
            memcpy(&a0, s0, 4); memcpy(&a1, s0 + 4, 2);
            memcpy(&b0, s1, 4); memcpy(&b1, s1 + 4, 2);
            u64 q0 = (u64)a0 | ((u64)a1 << 32);
            u64 q1 = (u64)b0 | ((u64)b1 << 32);
            __m128i h8 = _mm_shuffle_epi8(_mm_set_epi64x((long long)q1, (long long)q0), bswap3);
            __m256 f8 = _mm256_or_ps(_mm256_cvtph_ps(h8), one_w);
            _mm_storeu_ps((float*)dst, _mm256_castps256_ps128(f8));
            _mm_storeu_ps((float*)(dst + str), _mm256_extractf128_ps(f8, 1));
        }
        if (i < count) {
            const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
            const u8* src = base + (u64)(el - first) * fstr;
            u32 w0; u16 w1;
            memcpy(&w0, src, 4); memcpy(&w1, src + 4, 2);
            u64 q = (u64)w0 | ((u64)w1 << 32);
            __m128i h = _mm_shuffle_epi8(_mm_cvtsi64_si128((long long)q), bswap3);
            _mm_storeu_ps((float*)dst, _mm_or_ps(_mm_cvtph_ps(h), _mm256_castps256_ps128(one_w)));
        }
    } else {
        u32 i = 0;
        for (; i + 2u <= count; i += 2u, dst += str * 2u) {
            const u32 el0 = (refs[i + 0u].vertex_id + refs[i + 0u].base_index) & 0x000FFFFFu;
            const u32 el1 = (refs[i + 1u].vertex_id + refs[i + 1u].base_index) & 0x000FFFFFu;
            __m128i r0 = _mm_loadl_epi64((const __m128i*)(base + (u64)(el0 - first) * fstr));
            __m128i r1 = _mm_loadl_epi64((const __m128i*)(base + (u64)(el1 - first) * fstr));
            __m128i h8 = _mm_shuffle_epi8(_mm_unpacklo_epi64(r0, r1), bswap16);
            __m256 f8 = _mm256_cvtph_ps(h8);
            _mm_storeu_ps((float*)dst, _mm256_castps256_ps128(f8));
            _mm_storeu_ps((float*)(dst + str), _mm256_extractf128_ps(f8, 1));
        }
        if (i < count) {
            const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
            __m128i h = _mm_shuffle_epi8(_mm_loadl_epi64((const __m128i*)(base + (u64)(el - first) * fstr)), bswap16);
            _mm_storeu_ps((float*)dst, _mm_cvtph_ps(h));
        }
    }
}
#endif

int rsx_vertex_decode_element(
    u32 type, u32 size, const u8* source, float out[4])
{
    if (!source || !out)
        return 0;
    out[0] = out[1] = out[2] = 0.0f;
    out[3] = 1.0f;
    for (u32 component = 0; component < size && component < 4;
         component++) {
        switch (type) {
        case RSX_VTX_TYPE_FLOAT:
            out[component] = rsx_compact_be_f32(source + component * 4);
            break;
        case RSX_VTX_TYPE_HALF:
            out[component] = rsx_compact_be_f16(source + component * 2);
            break;
        case RSX_VTX_TYPE_UNORM8:
            out[component] = source[component] / 255.0f;
            break;
        case RSX_VTX_TYPE_UINT8:
            out[component] = (float)source[component];
            break;
        case RSX_VTX_TYPE_SNORM16: {
            const s16 value = (s16)(
                (source[component * 2] << 8) | source[component * 2 + 1]);
            out[component] = value / 32767.0f;
            break;
        }
        case RSX_VTX_TYPE_SINT16: {
            const s16 value = (s16)(
                (source[component * 2] << 8) | source[component * 2 + 1]);
            out[component] = (float)value;
            break;
        }
        case RSX_VTX_TYPE_CMP32: {
            const u32 word =
                ((u32)source[0] << 24) | ((u32)source[1] << 16) |
                ((u32)source[2] << 8) | (u32)source[3];
            s32 x = (s32)(word & 0x7FF);
            s32 y = (s32)((word >> 11) & 0x7FF);
            s32 z = (s32)((word >> 22) & 0x3FF);
            if (x & 0x400) x -= 0x800;
            if (y & 0x400) y -= 0x800;
            if (z & 0x200) z -= 0x400;
            out[0] = (float)x / 1023.0f;
            out[1] = (float)y / 1023.0f;
            out[2] = (float)z / 511.0f;
            out[3] = 1.0f;
            return 1;
        }
        default:
            return 0;
        }
    }
    return 1;
}

void rsx_vertex_layout_plan_init(
    rsx_vertex_layout_plan* plan, u32 input_mask)
{
    if (!plan)
        return;
    memset(plan, 0, sizeof(*plan));
    plan->mask = input_mask & 0xFFFFu;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++)
        plan->slot_by_attr[attr] = -1;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++) {
        if (!(plan->mask & (1u << attr)))
            continue;
        const u32 slot = plan->count++;
        plan->attrs[slot] = (u8)attr;
        plan->slot_by_attr[attr] = (s8)slot;
    }
    plan->stride = (u32)plan->count * 16u;
}

void rsx_vertex_fetch_default(const rsx_dispatch* rsx, u32 attr, float out[4])
{
    rsx_dsp_vertex_default(rsx, attr, out);
    if (attr != 3)
        return;
    const u32 base = (0x1C00u + attr * 0x10u) >> 2;
    const u32 written = rsx->seen[base] | rsx->seen[base + 1] |
        rsx->seen[base + 2] | rsx->seen[base + 3];
    /* Preserve the legacy white color fallback only for an unwritten
     * attribute. An explicit (0,0,0,1) is shader input, even when it equals
     * the hardware default; a shader may swizzle x into output alpha. */
    if (!written && out[0] == 0.0f && out[1] == 0.0f &&
        out[2] == 0.0f && out[3] == 1.0f)
        out[0] = out[1] = out[2] = 1.0f;
}

void rsx_vertex_fetch_plan_init(
    rsx_vertex_fetch_plan* plan, const rsx_dispatch* rsx,
    const rsx_vertex_layout_plan* layout,
    rsx_vertex_guest_ptr_fn guest_ptr, void* guest_user)
{
    if (!plan || !rsx || !layout)
        return;
    memset(plan, 0, sizeof(*plan));
    plan->layout = *layout;
    plan->base_offset = rsx_dsp_vertex_data_base_offset(rsx);
    plan->divider_mask = rsx_dsp_reg(rsx, 0x1FC0);
    plan->guest_ptr = guest_ptr;
    plan->guest_user = guest_user;
    for (u32 slot = 0; slot < layout->count; slot++) {
        const u32 attr = layout->attrs[slot];
        rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        rsx_dsp_get_vertex_attr(rsx, attr, &fetch->desc);
        fetch->elem_size =
            rsx_vertex_attrib_size(fetch->desc.type, fetch->desc.size);
        fetch->stride =
            fetch->desc.stride ? fetch->desc.stride : fetch->elem_size;
        rsx_vertex_fetch_default(rsx, attr, fetch->default_value);
    }
}

u32 rsx_vertex_inline_layout(
    const rsx_dispatch* rsx, u32 offsets[RSX_DSP_NUM_VERTEX_ATTR])
{
    u32 packed = 0, declared = 0;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++) {
        rsx_dsp_vertex_attr desc;
        rsx_dsp_get_vertex_attr(rsx, attr, &desc);
        if (offsets)
            offsets[attr] = packed;
        if (!desc.type || !desc.size)
            continue;
        packed += rsx_vertex_attrib_size(desc.type, desc.size);
        if (desc.stride > declared)
            declared = desc.stride;
    }
    return declared ? declared : packed;
}

void rsx_vertex_fetch_plan_set_inline(
    rsx_vertex_fetch_plan* plan, const rsx_dispatch* rsx,
    const u8* data, u32 bytes)
{
    if (!plan)
        return;
    plan->inline_data = NULL;
    plan->inline_bytes = 0;
    if (!data || !bytes || !rsx)
        return;
    plan->inline_stride = rsx_vertex_inline_layout(rsx, plan->inline_off);
    plan->inline_data = data;
    plan->inline_bytes = bytes;
}

void rsx_vertex_fetch_plan_prepare(
    rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* refs, u32 count)
{
    rsx_vertex_fetch_plan_prepare_range(plan, refs, count, 0, 0, 0);
}

void rsx_vertex_fetch_plan_prepare_range(
    rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* refs, u32 count,
    int have_plain_range, u32 plain_first_in, u32 plain_last_in)
{
    if (!plan)
        return;
    /* Ordinary per-vertex attributes (rsx_vertex_freq_plain) all span the same
     * elements: find them once for the draw instead of once per attribute.
     * The per-attribute walk was 2.2 ms of the RSX thread a frame in
     * inFAMOUS 2's New Marais. */
    int plain_known = have_plain_range != 0;
    u32 plain_first = plain_known ? plain_first_in : UINT_MAX;
    u32 plain_last = plain_known ? plain_last_in : 0;
    for (u32 slot = 0; slot < plan->layout.count; slot++) {
        const u32 attr = plan->layout.attrs[slot];
        rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        fetch->stable_base = NULL;
        fetch->stable_first = 0;
        fetch->stable_last = 0;
        if (!refs || !count ||
            !fetch->desc.type || !fetch->desc.size || !fetch->elem_size)
            continue;

        /* INLINE_ARRAY: the stream is already one contiguous, correctly
         * strided array per attribute, which is exactly what stable_base
         * describes -- so it needs no resolver and no bounds fallback, only
         * the right base. */
        if (plan->inline_data) {
            const u32 stride =
                plan->inline_stride ? plan->inline_stride : fetch->stride;
            const u32 off = plan->inline_off[attr];
            if (!stride || off + fetch->elem_size > stride)
                continue;
            const u32 verts = plan->inline_bytes / stride;
            if (!verts)
                continue;
            fetch->stride = stride;
            fetch->stable_base = plan->inline_data + off;
            fetch->stable_first = 0;
            fetch->stable_last = verts - 1;
            continue;
        }

        if (!plan->guest_ptr)
            continue;

        u32 first = UINT_MAX;
        u32 last = 0;
        if (rsx_vertex_freq_plain(fetch->desc.frequency,
                                  (plan->divider_mask >> attr) & 1u)) {
            if (!plain_known) {
                plain_known = 1;
                for (u32 i = 0; i < count; i++) {
                    const u32 element = rsx_vertex_element_index(
                        refs[i].vertex_id, refs[i].base_index, 0, 0);
                    if (element < plain_first) plain_first = element;
                    if (element > plain_last) plain_last = element;
                }
            }
            first = plain_first;
            last = plain_last;
        } else for (u32 i = 0; i < count; i++) {
            const u32 element = rsx_vertex_element_index(
                refs[i].vertex_id, refs[i].base_index,
                fetch->desc.frequency,
                (plan->divider_mask >> attr) & 1u);
            if (element < first) first = element;
            if (element > last) last = element;
        }

        const u64 prefix = rsx_dsp_resolve_vertex_offset(
            plan->base_offset, fetch->desc.offset);
        const u64 start = prefix + (u64)first * fetch->stride;
        const u64 end =
            prefix + (u64)last * fetch->stride + fetch->elem_size;
        if (start > UINT_MAX || end > 0x100000000ull || end <= start ||
            end - start > UINT_MAX)
            continue;

        const u8* base = plan->guest_ptr(
            plan->guest_user, fetch->desc.location, (u32)start,
            (u32)(end - start));
        if (!base)
            continue;
        fetch->stable_base = base;
        fetch->stable_first = first;
        fetch->stable_last = last;
    }
}

/* One attribute of one vertex, exactly as rsx_vertex_fetch_one does it. */
static int rsx_vertex_fetch_attr_value(
    const rsx_vertex_fetch_plan* plan, u32 attr,
    const rsx_vertex_ref* ref, float* value)
{
    const rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
    if (!fetch->desc.type || !fetch->desc.size) {
        memcpy(value, fetch->default_value, 16);
        return 1;
    }

    const u32 element = rsx_vertex_element_index(
        ref->vertex_id, ref->base_index, fetch->desc.frequency,
        (plan->divider_mask >> attr) & 1u);
    const u8* source = NULL;
    if (fetch->stable_base &&
        element >= fetch->stable_first && element <= fetch->stable_last) {
        source = fetch->stable_base +
            (u64)(element - fetch->stable_first) * fetch->stride;
    } else if (plan->inline_data) {
        /* An inline draw has no vertex array to fall back to: the array
         * offsets still hold whatever the last ordinary draw bound, and
         * reading them would feed this draw another mesh's vertices.
         * An attribute the stream does not supply gets its default,
         * which is what the hardware feeds. */
        source = NULL;
    } else if (plan->guest_ptr) {
        const u32 offset =
            rsx_dsp_resolve_vertex_offset(plan->base_offset,
                                          fetch->desc.offset) +
            element * fetch->stride;
        source = plan->guest_ptr(
            plan->guest_user, fetch->desc.location, offset,
            fetch->elem_size);
    }

    if (source && rsx_vertex_decode_element(
            fetch->desc.type, fetch->desc.size, source, value))
        return 1;
    if (attr == 0)
        return 0;
    memcpy(value, fetch->default_value, 16);
    return 1;
}

int rsx_vertex_fetch_one(
    const rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* ref, u8* out)
{
    if (!plan || !ref || (!out && plan->layout.stride))
        return 0;
    for (u32 slot = 0; slot < plan->layout.count; slot++)
        if (!rsx_vertex_fetch_attr_value(plan, plan->layout.attrs[slot], ref,
                                   (float*)(out + slot * 16u)))
            return 0;
    return 1;
}

/* The stable-range loop for one attribute and one vertex type: `decode`
 * reads `src` into `v` (pre-set to 0,0,0,1) for components c < n. Elements
 * outside the stable range take the one-vertex path. */
#define RSX_FETCH_LOOP(decode)                                                  \
    for (u32 i = 0; i < count; i++) {                                           \
        float* v = (float*)(out + (size_t)i * stride + slot * 16u);             \
        const u32 element = plain                                               \
            ? ((refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu)          \
            : rsx_vertex_element_index(refs[i].vertex_id, refs[i].base_index,   \
                                       fetch->desc.frequency, modulo);          \
        if (element - first > span) {                                          \
            if (!rsx_vertex_fetch_attr_value(plan, attr, &refs[i], v)) return 0;      \
            continue;                                                           \
        }                                                                       \
        const u8* src = base + (u64)(element - first) * fstride;                \
        v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;                                 \
        for (u32 c = 0; c < n; c++) { decode; }                                 \
    }

int rsx_vertex_fetch_many(
    const rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* refs, u32 count,
    u8* out)
{
    if (!plan || (!refs && count) || (!out && plan->layout.stride && count))
        return 0;
    const u32 stride = plan->layout.stride;
    for (u32 slot = 0; slot < plan->layout.count; slot++) {
        const u32 attr = plan->layout.attrs[slot];
        const rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        const u8* base = fetch->stable_base;
        const u32 type = fetch->desc.type;
        if (!type || !fetch->desc.size || !base ||
            type < RSX_VTX_TYPE_SNORM16 || type > RSX_VTX_TYPE_UINT8) {
            for (u32 i = 0; i < count; i++)
                if (!rsx_vertex_fetch_attr_value(plan, attr, &refs[i],
                        (float*)(out + (size_t)i * stride + slot * 16u)))
                    return 0;
            continue;
        }
        const u32 first = fetch->stable_first;
        const u32 span = fetch->stable_last - first;
        const u32 fstride = fetch->stride;
        const u32 modulo = (plan->divider_mask >> attr) & 1u;
        const int plain = rsx_vertex_freq_plain(fetch->desc.frequency, modulo);
        const int fast_plain = plain && !plan->inline_data;
        const u32 n = fetch->desc.size < 4 ? fetch->desc.size : 4;
        switch (type) {
        case RSX_VTX_TYPE_FLOAT:
            if (fast_plain && n == 3u) {
                u8* dst = out + slot * 16u;
#if defined(__SSE4_1__)
                const __m128i bswap32 = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, -1,-1,-1,-1);
                const __m128i one_w   = _mm_setr_epi32(0, 0, 0, 0x3F800000);
                if (fstride >= 16u) {
                    for (u32 i = 0; i < count; i++, dst += stride) {
                        const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                        __m128i v = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(base + (u64)(el - first) * fstride)), bswap32), one_w);
                        _mm_storeu_si128((__m128i*)dst, v);
                    }
                } else {
                    for (u32 i = 0; i < count; i++, dst += stride) {
                        const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                        const u8* src = base + (u64)(el - first) * fstride;
                        __m128i lo = _mm_loadl_epi64((const __m128i*)src);
                        u32 w2; memcpy(&w2, src + 8, 4);
                        __m128i v3 = _mm_or_si128(_mm_shuffle_epi8(_mm_insert_epi32(lo, (int)w2, 2), bswap32), one_w);
                        _mm_storeu_si128((__m128i*)dst, v3);
                    }
                }
#else
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    float* v = (float*)dst;
                    v[0] = rsx_compact_be_f32(src);
                    v[1] = rsx_compact_be_f32(src + 4);
                    v[2] = rsx_compact_be_f32(src + 8);
                    v[3] = 1.0f;
                }
#endif
            } else if (fast_plain && n == 4u) {
                u8* dst = out + slot * 16u;
#if defined(__SSE4_1__)
                const __m128i bswap32 = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    __m128i v4 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)src), bswap32);
                    _mm_storeu_si128((__m128i*)dst, v4);
                }
#else
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    float* v = (float*)dst;
                    v[0] = rsx_compact_be_f32(src);
                    v[1] = rsx_compact_be_f32(src + 4);
                    v[2] = rsx_compact_be_f32(src + 8);
                    v[3] = rsx_compact_be_f32(src + 12);
                }
#endif
            } else if (fast_plain && n == 2u) {
                u8* dst = out + slot * 16u;
#if defined(__SSE4_1__)
                const __m128i bswap32 = _mm_setr_epi8(3,2,1,0, 7,6,5,4, -1,-1,-1,-1, -1,-1,-1,-1);
                const __m128i one_w   = _mm_setr_epi32(0, 0, 0, 0x3F800000);
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    __m128i v2 = _mm_or_si128(_mm_shuffle_epi8(_mm_loadl_epi64((const __m128i*)src), bswap32), one_w);
                    _mm_storeu_si128((__m128i*)dst, v2);
                }
#else
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    float* v = (float*)dst;
                    v[0] = rsx_compact_be_f32(src);
                    v[1] = rsx_compact_be_f32(src + 4);
                    v[2] = 0.0f;
                    v[3] = 1.0f;
                }
#endif
            } else {
                RSX_FETCH_LOOP(v[c] = rsx_compact_be_f32(src + c * 4))
            }
            break;
        case RSX_VTX_TYPE_HALF:
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
            if (fast_plain && n >= 2u && rsx_has_f16c() && rsx_has_avx2()) {
                rsx_fetch_half_f16c(base, first, fstride, refs, count,
                                    out + slot * 16u, stride, n);
                break;
            }
#endif
            if (!s_rsx_f16_lut_ready) rsx_compact_init_f16_lut();
            if (fast_plain && n == 2u) {
                u8* dst = out + slot * 16u;
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    float* v = (float*)dst;
                    v[0] = s_rsx_f16_lut[(u16)((src[0] << 8) | src[1])];
                    v[1] = s_rsx_f16_lut[(u16)((src[2] << 8) | src[3])];
                    v[2] = 0.0f;
                    v[3] = 1.0f;
                }
            } else if (fast_plain && n == 3u) {
                u8* dst = out + slot * 16u;
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    float* v = (float*)dst;
                    v[0] = s_rsx_f16_lut[(u16)((src[0] << 8) | src[1])];
                    v[1] = s_rsx_f16_lut[(u16)((src[2] << 8) | src[3])];
                    v[2] = s_rsx_f16_lut[(u16)((src[4] << 8) | src[5])];
                    v[3] = 1.0f;
                }
            } else if (fast_plain && n == 4u) {
                u8* dst = out + slot * 16u;
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    float* v = (float*)dst;
                    v[0] = s_rsx_f16_lut[(u16)((src[0] << 8) | src[1])];
                    v[1] = s_rsx_f16_lut[(u16)((src[2] << 8) | src[3])];
                    v[2] = s_rsx_f16_lut[(u16)((src[4] << 8) | src[5])];
                    v[3] = s_rsx_f16_lut[(u16)((src[6] << 8) | src[7])];
                }
            } else {
                RSX_FETCH_LOOP(v[c] = s_rsx_f16_lut[(u16)((src[c * 2] << 8) | src[c * 2 + 1])])
            }
            break;
        case RSX_VTX_TYPE_UNORM8:
            if (fast_plain && n == 4u) {
                u8* dst = out + slot * 16u;
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
                if (count >= 2u) {
                    if (rsx_has_avx2_fma()) {
                        rsx_fetch_unorm8_4_avx2_fma(base, first, fstride, refs, count, dst, stride);
                        break;
                    }
                    if (rsx_has_avx2()) {
                        rsx_fetch_unorm8_4_avx2(base, first, fstride, refs, count, dst, stride);
                        break;
                    }
                }
#endif
#if defined(__SSE4_1__)
                const __m128 divisor = _mm_set1_ps(255.0f);
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    u32 w; memcpy(&w, src, 4);
                    __m128 f = _mm_div_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)w))), divisor);
                    _mm_storeu_ps((float*)dst, f);
                }
#else
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    float* v = (float*)dst;
                    v[0] = (float)src[0] / 255.0f;
                    v[1] = (float)src[1] / 255.0f;
                    v[2] = (float)src[2] / 255.0f;
                    v[3] = (float)src[3] / 255.0f;
                }
#endif
            } else {
                RSX_FETCH_LOOP(v[c] = (float)src[c] / 255.0f)
            }
            break;
        case RSX_VTX_TYPE_UINT8:
            if (fast_plain && n == 4u) {
                u8* dst = out + slot * 16u;
#if defined(__SSE4_1__)
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    u32 w; memcpy(&w, src, 4);
                    _mm_storeu_ps((float*)dst, _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)w))));
                }
#else
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    float* v = (float*)dst;
                    v[0] = (float)src[0];
                    v[1] = (float)src[1];
                    v[2] = (float)src[2];
                    v[3] = (float)src[3];
                }
#endif
            } else {
                RSX_FETCH_LOOP(v[c] = (float)src[c])
            }
            break;
        case RSX_VTX_TYPE_SNORM16:
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
            if (fast_plain && (n == 4u || n == 2u) && count >= 2u && rsx_has_avx2_fma()) {
                rsx_fetch_snorm16_avx2_fma(base, first, fstride, refs, count,
                                           out + slot * 16u, stride, n);
                break;
            }
#endif
            if (fast_plain && n == 4u) {
                u8* dst = out + slot * 16u;
#if defined(__SSE4_1__)
                const __m128i bswap16 = _mm_setr_epi8(1,0, 3,2, 5,4, 7,6, -1,-1,-1,-1,-1,-1,-1,-1);
                const __m128 divisor = _mm_set1_ps(32767.0f);
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    __m128i s = _mm_shuffle_epi8(_mm_loadl_epi64((const __m128i*)src), bswap16);
                    _mm_storeu_ps((float*)dst, _mm_div_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(s)), divisor));
                }
#else
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    float* v = (float*)dst;
                    v[0] = (float)(s16)((src[0] << 8) | src[1]) / 32767.0f;
                    v[1] = (float)(s16)((src[2] << 8) | src[3]) / 32767.0f;
                    v[2] = (float)(s16)((src[4] << 8) | src[5]) / 32767.0f;
                    v[3] = (float)(s16)((src[6] << 8) | src[7]) / 32767.0f;
                }
#endif
            } else if (fast_plain && n == 2u) {
                u8* dst = out + slot * 16u;
#if defined(__SSE4_1__)
                const __m128i bswap16 = _mm_setr_epi8(1,0, 3,2, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1);
                const __m128  divisor = _mm_setr_ps(32767.0f, 32767.0f, 1.0f, 1.0f);
                const __m128  one_w   = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    u32 w; memcpy(&w, src, 4);
                    __m128i s = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)w), bswap16);
                    __m128 f = _mm_add_ps(_mm_div_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(s)), divisor), one_w);
                    _mm_storeu_ps((float*)dst, f);
                }
#else
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    float* v = (float*)dst;
                    v[0] = (float)(s16)((src[0] << 8) | src[1]) / 32767.0f;
                    v[1] = (float)(s16)((src[2] << 8) | src[3]) / 32767.0f;
                    v[2] = 0.0f;
                    v[3] = 1.0f;
                }
#endif
            } else {
                RSX_FETCH_LOOP(v[c] = (float)(s16)((src[c * 2] << 8) | src[c * 2 + 1]) / 32767.0f)
            }
            break;
        case RSX_VTX_TYPE_SINT16:
            if (fast_plain && n == 4u) {
                u8* dst = out + slot * 16u;
#if defined(__SSE4_1__)
                const __m128i bswap16 = _mm_setr_epi8(1,0, 3,2, 5,4, 7,6, -1,-1,-1,-1,-1,-1,-1,-1);
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    __m128i s = _mm_shuffle_epi8(_mm_loadl_epi64((const __m128i*)src), bswap16);
                    _mm_storeu_ps((float*)dst, _mm_cvtepi32_ps(_mm_cvtepi16_epi32(s)));
                }
#else
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    float* v = (float*)dst;
                    v[0] = (float)(s16)((src[0] << 8) | src[1]);
                    v[1] = (float)(s16)((src[2] << 8) | src[3]);
                    v[2] = (float)(s16)((src[4] << 8) | src[5]);
                    v[3] = (float)(s16)((src[6] << 8) | src[7]);
                }
#endif
            } else if (fast_plain && n == 3u) {
                u8* dst = out + slot * 16u;
#if defined(__SSE4_1__)
                const __m128i bswap16 = _mm_setr_epi8(1,0, 3,2, 5,4, -1,-1, -1,-1,-1,-1,-1,-1,-1,-1);
                const __m128i one_w   = _mm_setr_epi32(0, 0, 0, 0x3F800000);
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    u32 w0; u16 w1;
                    memcpy(&w0, src, 4); memcpy(&w1, src + 4, 2);
                    u64 q = (u64)w0 | ((u64)w1 << 32);
                    __m128i s = _mm_shuffle_epi8(_mm_cvtsi64_si128((long long)q), bswap16);
                    __m128 f = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(s));
                    _mm_storeu_si128((__m128i*)dst, _mm_or_si128(_mm_castps_si128(f), one_w));
                }
#else
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    float* v = (float*)dst;
                    v[0] = (float)(s16)((src[0] << 8) | src[1]);
                    v[1] = (float)(s16)((src[2] << 8) | src[3]);
                    v[2] = (float)(s16)((src[4] << 8) | src[5]);
                    v[3] = 1.0f;
                }
#endif
            } else if (fast_plain && n == 2u) {
                u8* dst = out + slot * 16u;
#if defined(__SSE4_1__)
                const __m128i bswap16 = _mm_setr_epi8(1,0, 3,2, -1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1);
                const __m128i one_w   = _mm_setr_epi32(0, 0, 0, 0x3F800000);
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    u32 w; memcpy(&w, src, 4);
                    __m128i s = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)w), bswap16);
                    __m128 f = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(s));
                    _mm_storeu_si128((__m128i*)dst, _mm_or_si128(_mm_castps_si128(f), one_w));
                }
#else
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    float* v = (float*)dst;
                    v[0] = (float)(s16)((src[0] << 8) | src[1]);
                    v[1] = (float)(s16)((src[2] << 8) | src[3]);
                    v[2] = 0.0f;
                    v[3] = 1.0f;
                }
#endif
            } else {
                RSX_FETCH_LOOP(v[c] = (float)(s16)((src[c * 2] << 8) | src[c * 2 + 1]))
            }
            break;
        case RSX_VTX_TYPE_CMP32:
            if (fast_plain) {
                u8* dst = out + slot * 16u;
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
                if (count >= 2u && rsx_has_avx2_fma()) {
                    rsx_fetch_cmp32_avx2_fma(base, first, fstride, refs, count, dst, stride);
                    break;
                }
#endif
#if defined(__SSE4_1__)
                const __m128 divisor = _mm_setr_ps(1023.0f, 1023.0f, 511.0f, 1.0f);
                const __m128 one_w   = _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f);
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    u32 word;
                    memcpy(&word, src, 4);
#if defined(__GNUC__) || defined(__clang__)
                    word = __builtin_bswap32(word);
#else
                    word = ((u32)src[0] << 24) | ((u32)src[1] << 16) | ((u32)src[2] << 8) | (u32)src[3];
#endif
                    const s32 x = ((s32)(word << 21)) >> 21;
                    const s32 y = ((s32)(word << 10)) >> 21;
                    const s32 z = ((s32)word) >> 22;
                    __m128i iv = _mm_setr_epi32(x, y, z, 0);
                    _mm_storeu_ps((float*)dst, _mm_add_ps(_mm_div_ps(_mm_cvtepi32_ps(iv), divisor), one_w));
                }
#else
                for (u32 i = 0; i < count; i++, dst += stride) {
                    const u32 el = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                    const u8* src = base + (u64)(el - first) * fstride;
                    u32 word;
                    memcpy(&word, src, 4);
#if defined(__GNUC__) || defined(__clang__)
                    word = __builtin_bswap32(word);
#else
                    word = ((u32)src[0] << 24) | ((u32)src[1] << 16) | ((u32)src[2] << 8) | (u32)src[3];
#endif
                    const s32 x = ((s32)(word << 21)) >> 21;
                    const s32 y = ((s32)(word << 10)) >> 21;
                    const s32 z = ((s32)word) >> 22;
                    float* v = (float*)dst;
                    v[0] = (float)x / 1023.0f;
                    v[1] = (float)y / 1023.0f;
                    v[2] = (float)z / 511.0f;
                    v[3] = 1.0f;
                }
#endif
            } else {
                for (u32 i = 0; i < count; i++) {
                    float* v = (float*)(out + (size_t)i * stride + slot * 16u);
                    const u32 element = plain
                        ? ((refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu)
                        : rsx_vertex_element_index(refs[i].vertex_id, refs[i].base_index,
                                                   fetch->desc.frequency, modulo);
                    if (element - first > span) {
                        if (!rsx_vertex_fetch_attr_value(plan, attr, &refs[i], v)) return 0;
                        continue;
                    }
                    const u8* src = base + (u64)(element - first) * fstride;
                    u32 word;
                    memcpy(&word, src, 4);
#if defined(__GNUC__) || defined(__clang__)
                    word = __builtin_bswap32(word);
#else
                    word = ((u32)src[0] << 24) | ((u32)src[1] << 16) | ((u32)src[2] << 8) | (u32)src[3];
#endif
                    const s32 x = ((s32)(word << 21)) >> 21;
                    const s32 y = ((s32)(word << 10)) >> 21;
                    const s32 z = ((s32)word) >> 22;
                    v[0] = (float)x / 1023.0f;
                    v[1] = (float)y / 1023.0f;
                    v[2] = (float)z / 511.0f;
                    v[3] = 1.0f;
                }
            }
            break;
        default:
            for (u32 i = 0; i < count; i++)
                if (!rsx_vertex_fetch_attr_value(plan, attr, &refs[i],
                        (float*)(out + (size_t)i * stride + slot * 16u)))
                    return 0;
            break;
        }
    }
    return 1;
}
#undef RSX_FETCH_LOOP

static u64 rsx_vertex_remap_hash(u64 value)
{
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdull;
    value ^= value >> 33;
    value *= 0xc4ceb9fe1a85ec53ull;
    value ^= value >> 33;
    return value;
}

int rsx_vertex_remap_build(
    rsx_vertex_remap* remap, rsx_vertex_ref* refs, u32 count,
    u32* unique_count)
{
    if (!remap || (!refs && count) || !unique_count)
        return 0;
    *unique_count = count;
    if (!count)
        return 1;

    if (count > remap->occurrence_capacity) {
        u32* occurrences = (u32*)realloc(
            remap->occurrence_to_unique, (size_t)count * sizeof(u32));
        if (!occurrences)
            return 0;
        remap->occurrence_to_unique = occurrences;
        remap->occurrence_capacity = count;
    }

    /* Fast single-pass direct-indexed path for compact local vertex indices
     * (the 99% case on Edge Geometry / standard indexed meshes): constant
     * base_index and all vertex_ids < 16384 avoid 64-bit hash multiplies and
     * L2 cache misses. Speculatively executes in one pass and only falls back
     * to the hash table if an out-of-range vid or differing base_index appears
     * (restoring refs[] from occurrence_to_unique before fallback). */
    {
        static u32 s_dir_gen[16384];
        static u32 s_dir_val[16384];
        static u32 s_dir_cur = 0;
        if (++s_dir_cur == 0u) {
            memset(s_dir_gen, 0, sizeof(s_dir_gen));
            s_dir_cur = 1u;
        }
        const u32 base0 = refs[0].base_index;
        const u32 gen = s_dir_cur;
        u32* occ = remap->occurrence_to_unique;
        u32 unique = 0;
        u32 i = 0;
        for (; i < count; i++) {
            const u32 vid = refs[i].vertex_id;
            if (__builtin_expect(refs[i].base_index != base0 || vid >= 16384u, 0))
                break;
            if (s_dir_gen[vid] != gen) {
                s_dir_gen[vid] = gen;
                s_dir_val[vid] = unique;
                refs[unique].vertex_id = vid;
                refs[unique].base_index = base0;
                occ[i] = unique++;
            } else {
                occ[i] = s_dir_val[vid];
            }
        }
        if (__builtin_expect(i == count, 1)) {
            *unique_count = unique;
            return 1;
        }
        /* Rare fallback: restore compacted prefix refs[0..i-1] back to original
         * order using occ[] and unique refs[0..unique-1]. Walk backward so we
         * never overwrite a unique entry before reading it (occ[k] <= k). */
        for (u32 k = i; k-- > 0;) {
            refs[k] = refs[occ[k]];
        }
    }

    if (count > UINT_MAX / 2u)
        return 0;
    u32 slot_capacity = 16u;
    const u32 required_slots = count * 2u;
    while (slot_capacity < required_slots) {
        if (slot_capacity > UINT_MAX / 2u)
            return 0;
        slot_capacity *= 2u;
    }
    if (slot_capacity > remap->slot_capacity) {
        rsx_vertex_remap_slot* slots = (rsx_vertex_remap_slot*)realloc(
            remap->slots, (size_t)slot_capacity * sizeof(*slots));
        if (!slots)
            return 0;
        remap->slots = slots;
        remap->slot_capacity = slot_capacity;
        memset(remap->slots, 0,
               (size_t)remap->slot_capacity * sizeof(*remap->slots));
        remap->generation = 1u;
    } else {
        remap->generation++;
        if (!remap->generation) {
            memset(remap->slots, 0,
                   (size_t)remap->slot_capacity * sizeof(*remap->slots));
            remap->generation = 1u;
        }
    }

    u32 unique = 0;
    const u32 mask = remap->slot_capacity - 1u;
    for (u32 occurrence = 0; occurrence < count; occurrence++) {
        const rsx_vertex_ref ref = refs[occurrence];
        const u64 key = ((u64)ref.base_index << 32) | ref.vertex_id;
        u32 slot_index = (u32)rsx_vertex_remap_hash(key) & mask;
        for (;;) {
            rsx_vertex_remap_slot* slot = &remap->slots[slot_index];
            if (slot->generation != remap->generation) {
                slot->key = key;
                slot->value = unique;
                slot->generation = remap->generation;
                refs[unique] = ref;
                remap->occurrence_to_unique[occurrence] = unique;
                unique++;
                break;
            }
            if (slot->key == key) {
                remap->occurrence_to_unique[occurrence] = slot->value;
                break;
            }
            slot_index = (slot_index + 1u) & mask;
        }
    }
    *unique_count = unique;
    return 1;
}

u32 rsx_vertex_remap_index(
    const rsx_vertex_remap* remap, u32 occurrence)
{
    return remap && occurrence < remap->occurrence_capacity
        ? remap->occurrence_to_unique[occurrence] : occurrence;
}

void rsx_vertex_remap_destroy(rsx_vertex_remap* remap)
{
    if (!remap)
        return;
    free(remap->occurrence_to_unique);
    free(remap->slots);
    memset(remap, 0, sizeof(*remap));
}

int rsx_vertex_topology_plan(
    u32 primitive, int refs_remapped, int* indexed)
{
    if (!indexed)
        return 0;
    switch (primitive) {
    case RSX_PRIMITIVE_TRIANGLES:
        *indexed = refs_remapped != 0;
        return 1;
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_QUADS:
        *indexed = 1;
        return 1;
    default:
        *indexed = 0;
        return 0;
    }
}
