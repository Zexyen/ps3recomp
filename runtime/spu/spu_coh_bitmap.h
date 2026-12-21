/*
 * ps3recomp - the SPU reserved-line bitmap, for inline store paths
 *
 * Every guest store asks whether an SPU has reserved its 128-byte line
 * (spu_coherency.h). The PPU store paths test the bitmap here, inline, rather
 * than through a call into spu_coherency.c.
 *
 * g_spu_coh_bits is NULL until an SPU reserves its first line, so a title that
 * runs no SPU code pays one load and branch per store. It is one merged
 * definition per program (selectany / weak): a target that links the store
 * paths without spu_coherency.c, such as the PPU loader fixtures, sees NULL
 * and never a reserved line.
 */

#ifndef SPU_COH_BITMAP_H
#define SPU_COH_BITMAP_H

#include <stdint.h>
#include <string.h>

/* selectany (a COMDAT "any": one definition kept, every object sees the same
 * variable) under MSVC and MinGW. MinGW's weak definition is a PE weak external
 * whose default is a per-object `.weak.<name>.<object>` symbol; linking C++
 * objects that reach it through the .refptr indirection ended with the symbol
 * undefined. */
#if defined(_MSC_VER) || defined(__MINGW32__)
#  define SPU_COH_SHARED __declspec(selectany)
#else
#  define SPU_COH_SHARED __attribute__((weak))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define SPU_COH_LINE_SHIFT  7   /* 128-byte lines */

/* One bit per line over the 32-bit guest address space; spu_coherency.c
 * publishes it on the first reservation and only ever sets bits. */
SPU_COH_SHARED const unsigned char* g_spu_coh_bits = 0;

static inline int spu_coh_line_reserved(uint32_t addr)
{
    const unsigned char* bits = g_spu_coh_bits;
    if (!bits) return 0;
    const uint32_t line = addr >> SPU_COH_LINE_SHIFT;
    return (bits[line >> 3] >> (line & 7)) & 1;
}

static inline int spu_coh_span_reserved(uint32_t a0, uint32_t a1)
{
    const unsigned char* bits = g_spu_coh_bits;
    if (!bits) return 0;
    const uint32_t l0 = a0 >> SPU_COH_LINE_SHIFT;
    const uint32_t l1 = a1 >> SPU_COH_LINE_SHIFT;
    const uint32_t b0 = l0 >> 3;
    const uint32_t b1 = l1 >> 3;
    if (b0 == b1) {
        const unsigned mask = ((1u << (l1 - l0 + 1u)) - 1u) << (l0 & 7u);
        return (bits[b0] & mask) != 0;
    }
    if (bits[b0] & (0xFFu << (l0 & 7u))) return 1;
    for (uint32_t b = b0 + 1u; b < b1; ++b)
        if (bits[b]) return 1;
    if (bits[b1] & ((1u << ((l1 & 7u) + 1u)) - 1u)) return 1;
    return 0;
}

/* Shared overlay source count (updated by spu_channels.c when overlays are
 * registered). Lets mfc_do_transfer skip spu_overlay_note_get when 0. */
SPU_COH_SHARED int g_spu_ovl_src_count = 0;
SPU_COH_SHARED int g_spu_ovl_has_ea = 0;
SPU_COH_SHARED uint64_t g_spu_ovl_sig_bloom[4] = {0, 0, 0, 0};

static inline int spu_ovl_sig_maybe_match(const uint8_t* ls, uint32_t size)
{
    if (size < 512u) return 0;
    uint32_t w0;
    memcpy(&w0, ls, 4);
    uint32_t h = (w0 * 0x9E3779B1u) >> 24;
    return (int)((g_spu_ovl_sig_bloom[h >> 6] >> (h & 63u)) & 1ull);
}

#ifdef __cplusplus
}
#endif

#endif /* SPU_COH_BITMAP_H */
