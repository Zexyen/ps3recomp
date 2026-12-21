/* Clang-compiled musttail fast path for SPU indirect-branch dispatch.
 *
 * The full resolver (spu_indirect_branch, runtime/spu/spu_channels.c) lives in
 * the MSVC-built ps3recomp_runtime.lib, where __attribute__((musttail)) is
 * unavailable -- its `fn(ctx)` is a plain call, so a guest loop that iterates
 * through an indirect branch (the Bink decoder's per-command dispatch) leaks
 * one ~650-byte resolver frame per iteration and blows the thread stack a few
 * thousand iterations into the first really-decoding movie frame (observed as
 * a silent STATUS_GUARD_PAGE_VIOLATION death).
 *
 * This TU is compiled by clang inside the game build: on a registry hit the
 * dispatch is a GUARANTEED tail call -- zero stack growth. Anything unusual
 * (policy-module service addresses, the taskset PM syscall at LS 0xA70, the
 * image-23 cri hack, lookup miss diagnostics) falls back to the full resolver.
 */
#include "spu_context.h"
#include <stdio.h>
#include <stdlib.h>

typedef void (*spu_dispatch_fn)(spu_context*);
spu_dispatch_fn spu_lookup(uint32_t addr, int image_id);  /* spu_channels.c (exported) */
void spu_indirect_branch(spu_context* ctx);               /* full resolver in the lib */

/* Per-thread direct-mapped lookup cache so SPU_RET / bi / bisl avoid walking
 * the 52-image hash chain across TUs on every indirect branch. */
#define SPU_MT_MEMO_SIZE 512u
typedef struct { uint32_t addr; int image; spu_dispatch_fn fn; } spu_mt_memo_t;
static _Thread_local spu_mt_memo_t t_mt_memo[SPU_MT_MEMO_SIZE];

static inline spu_dispatch_fn spu_mt_lookup(uint32_t addr, int image_id)
{
    spu_mt_memo_t* m = &t_mt_memo[((addr >> 2) ^ ((uint32_t)image_id * 0x9E3779B1u)) &
                                  (SPU_MT_MEMO_SIZE - 1u)];
    if (__builtin_expect(m->fn && m->addr == addr && m->image == image_id, 1))
        return m->fn;
    spu_dispatch_fn fn = spu_lookup(addr, image_id);
    if (fn) { m->addr = addr; m->image = image_id; m->fn = fn; }
    return fn;
}

void spu_indirect_branch_mt(spu_context* ctx)
{
    uint32_t pc = ctx->pc & SPU_LS_MASK;
    /* PS3_SPU_PCWATCH: attribute silent SPU spins (a task that stops logging
     * but never returns). Each SPU job runs on its own host thread, so a
     * thread-local counter + small PC ring is race-free; a trace line prints
     * every ~4M dispatches -- a healthy task finishes long before tripping. */
    { static int s_watch = -1;
      if (s_watch < 0) s_watch = getenv("PS3_SPU_PCWATCH") ? 1 : 0;
      if (s_watch) {
          static _Thread_local unsigned long long n;
          static _Thread_local uint32_t ring[8];
          ring[n & 7] = pc;
          if ((++n & 0x3FFFFFu) == 0)
              fprintf(stderr, "[spu-pcwatch] image=%d %lluM dispatches; recent pc:"
                      " %05X %05X %05X %05X %05X %05X %05X %05X\n",
                      ctx->image_id, n >> 20, ring[0], ring[1], ring[2], ring[3],
                      ring[4], ring[5], ring[6], ring[7]);
      } }
    /* Policy modules MUST use this fast path for ordinary branches too: the
     * lib resolver's plain `fn(ctx)` cannot tail under MSVC, so routing every
     * policy-mode branch there stacked one resolver frame per PM loop
     * iteration -- the moment the jobmanager PM got REAL work (intro skip ->
     * loading jobs) it recursed ~28k deep and stack-overflowed the SPURS
     * kernel thread (C00000FD, bt = spu_indirect_branch repeating). Only the
     * kernel-service addresses (exit-to-kernel / select-workload, which the
     * lib intercepts and RETURNS from without dispatching) and the special
     * HLE addresses still take the slow path. */
    int special = (ctx->policy_mode &&
                   (pc == SPURS_PM_EXIT_TO_KERNEL_LS ||
                    pc == SPURS_PM_SELECT_WORKLOAD_LS))
                  || pc == SPURS_TASKSET_PM_SYSCALL_LS
                  || ctx->image_id == SPU_RESOLVER_ONLY_IMAGE_ID;
    if (!special) {
        /* Bounded resident code regions first (mirrors spu_lifted_lookup_full):
         * relocatable PIC plugins own their LS span and must not fall through
         * to stale base-image entries. */
        for (unsigned slot = 0; slot < 4; ++slot) {
            if (ctx->resident_code[slot].image_id &&
                pc >= ctx->resident_code[slot].lsa &&
                pc - ctx->resident_code[slot].lsa < ctx->resident_code[slot].size) {
                if (ctx->resident_code[slot].verify_state)
                    __attribute__((musttail)) return spu_indirect_branch(ctx);
                const uint32_t canon = ctx->resident_code[slot].canon;
                const uint32_t target = canon ? (pc - ctx->resident_code[slot].lsa + canon) : pc;
                spu_dispatch_fn fn = spu_mt_lookup(target, ctx->resident_code[slot].image_id);
                if (fn) {
                    if (canon) ctx->reloc_delta = (int32_t)(ctx->resident_code[slot].lsa - canon);
                    ctx->pc = pc;
                    __attribute__((musttail)) return fn(ctx);
                }
                __attribute__((musttail)) return spu_indirect_branch(ctx);
            }
        }
        /* Resident overlay first (mirrors the full resolver): streamed plugin
         * code owns its LS range; base-image entries at the same address are
         * stale bytes and must lose. */
        spu_dispatch_fn fn = ctx->resident_ovl ? spu_mt_lookup(pc, ctx->resident_ovl) : 0;
        if (!fn) fn = spu_mt_lookup(pc, ctx->image_id);
        if (fn) {
            ctx->pc = pc;
            __attribute__((musttail)) return fn(ctx);
        }
    }
    /* slow / special path: full resolver (diagnostics, intercepts, miss log) */
    __attribute__((musttail)) return spu_indirect_branch(ctx);
}
