#include <stdatomic.h>
#include <stdint.h>

#define BIGSKY_CABI_NUM_SLOTS 16u

static _Atomic uint64_t g_bigsky_cache_handle = 0;
static _Atomic uint64_t g_bigsky_slots[BIGSKY_CABI_NUM_SLOTS];
static _Atomic uint64_t g_bigsky_next_id = 1;

uint64_t bigsky_cabi_cache_load(void) {
    return atomic_load_explicit(&g_bigsky_cache_handle, memory_order_acquire);
}

int32_t bigsky_cabi_cache_cas(uint64_t expected, uint64_t desired) {
    return atomic_compare_exchange_strong_explicit(
        &g_bigsky_cache_handle,
        &expected,
        desired,
        memory_order_acq_rel,
        memory_order_acquire
    ) ? 1 : 0;
}

uint64_t bigsky_cabi_slot_load(uint32_t slot) {
    if (slot >= BIGSKY_CABI_NUM_SLOTS) return 0;
    return atomic_load_explicit(&g_bigsky_slots[slot], memory_order_acquire);
}

void bigsky_cabi_slot_store(uint32_t slot, uint64_t value) {
    if (slot >= BIGSKY_CABI_NUM_SLOTS) return;
    atomic_store_explicit(&g_bigsky_slots[slot], value, memory_order_release);
}

int32_t bigsky_cabi_slot_cas(uint32_t slot, uint64_t expected, uint64_t desired) {
    if (slot >= BIGSKY_CABI_NUM_SLOTS) return 0;
    return atomic_compare_exchange_strong_explicit(
        &g_bigsky_slots[slot],
        &expected,
        desired,
        memory_order_acq_rel,
        memory_order_acquire
    ) ? 1 : 0;
}

uint64_t bigsky_cabi_next_id(void) {
    return atomic_fetch_add_explicit(&g_bigsky_next_id, 1ULL, memory_order_relaxed);
}
