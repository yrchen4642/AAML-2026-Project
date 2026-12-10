#include "platform_test.h"

#include <stdint.h>
#include <stdio.h>

#include "cbo.h"
#include "npu_cmd.h"
#include "perf.h"

namespace
{

    const uint32_t kGolden[] = {
        0x00000000u,
        0xffffffffu,
        0x55555555u,
        0xaaaaaaaau,
        0x00000001u,
        0x80000000u,
        0x01234567u,
        0x89abcdefu,
        0x13579bdfu,
        0x2468ace0u,
        0x00ff00ffu,
        0xff00ff00u,
        0x0000ffffu,
        0xffff0000u,
        0x55aa1234u,
        0xcafe9999u,
    };
    const unsigned kWordCount = sizeof(kGolden) / sizeof(kGolden[0]);

    alignas(32) volatile uint32_t test_words[kWordCount];

    unsigned check_word(const char* operation, unsigned index, uint32_t actual,
                        uint32_t golden)
    {
        const bool pass = actual == golden;
        printf("[%s] CPU Load/Store Test %s[%u]: actual=0x%08x golden=0x%08x\n",
               pass ? "PASS" : "FAIL", operation, index,
               (unsigned)actual, (unsigned)golden);
        return pass ? 0 : 1;
    }

    // ---- NPU interface v2 self-test (NPU_README.md sections 2-6) ----------
    // Buffers are line aligned and line sized; every buffer the CPU wrote is
    // cleaned before a RUN and C is invalidated after it.
    const unsigned kNpuMaxM = 64, kNpuMaxK = 2048, kNpuMaxN = 4, kNpuMaxLdc = 72;
    alignas(32) int8_t npu_a[kNpuMaxM * kNpuMaxK];
    alignas(32) int8_t npu_b[kNpuMaxN * kNpuMaxK];
    alignas(32) int32_t npu_c[kNpuMaxN * kNpuMaxLdc + 8];
    static_assert(sizeof(npu_c) % NPU_CACHE_LINE == 0, "inval rounds up to whole lines");
    const int32_t kSentinel = 0x5A5A5A5A;

    uint32_t lcg_state = 12345u;
    int8_t lcg_i8(void)
    {
        lcg_state = lcg_state * 1664525u + 1013904223u;
        return (int8_t)(lcg_state >> 24);
    }

    void clean_range(const void* p, unsigned bytes)
    {
        uintptr_t a = (uintptr_t)p & ~(uintptr_t)(NPU_CACHE_LINE - 1);
        for (; a < (uintptr_t)p + bytes; a += NPU_CACHE_LINE)
            cbo_clean((const volatile void*)a);
    }

    void inval_range(const void* p, unsigned bytes)
    {
        uintptr_t a = (uintptr_t)p & ~(uintptr_t)(NPU_CACHE_LINE - 1);
        for (; a < (uintptr_t)p + bytes; a += NPU_CACHE_LINE)
            cbo_invalidate((const volatile void*)a);
    }

    // One RUN on A [M][K4], B [N][K4] (pad bytes random), C [N][ldc] with a
    // sentinel everywhere else; checks every C word. fill: 0 random, 1 all -128.
    unsigned npu_run_case(unsigned M, unsigned K, unsigned N, unsigned ldc,
                          int32_t ao, int32_t bo, int fill)
    {
        const unsigned K4 = (K + 3u) & ~3u;
        for (unsigned i = 0; i < M * K4; ++i) npu_a[i] = fill ? (int8_t)-128 : lcg_i8();
        for (unsigned i = 0; i < N * K4; ++i) npu_b[i] = fill ? (int8_t)-128 : lcg_i8();
        const unsigned c_words = N * ldc + 8;
        for (unsigned i = 0; i < c_words; ++i) npu_c[i] = kSentinel;
        clean_range(npu_a, M * K4);
        clean_range(npu_b, N * K4);
        clean_range(npu_c, c_words * 4);  // the sentinels must reach DDR

        npu_cnt_t t0, t1;
        npu_read_cnts(&t0);
        npu_set_a(npu_a);
        npu_set_b(npu_b);
        npu_set_c(npu_c);
        npu_set_mk((int)M, (int)K);
        npu_set_nl((int)N, (int)ldc);
        npu_set_ofs(ao, bo);
        const uint32_t start = perf_get_mcycle();
        const uint32_t status = npu_run();
        const uint32_t cycles = perf_get_mcycle() - start;
        npu_read_cnts(&t1);
        inval_range(npu_c, c_words * 4);

        unsigned bad = 0;
        for (unsigned n = 0; n < N; ++n)
            for (unsigned c = 0; c < ldc; ++c)
            {
                int32_t want = kSentinel;
                if (c < M)
                {
                    want = 0;
                    for (unsigned k = 0; k < K; ++k)
                        want += ((int32_t)npu_a[c * K4 + k] + ao) * ((int32_t)npu_b[n * K4 + k] + bo);
                }
                const int32_t got = npu_c[n * ldc + c];
                if (got != want && bad++ == 0)
                    printf("  C[%u][%u]: got %ld want %ld\n", n, c, (long)got, (long)want);
            }
        for (unsigned i = N * ldc; i < c_words; ++i) bad += npu_c[i] != kSentinel;

        const bool pass = status == NPU_STATUS_OK && bad == 0;
        printf("[%s] NPU RUN M=%u K=%u N=%u ldc=%u ao=%ld bo=%ld: status=%lu bad=%u "
               "mcycle=%lu phases=%lu/%lu/%lu/%lu\n",
               pass ? "PASS" : "FAIL", M, K, N, ldc, (long)ao, (long)bo,
               (unsigned long)status, bad, (unsigned long)cycles,
               (unsigned long)(t1.c[0] - t0.c[0]), (unsigned long)(t1.c[1] - t0.c[1]),
               (unsigned long)(t1.c[2] - t0.c[2]), (unsigned long)(t1.c[3] - t0.c[3]));
        return pass ? 0 : 1;
    }

    // M = 257 violates a limit: PARAM_ERR, C untouched, counters unchanged.
    unsigned npu_param_err_case(void)
    {
        const unsigned c_words = 16;
        for (unsigned i = 0; i < c_words; ++i) npu_c[i] = kSentinel;
        clean_range(npu_c, c_words * 4);
        npu_cnt_t t0, t1;
        npu_read_cnts(&t0);
        npu_set_a(npu_a);
        npu_set_b(npu_b);
        npu_set_c(npu_c);
        npu_set_mk(257, 4);
        npu_set_nl(1, 257);
        npu_set_ofs(0, 0);
        const uint32_t status = npu_run();
        npu_read_cnts(&t1);
        inval_range(npu_c, c_words * 4);
        bool pass = status == NPU_STATUS_PARAM_ERR;
        for (unsigned i = 0; i < c_words; ++i) pass = pass && npu_c[i] == kSentinel;
        for (unsigned i = 0; i < NPU_NUM_CNT; ++i) pass = pass && t0.c[i] == t1.c[i];
        printf("[%s] NPU PARAM_ERR (M=257): status=%lu, C and counters unchanged\n",
               pass ? "PASS" : "FAIL", (unsigned long)status);
        return pass ? 0 : 1;
    }

    // READ_CNT: two reads agree, an unknown index reads 0.
    unsigned npu_read_cnt_case(void)
    {
        npu_cnt_t t0, t1;
        npu_read_cnts(&t0);
        npu_read_cnts(&t1);
        bool pass = true;
        for (unsigned i = 0; i < NPU_NUM_CNT; ++i) pass = pass && t0.c[i] == t1.c[i];
        pass = pass && npu_read_cnt(4) == 0 && npu_read_cnt(0xFFFFFFFFu) == 0;
        printf("[%s] NPU READ_CNT: stable reads, unknown index reads 0 "
               "(load_a=%lu load_b=%lu compute=%lu write_c=%lu)\n",
               pass ? "PASS" : "FAIL", (unsigned long)t0.c[0], (unsigned long)t0.c[1],
               (unsigned long)t0.c[2], (unsigned long)t0.c[3]);
        return pass ? 0 : 1;
    }

} // namespace

void platform_test(void)
{
    printf("\n=== CPU Load/Store Test ===\n");
    printf("[CPU] Testing basic load/store on %u words.\n", kWordCount);
    unsigned failures = 0;

    // write golden values using CPU stores.
    for (unsigned i = 0; i < kWordCount; ++i)
    {
        test_words[i] = kGolden[i];
    }

    // read and verify using CPU loads.
    for (unsigned i = 0; i < kWordCount; ++i)
    {
        const uint32_t actual = test_words[i];
        failures += check_word("load", i, actual, kGolden[i]);
    }

    printf("\n=== NPU Test (interface v%d) ===\n", NPU_IF_VERSION);
    unsigned npu_failures = 0;
    npu_failures += npu_run_case(5, 7, 3, 8, 3, -17, 0);        // K % 4 != 0, ldc > M
    npu_failures += npu_run_case(64, 512, 4, 72, 0, 11, 0);     // FC-like, a_off = 0
    npu_failures += npu_run_case(9, 33, 2, 9, 100, -100, 0);    // a_off != b_off
    npu_failures += npu_run_case(32, 2048, 2, 32, -128, -128, 1);  // worst case 2^27
    npu_failures += npu_param_err_case();
    npu_failures += npu_read_cnt_case();
    printf("[NPU] %s (%u failing cases)\n", npu_failures ? "FAIL" : "ALL PASS", npu_failures);
    failures += npu_failures;

    if (failures == 0)
    {
        printf("ALL PASS.\n");
    }
    else
    {
        printf("FAIL (%u failing checks).\n", failures);
    }
}