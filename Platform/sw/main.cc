#include <stdio.h>

#include "menu.h"
#include "perf.h"
#include "platform_config.h"
#include "proj_menu.h"

#ifdef TFLM_MODEL_ENABLED
#include "tflm_runner.h"

#ifndef MODEL_NAME
#define MODEL_NAME "unknown"
#endif
#endif

namespace {

void do_system_info(void) {
  printf("[INFO] TinyRISC-V SoC Platform\n");
  printf("[INFO] DDR3 Range: 0x60000000 - 0x6FFFFFFF\n");
  printf("[INFO] Custom accelerator interface: CUSTOM-0\n");
  printf("[INFO] Clock: %u Hz\n", (unsigned)PLATFORM_CLOCK_HZ);
#ifdef TFLM_MODEL_ENABLED
  printf("[INFO] Active model: %s\n", MODEL_NAME);
#else
  printf("[INFO] TFLM model: disabled\n");
#endif
  perf_print_now();
}

const MenuItem kMainItems[] = {
    MENU_ITEM('l', "Lab menu", lab_menu_run),
#ifdef TFLM_MODEL_ENABLED
    MENU_ITEM('t', "TFLM inference, verification, and cycles",
              tflm_run_inference),
#endif
    MENU_ITEM('p', "Performance counter tests", perf_test_menu),
    MENU_ITEM('i', "System info", do_system_info),
    MENU_SENTINEL,
};

const Menu kMainMenu = {
    "TinyRISC-V SoC Platform",
    "main",
    kMainItems,
};

// crt0 zeroes .bss only. gcc puts small zero-initialized variables in .sbss,
// which the linker places between _bss_end and _heap_start, so they would
// start with whatever DDR held. One of them is newlib's __malloc_top_pad: a
// large leftover makes malloc return NULL, and then printf("%f") loses digits.
// Must run before the first printf (stdout's buffer comes from malloc).
#ifdef __riscv
extern "C" char _bss_end[], _heap_start[];
inline void clear_sbss(void) {
  for (volatile char* p = _bss_end; p < _heap_start; ++p) *p = 0;
}
#else
inline void clear_sbss(void) {}
#endif

}  // namespace

int main(void) {
  clear_sbss();
  menu_run(&kMainMenu);
  return 0;
}
