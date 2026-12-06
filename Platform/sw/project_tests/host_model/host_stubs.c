/* Host replacements for what the board runtime (runtime/syscalls.c) provides. */
#include <stdio.h>

/* TFLM's MicroPrintf sink. stderr keeps stdout comparable across builds. */
void DebugLog(const char* s) { fputs(s, stderr); }
