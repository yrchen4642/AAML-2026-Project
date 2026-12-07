/* Embeds the .tflite file as g_model / g_model_len, like the board build's
 * generated model_data.c but without a 200 MB C array. MODEL_PATH is set by
 * the Makefile. */
    .section .rodata.g_model, "a"
    .balign 16
    .globl g_model
g_model:
    .incbin MODEL_PATH
g_model_end:

    .balign 4
    .globl g_model_len
g_model_len:
    .long g_model_end - g_model

    .section .note.GNU-stack, "", @progbits
