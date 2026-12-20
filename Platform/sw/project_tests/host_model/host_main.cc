// Host (x86-64) runner for the whole BERT model, built from the same TFLM
// sources the board build compiles (Platform/build/sw/src, patches applied).
//
//   host_model --golden [--sample K]          public samples, exit 1 on any FAIL
//   host_model --random N [--first F] [--seed S]
//                                             random inputs, one logits line per case
//   host_model ... --dump FILE                also write every op's output tensors
//
// Logits are printed as raw float bits so two builds can be compared exactly.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "public_testbench.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/schema/schema_utils.h"
#include "tflm_ops.h"

// Branches with the NPU kernels: report per-invoke call and fallback counts
// (merge gate 5: every executed FC/BMM must take the NPU path).
#if __has_include("npu_api.h")
#include "npu_api.h"
#define HOST_HAS_NPU_API 1
#endif
#if __has_include("fusion.h")
#include "fusion.h"
#define HOST_HAS_FUSION 1
#endif
#if __has_include("fast_ops.h")
#include "fast_ops.h"
#define HOST_HAS_PAIR_LUT 1
#endif

extern "C" {
extern const uint8_t g_model[];
extern const int g_model_len;
}

namespace {

constexpr int kSeqLen = 125;
constexpr int kLogits = 2;
constexpr float kEpsilon = 1e-4f;  // same as bert_stream_fe_profile.cc

// TFLM's persistent structs hold pointers, so they are larger on x86-64 than
// on rv32. Give the host twice the board arena; the tensor plan is the same.
constexpr size_t kHostArenaSize = 2u * TENSOR_ARENA_SIZE;
alignas(16) uint8_t g_arena[kHostArenaSize];

// Exposes eval tensors so the dumper can read an op's output mid-Invoke.
class HostInterpreter : public tflite::MicroInterpreter {
 public:
  using tflite::MicroInterpreter::MicroInterpreter;
  TfLiteEvalTensor* eval_tensor(int index) {
    const TfLiteContext& ctx = context();
    return ctx.GetEvalTensor(&ctx, index);
  }
};

// Counts top-level ops and, when a file is given, writes each op's outputs
// right after the op runs, before the planner lets a later op reuse them.
class OpDumper : public tflite::MicroProfilerInterface {
 public:
  OpDumper(const tflite::Model* model, FILE* out)
      : ops_(model->subgraphs()->Get(0)->operators()), out_(out) {}

  void set_interpreter(HostInterpreter* interp) { interp_ = interp; }
  void begin_invoke(uint32_t id) {
    invoke_ = id;
    op_ = 0;
    depth_ = 0;
  }
  uint32_t ops_seen() const { return op_; }

  uint32_t BeginEvent(const char* tag) override {
    if (depth_ == 0) tag_ = tag;
    return depth_++;
  }

  void EndEvent(uint32_t handle) override {
    depth_ = handle;
    if (handle != 0) return;  // an event nested inside a kernel
    if (out_ != nullptr && interp_ != nullptr && op_ < ops_->size()) dump_op();
    ++op_;
  }

 private:
  struct Header {
    char magic[4];
    uint32_t invoke;
    uint32_t op;
    int32_t tensor;
    uint32_t type;
    uint32_t ndims;
    int32_t dims[6];
    uint32_t bytes;
    char tag[32];
  };

  void dump_op() {
    for (int32_t t : *ops_->Get(op_)->outputs()) {
      TfLiteEvalTensor* et = interp_->eval_tensor(t);
      size_t bytes = 0;
      if (tflite::TfLiteEvalTensorByteLength(et, &bytes) != kTfLiteOk) bytes = 0;
      Header h = {};
      memcpy(h.magic, "OPDP", 4);
      h.invoke = invoke_;
      h.op = op_;
      h.tensor = t;
      h.type = et->type;
      h.ndims = et->dims->size < 6 ? et->dims->size : 6;
      for (uint32_t d = 0; d < h.ndims; ++d) h.dims[d] = et->dims->data[d];
      h.bytes = (uint32_t)bytes;
      strncpy(h.tag, tag_ ? tag_ : "?", sizeof(h.tag) - 1);
      fwrite(&h, sizeof(h), 1, out_);
      fwrite(et->data.raw, 1, bytes, out_);
    }
  }

  const flatbuffers::Vector<flatbuffers::Offset<tflite::Operator>>* ops_;
  FILE* out_;
  HostInterpreter* interp_ = nullptr;
  const char* tag_ = nullptr;
  uint32_t invoke_ = 0;
  uint32_t op_ = 0;
  uint32_t depth_ = 0;
};

struct ModelInputs {
  TfLiteTensor* ids = nullptr;
  TfLiteTensor* mask = nullptr;
  int ids_tensor = -1;
};

// TfLiteTensor::name is null at runtime in this TFLM build, so the names come
// from the flatbuffer instead.
bool find_inputs(const tflite::Model* model, HostInterpreter& interp,
                 ModelInputs* io) {
  const auto* tensors = model->subgraphs()->Get(0)->tensors();
  for (size_t i = 0; i < interp.inputs_size(); ++i) {
    TfLiteTensor* t = interp.input(i);
    const int index = interp.inputs()[i];
    const flatbuffers::String* name = tensors->Get(index)->name();
    if (t == nullptr || t->type != kTfLiteInt32 ||
        t->bytes != kSeqLen * sizeof(int32_t) || name == nullptr) {
      return false;
    }
    if (strstr(name->c_str(), "input_ids") != nullptr) {
      io->ids = t;
      io->ids_tensor = index;
    } else if (strstr(name->c_str(), "attention_mask") != nullptr) {
      io->mask = t;
    }
  }
  return io->ids != nullptr && io->mask != nullptr;
}

// Vocabulary size = rows of the embedding table that GATHER indexes with ids.
int find_vocab(const tflite::Model* model, int ids_tensor) {
  const tflite::SubGraph* g = model->subgraphs()->Get(0);
  for (const tflite::Operator* op : *g->operators()) {
    const tflite::OperatorCode* code =
        model->operator_codes()->Get(op->opcode_index());
    if (tflite::GetBuiltinCode(code) == tflite::BuiltinOperator_GATHER &&
        op->inputs()->Get(1) == ids_tensor) {
      return g->tensors()->Get(op->inputs()->Get(0))->shape()->Get(0);
    }
  }
  return 0;
}

uint32_t float_bits(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  return u;
}

bool invoke(HostInterpreter& interp, OpDumper& dumper, uint32_t id,
            float logits[kLogits]) {
  dumper.begin_invoke(id);
#ifdef HOST_HAS_NPU_API
  npu_reset_stats();
#endif
#ifdef HOST_HAS_FUSION
  aaml_fusion_stats.fused_calls = aaml_fusion_stats.skipped_ops = aaml_fusion_stats.ln_overlap =
      aaml_fusion_stats.ln_lost = 0;
#endif
  if (interp.Invoke() != kTfLiteOk) {
    printf("invoke %u: Invoke failed after %u ops\n", id, dumper.ops_seen());
    return false;
  }
#ifdef HOST_HAS_NPU_API
  // stderr, so --random output stays comparable with builds without the NPU.
  fprintf(stderr,
          "invoke %u npu: fc %u calls %u fallbacks, bmm %u calls %u fallbacks, "
          "runs %u (RUN_Q8 %u) errors %u, copies fc %u/%u bmm %u/%u\n",
          id, npu_stats.fc.calls, npu_stats.fc.fallbacks, npu_stats.bmm.calls,
          npu_stats.bmm.fallbacks, npu_stats.fc.runs + npu_stats.bmm.runs,
          npu_stats.fc.q8_runs + npu_stats.bmm.q8_runs,
          npu_stats.fc.run_errors + npu_stats.bmm.run_errors, npu_stats.fc.a_copies,
          npu_stats.fc.b_copies, npu_stats.bmm.a_copies, npu_stats.bmm.b_copies);
  fprintf(stderr, "invoke %u npu ln: %u calls %u fallbacks, %u passes, %u errors, MEAN/VAR rows %u by the NPU (%u to the CPU)\n",
          id, npu_stats.ln.calls, npu_stats.ln.fallbacks, npu_stats.ln.runs, npu_stats.ln.run_errors,
          npu_stats.ln.mq_rows - npu_stats.ln.mq_cpu_rows, npu_stats.ln.mq_cpu_rows);
  fprintf(stderr, "invoke %u npu sm: %u calls %u fallbacks, %u runs, %u errors\n", id,
          npu_stats.sm.calls, npu_stats.sm.fallbacks, npu_stats.sm.runs, npu_stats.sm.run_errors);
  // v3 Opt G: SET_PF count and the C model's ideal LOAD_A beats (a hit reads no A)
  fprintf(stderr, "invoke %u npu prefetch: fc %u bmm %u, load_a fc %lu bmm %lu\n", id,
          npu_stats.fc.prefetches, npu_stats.bmm.prefetches,
          (unsigned long)npu_stats.fc.cnt[NPU_CNT_LOAD_A], (unsigned long)npu_stats.bmm.cnt[NPU_CNT_LOAD_A]);
  fprintf(stderr, "invoke %u npu cbo lines (clean/inval): fc %lu/%lu bmm %lu/%lu ln %lu/%lu sm %lu/%lu\n",
          id, (unsigned long)npu_stats.fc.clean_lines, (unsigned long)npu_stats.fc.inval_lines,
          (unsigned long)npu_stats.bmm.clean_lines, (unsigned long)npu_stats.bmm.inval_lines,
          (unsigned long)npu_stats.ln.clean_lines, (unsigned long)npu_stats.ln.inval_lines,
          (unsigned long)npu_stats.sm.clean_lines, (unsigned long)npu_stats.sm.inval_lines);
  // v3 Opt K: RUN_SP count; compute = the C model's ideal cycles of every FC RUN
  fprintf(stderr, "invoke %u npu sparse: %u RUN_SP, fc compute %lu load_b %lu\n", id, npu_stats.fc.sp_runs,
          (unsigned long)npu_stats.fc.cnt[NPU_CNT_COMPUTE], (unsigned long)npu_stats.fc.cnt[NPU_CNT_LOAD_B]);
#ifdef HOST_HAS_FUSION
  fprintf(stderr, "invoke %u ln out overlaps input %u, lost %u\n", id,
          aaml_fusion_stats.ln_overlap, aaml_fusion_stats.ln_lost);
  fprintf(stderr, "invoke %u mean float fallbacks (cumulative) %u\n", id, mean_quant_slow_count());
#endif
#endif
#ifdef HOST_HAS_FUSION
  fprintf(stderr,
          "invoke %u fusion: chains ln_npu %u ln_tail %u sqd_mean %u attn %u fc_heads %u bmm_out %u const_attn %u row0 %u vt %u fc_sp %u, "
          "fused %u, "
          "skipped ops %u\n",
          id, aaml_fusion_stats.ln_npu, aaml_fusion_stats.ln_tail, aaml_fusion_stats.sqd_mean, aaml_fusion_stats.attn,
          aaml_fusion_stats.fc_heads, aaml_fusion_stats.bmm_out, aaml_fusion_stats.const_attn,
          aaml_fusion_stats.row0,
          aaml_fusion_stats.vt, aaml_fusion_stats.fc_sp,
          aaml_fusion_stats.fused_calls, aaml_fusion_stats.skipped_ops);
#endif
#ifdef HOST_HAS_PAIR_LUT
  {
    static unsigned prev = 0;
    const unsigned now = fast_pair_lut_uses();
    fprintf(stderr, "invoke %u fast ops: 2-D value-range tables %u\n", id, now - prev);
    prev = now;
  }
#endif
  TfLiteTensor* out = interp.output(0);
  if (out == nullptr || out->type != kTfLiteFloat32 ||
      out->bytes != kLogits * sizeof(float)) {
    printf("invoke %u: unexpected output tensor\n", id);
    return false;
  }
  memcpy(logits, out->data.f, kLogits * sizeof(float));
  return true;
}

int run_golden(HostInterpreter& interp, OpDumper& dumper, ModelInputs& io,
               int only_sample) {
  int fails = 0;
  for (int k = 0; k < PUBLIC_TEST_COUNT; ++k) {
    if (only_sample >= 0 && k != only_sample) continue;
    memcpy(io.ids->data.i32, public_input_ids[k], kSeqLen * sizeof(int32_t));
    memcpy(io.mask->data.i32, public_attention_mask[k], kSeqLen * sizeof(int32_t));
    float y[kLogits];
    if (!invoke(interp, dumper, k, y)) return 2;
    bool ok = true;
    for (int i = 0; i < kLogits; ++i) {
      float d = y[i] - public_golden_output[k][i];
      if (d < 0) d = -d;
      if (!(d <= kEpsilon)) ok = false;
    }
    if (!ok) ++fails;
    printf("sample %d logits %08x %08x (%.6f %.6f) golden (%.6f %.6f) %s\n", k,
           float_bits(y[0]), float_bits(y[1]), y[0], y[1],
           public_golden_output[k][0], public_golden_output[k][1],
           ok ? "PASS" : "FAIL");
  }
  printf("golden: %s (%d failed)\n", fails == 0 ? "ALL PASS" : "FAIL", fails);
  return fails == 0 ? 0 : 1;
}

uint64_t splitmix64(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// Case kinds cycle so every run covers each mask shape:
//   prefix  : 1s then 0s, random length       random : non-prefix 0/1
//   zeros   : all 0                           ones   : all 1
//   len1    : only position 0                 twos   : prefix of 1s and 2s
// Every other cycle uses token ids shaped like a sentence ([CLS] .. [SEP] 0..)
// instead of uniform ids, both always inside the vocabulary.
const char* make_case(uint64_t seed, int index, int vocab, int32_t* ids,
                      int32_t* mask) {
  static const char* const kKinds[] = {"prefix", "random", "zeros",
                                       "ones",   "len1",   "twos"};
  uint64_t s = seed * 1000003ull + (uint64_t)index;
  const int kind = index % 6;
  const int len = 1 + (int)(splitmix64(&s) % kSeqLen);
  for (int i = 0; i < kSeqLen; ++i) {
    switch (kind) {
      case 0: mask[i] = i < len; break;
      case 1: mask[i] = (int32_t)(splitmix64(&s) & 1); break;
      case 2: mask[i] = 0; break;
      case 3: mask[i] = 1; break;
      case 4: mask[i] = i == 0; break;
      default: mask[i] = i < len ? 1 + (int32_t)(splitmix64(&s) & 1) : 0; break;
    }
  }
  const bool sentence = (index / 6) % 2 == 0;
  int words = 0;
  for (int i = 0; i < kSeqLen; ++i) words += mask[i] != 0;
  for (int i = 0; i < kSeqLen; ++i) {
    int32_t uniform = (int32_t)(splitmix64(&s) % (uint64_t)vocab);
    if (!sentence) {
      ids[i] = uniform;
    } else if (i == 0) {
      ids[i] = 101;  // [CLS]
    } else if (i == words - 1) {
      ids[i] = 102;  // [SEP]
    } else if (i < words - 1) {
      ids[i] = 1000 + uniform % (vocab - 1000);
    } else {
      ids[i] = 0;  // [PAD]
    }
  }
  return kKinds[kind];
}

int run_random(HostInterpreter& interp, OpDumper& dumper, ModelInputs& io,
               int vocab, uint64_t seed, int first, int count) {
  for (int c = first; c < first + count; ++c) {
    const char* kind = make_case(seed, c, vocab, io.ids->data.i32, io.mask->data.i32);
    float y[kLogits];
    if (!invoke(interp, dumper, c, y)) return 2;
    printf("case %d %s logits %08x %08x\n", c, kind, float_bits(y[0]),
           float_bits(y[1]));
    fflush(stdout);
  }
  return 0;
}

void usage() {
  fprintf(stderr,
          "usage: host_model --golden [--sample K] [--dump FILE]\n"
          "       host_model --random N [--first F] [--seed S] [--dump FILE]\n");
}

}  // namespace

int main(int argc, char** argv) {
  bool golden = false;
  int random_count = -1, first = 0, sample = -1;
  uint64_t seed = 1;
  const char* dump_path = nullptr;
  for (int i = 1; i < argc; ++i) {
    const bool has_value = i + 1 < argc;
    if (!strcmp(argv[i], "--golden")) {
      golden = true;
    } else if (!strcmp(argv[i], "--random") && has_value) {
      random_count = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--first") && has_value) {
      first = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--seed") && has_value) {
      seed = strtoull(argv[++i], nullptr, 0);
    } else if (!strcmp(argv[i], "--sample") && has_value) {
      sample = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--dump") && has_value) {
      dump_path = argv[++i];
    } else {
      usage();
      return 2;
    }
  }
  if (golden == (random_count >= 0)) {
    usage();
    return 2;
  }

  FILE* dump = nullptr;
  if (dump_path != nullptr && (dump = fopen(dump_path, "wb")) == nullptr) {
    perror(dump_path);
    return 2;
  }

  const tflite::Model* model = tflite::GetModel(g_model);
  OpDumper dumper(model, dump);
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  HostInterpreter interp(model, resolver, g_arena, sizeof(g_arena), nullptr,
                         &dumper);
  dumper.set_interpreter(&interp);
  if (interp.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors failed\n");
    return 2;
  }
  // Printed on stderr so stdout stays identical across builds.
  fprintf(stderr, "model %d bytes, %u ops, arena used %u bytes (x86-64)\n",
          g_model_len, model->subgraphs()->Get(0)->operators()->size(),
          (unsigned)interp.arena_used_bytes());

  ModelInputs io;
  if (!find_inputs(model, interp, &io)) {
    printf("model inputs are not int32 input_ids / attention_mask [%d]\n", kSeqLen);
    return 2;
  }

  int rc;
  if (golden) {
    rc = run_golden(interp, dumper, io, sample);
  } else {
    const int vocab = find_vocab(model, io.ids_tensor);
    if (vocab <= 1000) {
      printf("cannot find the embedding GATHER for input_ids\n");
      return 2;
    }
    rc = run_random(interp, dumper, io, vocab, seed, first, random_count);
  }
  if (dump != nullptr) fclose(dump);
  return rc;
}
