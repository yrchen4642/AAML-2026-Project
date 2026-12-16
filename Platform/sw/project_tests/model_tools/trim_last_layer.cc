// =============================================================================
// trim_last_layer.cc  —  AAML 2026 Final Project: custom model (see
// NPU_README.md section 15)
// =============================================================================
// BERT's classifier reads only token 0 of the last encoder layer's output
// (pooler STRIDED_SLICE). In the last layer only K and V need every token;
// Q, attention, the output projection, the residual ADDs, both LayerNorms and
// the FFN work row by row. This tool:
//   1. finds the last layer's input L (the last tensor read by 3 or more
//      FULLY_CONNECTED ops);
//   2. inserts STRIDED_SLICE L[:, 0:1, :] right after L's producer;
//   3. feeds the slice to every consumer of L except the FCs whose result
//      reaches a BATCH_MATMUL as its second operand (K and V);
//   4. propagates: every later op reading a sliced tensor gets output shapes
//      with the sequence dimension (the first dim equal to L's) set to 1;
//      RESHAPE shape constants holding the sequence length get a new copy
//      with 1 there.
// Quantization parameters and weights are untouched, every op left works per
// row, so token 0 and hence the logits are bit-identical for any input.
// Verified with the host model (project_tests/host_model): golden + random.
//
// usage: trim_last_layer IN.tflite OUT.tflite
// build: see project_tests/model_tools/README.md
// =============================================================================
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <set>
#include <vector>

#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/schema/schema_utils.h"

using namespace tflite;

static ModelT* g_m;
static SubGraphT* g_sg;

static BuiltinOperator code(const OperatorT& op) {
  return GetBuiltinCode(g_m->operator_codes[op.opcode_index].get());
}

static int add_buffer(const std::vector<uint8_t>& data) {
  std::unique_ptr<BufferT> b(new BufferT());
  b->data = data;
  g_m->buffers.push_back(std::move(b));
  return (int)g_m->buffers.size() - 1;
}

static int add_i32_const(const char* name, const std::vector<int32_t>& v) {
  std::vector<uint8_t> bytes(v.size() * 4);
  memcpy(bytes.data(), v.data(), bytes.size());
  std::unique_ptr<TensorT> t(new TensorT());
  t->name = name;
  t->type = TensorType_INT32;
  t->shape = {(int32_t)v.size()};
  t->buffer = add_buffer(bytes);
  g_sg->tensors.push_back(std::move(t));
  return (int)g_sg->tensors.size() - 1;
}

static std::vector<int32_t> i32_values(int t) {
  const std::vector<uint8_t>& d = g_m->buffers[g_sg->tensors[t]->buffer]->data;
  std::vector<int32_t> v(d.size() / 4);
  memcpy(v.data(), d.data(), v.size() * 4);
  return v;
}

static int opcode_index(BuiltinOperator c) {
  for (size_t i = 0; i < g_m->operator_codes.size(); ++i)
    if (GetBuiltinCode(g_m->operator_codes[i].get()) == c) return (int)i;
  return -1;
}

int main(int argc, char** argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: %s IN.tflite OUT.tflite\n", argv[0]);
    return 2;
  }
  std::ifstream f(argv[1], std::ios::binary);
  std::vector<char> buf((std::istreambuf_iterator<char>(f)), {});
  if (buf.empty()) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
  std::unique_ptr<ModelT> model(GetModel(buf.data())->UnPack());
  g_m = model.get();
  if (g_m->subgraphs.size() != 1) { fprintf(stderr, "expected one subgraph\n"); return 1; }
  g_sg = g_m->subgraphs[0].get();
  auto& ops = g_sg->operators;
  auto& tensors = g_sg->tensors;
  const int nops = (int)ops.size();

  // 1. L: the last tensor read by >= 3 FULLY_CONNECTED ops (as input 0).
  int L = -1;
  for (int i = 0; i < nops; ++i) {
    if (code(*ops[i]) != BuiltinOperator_FULLY_CONNECTED) continue;
    const int t = ops[i]->inputs[0];
    int n = 0;
    for (auto& o : ops)
      if (code(*o) == BuiltinOperator_FULLY_CONNECTED && o->inputs[0] == t) ++n;
    if (n >= 3) L = t;
  }
  if (L < 0) { fprintf(stderr, "last layer input not found\n"); return 1; }
  int prod = -1;
  for (int i = 0; i < nops; ++i)
    for (int t : ops[i]->outputs)
      if (t == L) prod = i;
  const std::vector<int32_t> lshape = tensors[L]->shape;
  if (prod < 0 || lshape.size() != 3 || lshape[0] != 1 || lshape[1] < 2) {
    fprintf(stderr, "unexpected last layer input t%d\n", L);
    return 1;
  }
  const int seq = lshape[1];
  printf("last layer input t%d %s [1,%d,%d], produced by op %d\n", L, tensors[L]->name.c_str(),
         seq, lshape[2], prod);

  // Does FC i's output reach a BATCH_MATMUL as input 1 (through single-use
  // RESHAPE / TRANSPOSE)?
  auto reaches_bmm_rhs = [&](int i) {
    int t = ops[i]->outputs[0];
    for (int guard = 0; guard < 8; ++guard) {
      int user = -1, pos = -1, uses = 0;
      for (int j = 0; j < nops; ++j)
        for (size_t k = 0; k < ops[j]->inputs.size(); ++k)
          if (ops[j]->inputs[k] == t) { user = j; pos = (int)k; ++uses; }
      if (uses != 1) return false;
      const BuiltinOperator c = code(*ops[user]);
      if (c == BuiltinOperator_BATCH_MATMUL) return pos == 1;
      if ((c != BuiltinOperator_RESHAPE && c != BuiltinOperator_TRANSPOSE) || pos != 0) return false;
      t = ops[user]->outputs[0];
    }
    return false;
  };

  // 2. The slice: new tensor S = L[:, 0:1, :], same quantization as L.
  std::unique_ptr<TensorT> st(new TensorT());
  st->name = tensors[L]->name + "/aaml_token0";
  st->type = tensors[L]->type;
  st->shape = {1, 1, lshape[2]};
  st->buffer = add_buffer({});
  if (tensors[L]->quantization) st->quantization.reset(new QuantizationParametersT(*tensors[L]->quantization));
  tensors.push_back(std::move(st));
  const int S = (int)tensors.size() - 1;
  const int t_begin = add_i32_const("aaml_token0/begin", {0, 0, 0});
  const int t_end = add_i32_const("aaml_token0/end", {1, 1, lshape[2]});
  const int t_strides = add_i32_const("aaml_token0/strides", {1, 1, 1});
  int ss_code = opcode_index(BuiltinOperator_STRIDED_SLICE);
  if (ss_code < 0) { fprintf(stderr, "model has no STRIDED_SLICE opcode\n"); return 1; }
  std::unique_ptr<OperatorT> slice(new OperatorT());
  slice->opcode_index = (uint32_t)ss_code;
  slice->inputs = {L, t_begin, t_end, t_strides};
  slice->outputs = {S};
  slice->builtin_options.Set(StridedSliceOptionsT());   // all masks 0

  // 3. Rewire L's consumers (after prod) except the K / V FCs.
  for (int i = prod + 1; i < nops; ++i) {
    bool reads = false;
    for (int t : ops[i]->inputs) reads = reads || t == L;
    if (!reads) continue;
    const BuiltinOperator c = code(*ops[i]);
    if (c == BuiltinOperator_FULLY_CONNECTED && reaches_bmm_rhs(i)) {
      printf("  op %d %s keeps all %d rows (K/V)\n", i, EnumNameBuiltinOperator(c), seq);
      continue;
    }
    for (int& t : ops[i]->inputs)
      if (t == L) t = S;
    printf("  op %d %s now reads token 0 only\n", i, EnumNameBuiltinOperator(c));
  }
  ops.insert(ops.begin() + prod + 1, std::move(slice));
  printf("  inserted STRIDED_SLICE as op %d\n", prod + 1);

  // 4. Propagate the one-row shape forward.
  std::set<int> reduced = {S};
  int changed = 0;
  for (size_t i = prod + 2; i < ops.size(); ++i) {
    OperatorT& op = *ops[i];
    bool hit = false;
    for (int t : op.inputs) hit = hit || (t >= 0 && reduced.count(t));
    if (!hit) continue;
    const BuiltinOperator c = code(op);
    if (c == BuiltinOperator_RESHAPE && op.inputs.size() >= 2 && op.inputs[1] >= 0) {
      std::vector<int32_t> v = i32_values(op.inputs[1]);
      bool has = false;
      for (int32_t& d : v)
        if (d == seq && !has) { d = 1; has = true; }
      if (has) op.inputs[1] = add_i32_const("aaml_token0/reshape_shape", v);
    }
    for (int t : op.outputs) {
      std::vector<int32_t>& sh = tensors[t]->shape;
      for (int32_t& d : sh)
        if (d == seq) { d = 1; break; }
      if (!tensors[t]->shape_signature.empty()) tensors[t]->shape_signature = sh;
      reduced.insert(t);
    }
    ++changed;
  }
  printf("  %d ops now work on one row\n", changed);

  // TFLM's flatbuffers copy has no implicit default allocator.
  flatbuffers::DefaultAllocator alloc;
  flatbuffers::FlatBufferBuilder fbb(64 << 20, &alloc);
  fbb.Finish(Model::Pack(fbb, g_m), ModelIdentifier());
  std::ofstream o(argv[2], std::ios::binary);
  o.write((const char*)fbb.GetBufferPointer(), fbb.GetSize());
  if (!o) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
  printf("wrote %s (%u bytes)\n", argv[2], fbb.GetSize());
  return 0;
}
