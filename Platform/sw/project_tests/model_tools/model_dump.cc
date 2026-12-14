// Prints operators [from, to] of a .tflite: opcode, inputs/outputs with shape,
// type, quantization and (small int32 constants) their values.
// usage: model_dump MODEL.tflite FROM TO
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/schema/schema_utils.h"
using namespace tflite;
int main(int argc, char** argv) {
  if (argc < 4) return 2;
  std::ifstream f(argv[1], std::ios::binary);
  std::vector<char> buf((std::istreambuf_iterator<char>(f)), {});
  const Model* m = GetModel(buf.data());
  const SubGraph* sg = m->subgraphs()->Get(0);
  printf("ops %u tensors %u inputs", sg->operators()->size(), sg->tensors()->size());
  for (int t : *sg->inputs()) printf(" %d", t);
  printf(" outputs");
  for (int t : *sg->outputs()) printf(" %d", t);
  printf("\n");
  auto pt = [&](int t) {
    if (t < 0) { printf("    -\n"); return; }
    const Tensor* T = sg->tensors()->Get(t);
    printf("    t%d %s type=%d shape=[", t, T->name() ? T->name()->c_str() : "", (int)T->type());
    if (T->shape()) for (unsigned i = 0; i < T->shape()->size(); ++i) printf("%s%d", i ? "," : "", T->shape()->Get(i));
    printf("]");
    if (T->shape_signature()) { printf(" sig=["); for (unsigned i = 0; i < T->shape_signature()->size(); ++i) printf("%s%d", i ? "," : "", T->shape_signature()->Get(i)); printf("]"); }
    const QuantizationParameters* q = T->quantization();
    if (q && q->scale() && q->scale()->size()) printf(" q=%g/%lld(n=%u)", q->scale()->Get(0), (long long)q->zero_point()->Get(0), q->scale()->size());
    const Buffer* b = m->buffers()->Get(T->buffer());
    if (b && b->data() && b->data()->size()) {
      printf(" const %u B", b->data()->size());
      if (T->type() == TensorType_INT32 && b->data()->size() <= 32) {
        printf(" =");
        for (unsigned i = 0; i < b->data()->size() / 4; ++i) printf(" %d", ((const int32_t*)b->data()->data())[i]);
      }
    }
    printf("\n");
  };
  for (int i = atoi(argv[2]); i <= atoi(argv[3]) && i < (int)sg->operators()->size(); ++i) {
    const Operator* op = sg->operators()->Get(i);
    printf("op %d %s opts=%d\n", i, EnumNameBuiltinOperator(GetBuiltinCode(m->operator_codes()->Get(op->opcode_index()))), (int)op->builtin_options_type());
    if (op->builtin_options_type() == BuiltinOptions_StridedSliceOptions) {
      auto o = op->builtin_options_as_StridedSliceOptions();
      printf("    begin_mask=%d end_mask=%d shrink=%d ellipsis=%d new_axis=%d\n", o->begin_mask(), o->end_mask(), o->shrink_axis_mask(), o->ellipsis_mask(), o->new_axis_mask());
    }
    if (op->builtin_options_type() == BuiltinOptions_BatchMatMulOptions) {
      auto o = op->builtin_options_as_BatchMatMulOptions();
      printf("    adj_x=%d adj_y=%d\n", o->adj_x(), o->adj_y());
    }
    if (op->builtin_options_type() == BuiltinOptions_FullyConnectedOptions) {
      auto o = op->builtin_options_as_FullyConnectedOptions();
      printf("    keep_num_dims=%d fmt=%d act=%d\n", o->keep_num_dims(), (int)o->weights_format(), (int)o->fused_activation_function());
    }
    printf("  in\n");
    for (int t : *op->inputs()) pt(t);
    printf("  out\n");
    for (int t : *op->outputs()) pt(t);
  }
}
