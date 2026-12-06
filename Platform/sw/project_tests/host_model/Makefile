# Host (x86-64) whole-model simulator. Compiles the TFLM tree that the board
# build prepares (tflm_patches applied), plus the project's own sources, with
# the host g++. Run from Platform/sw:
#
#   make -C project_tests/host_model -j12          build
#   make -C project_tests/host_model golden        5 public samples
#
# See README.md for --dump, --random and comparing two builds.

SW_DIR            := $(abspath ../..)
MODEL_FILE        ?= bert_medium_int8.tflite
MODEL_PROFILE     ?= bert_stream_fe
TENSOR_ARENA_SIZE ?= 8000000
SW_BUILD          ?= $(abspath $(SW_DIR)/../build/sw)

SRC := $(SW_BUILD)/src
OUT := $(SW_BUILD)/host
OBJ := $(OUT)/obj
BIN := $(OUT)/host_model
MODEL_ABS := $(SW_DIR)/models/$(MODEL_FILE)

# Like APP_DEFINES on the board: reaches project/ and host files, not TFLM.
HOST_DEFINES ?=
# project/ files that need the board (menus, CSR or MMIO access).
HOST_EXCLUDE ?= project/proj_menu.cc project/platform_test.cc

BASE_FLAGS := -O2 -g -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections -MMD -MP
CXXFLAGS   := $(BASE_FLAGS) -std=c++11 -fno-rtti -fno-exceptions -fpermissive
CFLAGS     := $(BASE_FLAGS) -std=c11
APP_DEFS   := -DTFLM_MODEL_ENABLED=1 -DMODEL_NAME=\"$(MODEL_FILE)\" \
              -DTENSOR_ARENA_SIZE=$(TENSOR_ARENA_SIZE) -DHOST_MODEL_SIM=1 $(HOST_DEFINES)
INCLUDES   := -I$(SW_DIR) -I$(SW_DIR)/app -I$(SW_DIR)/project -I$(SW_DIR)/models \
              -I$(SRC) -I$(SRC)/third_party/flatbuffers/include \
              -I$(SRC)/third_party/gemmlowp -I$(SRC)/third_party/ruy

.PHONY: all prepare build golden clean
all: prepare
	@$(MAKE) --no-print-directory build

# Same copy + patch + compatibility fixes as the board build.
prepare:
	@$(MAKE) -C $(SW_DIR) --no-print-directory prepare-src BUILD_DIR=$(SW_BUILD) \
	    MODEL_FILE=$(MODEL_FILE) MODEL_PROFILE=$(MODEL_PROFILE)

# Source lists are read after prepare has filled $(SRC) (same filter as sw/Makefile).
TFLM_SRCS := $(shell find $(SRC) \( -name "*.cc" -o -name "*.c" \) 2>/dev/null | \
               grep -vE "_test.cc|_benchmark.cc|arc_mli|ethosu|/tools/|/examples/|fft2d|debug_log.cc")
TFLM_SRCS += $(SRC)/third_party/fft2d/fft4g.c
APP_SRCS  := $(filter-out $(HOST_EXCLUDE),$(patsubst $(SW_DIR)/%,%,$(wildcard $(SW_DIR)/project/*.cc)))

TFLM_OBJS := $(patsubst $(SRC)/%,$(OBJ)/tflm/%.o,$(TFLM_SRCS))
APP_OBJS  := $(patsubst %,$(OBJ)/app/%.o,$(APP_SRCS))
HOST_OBJS := $(OBJ)/host/host_main.cc.o $(OBJ)/host/host_stubs.c.o $(OBJ)/host/model_blob.S.o

build: $(BIN)

$(BIN): $(TFLM_OBJS) $(APP_OBJS) $(HOST_OBJS)
	@$(CXX) -o $@ $^ -Wl,--gc-sections -lm
	@echo ">> host model: $@"

$(OBJ)/tflm/%.cc.o: $(SRC)/%.cc
	@mkdir -p $(dir $@)
	@$(CXX) $(CXXFLAGS) -w $(INCLUDES) -c $< -o $@

$(OBJ)/tflm/%.c.o: $(SRC)/%.c
	@mkdir -p $(dir $@)
	@$(CC) $(CFLAGS) -w $(INCLUDES) -c $< -o $@

$(OBJ)/app/%.cc.o: $(SW_DIR)/%.cc
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(APP_DEFS) $(INCLUDES) -c $< -o $@

$(OBJ)/host/%.cc.o: %.cc
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(APP_DEFS) $(INCLUDES) -c $< -o $@

$(OBJ)/host/%.c.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ)/host/model_blob.S.o: model_blob.S $(MODEL_ABS)
	@mkdir -p $(dir $@)
	$(CC) -c -DMODEL_PATH='"$(MODEL_ABS)"' $< -o $@

golden: all
	$(BIN) --golden

clean:
	rm -rf $(OUT)

-include $(shell find $(OBJ) -name "*.d" 2>/dev/null)
