# riichi-c：Mortal / libriichi 环境器的 C11 移植
#
# 关键编译选项：
#   -ffp-contract=off  禁止 FMA 融合，保证 f32 运算逐位可复现
#   -mfpmath=sse       不用 x87 的 80 位中间精度
#   -fno-fast-math     不做重排/近似
CC      := /usr/bin/cc   # 固定系统 gcc，避免 conda 的 x86_64-conda cc 混入 sysroot
AR      := /usr/bin/ar
LD      := /usr/bin/ld
# 环境里的 CFLAGS 会被 conda 的 -isystem/-march=nocona 污染，这里直接覆盖；
# 想加选项用 `make CFLAGS="... "` 或改这一行。
CFLAGS  := -std=c11 -O2 -g -fPIC -Wall -Wextra -Wpedantic -Wshadow -Wconversion \
           -Iinclude -Ithird_party/onnxruntime/include -pthread -ffp-contract=off -mfpmath=sse -fno-fast-math
LDFLAGS := -pthread -lm -l:libz.so.1 -ldl

MORTAL_SRC ?= $(HOME)/repo/Mortal/Mortal

BUILD   := build
LIB     := $(BUILD)/librp.a
SOLIB   := $(BUILD)/librp.so
SRCS    := src/ctx.c src/deal.c src/ps.c src/tile.c src/json.c src/jsonw.c \
           src/mjai.c src/mjaiw.c src/shanten.c src/update.c src/obs.c \
           src/sha3.c src/rng.c src/agari.c src/point.c src/sp.c src/log.c src/ort.c src/arena.c \
           src/action.c src/session.c
OBJS    := $(SRCS:src/%.c=$(BUILD)/%.o)
HDRS    := include/rp.h src/rp_internal.h src/internal.h src/json.h src/jsonw.h \
           src/mjaiw.h src/shanten.h src/sha3.h src/rng.h src/agari.h \
           src/point.h src/sp.h src/log.h src/ort.h src/arena.h src/session.h

# 向听表：gzip 解压成裸字节，再用 ld -r -b binary 变成 .o。
# 必须在 data/ 目录里执行，否则符号名会带目录前缀
# （_binary_data_shanten_suhai_raw_start 而不是 _binary_shanten_suhai_raw_start）。
TBL_RAWS := data/shanten_suhai.raw data/shanten_jihai.raw data/agari.raw \
            data/uradora_prob.raw
TBL_OBJS := $(BUILD)/tbl_suhai.o $(BUILD)/tbl_jihai.o $(BUILD)/tbl_agari.o \
            $(BUILD)/tbl_uradora_prob.o
STAMP    := data/.tables.stamp

.PHONY: all lib test tools clean tables

all: lib

lib: $(LIB) $(SOLIB)

# 共享库供 Python ctypes / 其它语言回接（python/mortal_c.py）
$(SOLIB): $(OBJS) $(TBL_OBJS)
	$(CC) -shared -o $@ $^ $(LDFLAGS)

tools: $(BUILD)/replay_diff $(BUILD)/bench $(BUILD)/check_deal $(BUILD)/obs_diff \
       $(BUILD)/obs_bench $(BUILD)/sp_one $(BUILD)/mjai_roundtrip \
       $(BUILD)/ort_test $(BUILD)/selfplay

$(BUILD):
	mkdir -p $(BUILD)

tables: $(STAMP)

$(STAMP): scripts/prep_tables.py
	python3 scripts/prep_tables.py --src "$(MORTAL_SRC)/libriichi/src/algo/data"
	@touch $@

$(TBL_RAWS): $(STAMP)

$(BUILD)/tbl_suhai.o: data/shanten_suhai.raw | $(BUILD)
	cd data && $(LD) -r -z noexecstack -b binary shanten_suhai.raw \
	    -o ../$(BUILD)/tbl_suhai.o

$(BUILD)/tbl_jihai.o: data/shanten_jihai.raw | $(BUILD)
	cd data && $(LD) -r -z noexecstack -b binary shanten_jihai.raw \
	    -o ../$(BUILD)/tbl_jihai.o

$(BUILD)/tbl_agari.o: data/agari.raw | $(BUILD)
	cd data && $(LD) -r -z noexecstack -b binary agari.raw \
	    -o ../$(BUILD)/tbl_agari.o

$(BUILD)/tbl_uradora_prob.o: data/uradora_prob.raw | $(BUILD)
	cd data && $(LD) -r -z noexecstack -b binary uradora_prob.raw \
	    -o ../$(BUILD)/tbl_uradora_prob.o

$(BUILD)/%.o: src/%.c $(HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB): $(OBJS) $(TBL_OBJS)
	$(AR) rcs $@ $^

$(BUILD)/smoke: tests/smoke.c $(LIB) include/rp.h | $(BUILD)
	$(CC) $(CFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(BUILD)/replay_diff: tools/replay_diff.c $(LIB) include/rp.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc $< $(LIB) -o $@ $(LDFLAGS)

$(BUILD)/bench: tools/bench.c $(LIB) include/rp.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc $< $(LIB) -o $@ $(LDFLAGS)

$(BUILD)/obs_bench: tools/obs_bench.c $(LIB) include/rp.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc $< $(LIB) -o $@ $(LDFLAGS)

$(BUILD)/obs_diff: tools/obs_diff.c tools/sha256.c $(LIB) include/rp.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -o $@ tools/obs_diff.c tools/sha256.c $(LIB) $(LDFLAGS)

$(BUILD)/mjai_roundtrip: tools/mjai_roundtrip.c $(LIB) include/rp.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc $< $(LIB) -o $@ $(LDFLAGS)

$(BUILD)/ort_test: tools/ort_test.c $(LIB) include/rp.h src/ort.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc $< $(LIB) -o $@ $(LDFLAGS)

$(BUILD)/selfplay: tools/selfplay.c $(LIB) include/rp.h src/arena.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc $< $(LIB) -o $@ $(LDFLAGS)

$(BUILD)/sp_one: tools/sp_one.c $(LIB) include/rp.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc $< $(LIB) -o $@ $(LDFLAGS)

$(BUILD)/check_deal: tools/check_deal.c $(LIB) include/rp.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc $< $(LIB) -o $@ $(LDFLAGS)

test: $(BUILD)/smoke $(BUILD)/replay_diff
	$(BUILD)/smoke
	@if [ -d corpus/raw ]; then \
	    $(BUILD)/replay_diff --dir . --limit 8; \
	else \
	    echo "smoke: corpus/raw missing, skip replay_diff"; \
	fi

clean:
	rm -rf $(BUILD) data/*.raw data/.tables.stamp
