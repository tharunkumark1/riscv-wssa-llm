# Makefile for matmul validation tests
# Tier 0: host (x86_64) using matmul_ref shim
# Tier 1: RISC-V (riscv64) using inline asm, runs on Spike

CLANG ?= /home/tharun/workspaces/install/llvm_release/bin/clang
SPIKE ?= spike
REPO_ROOT := $(shell cd ../../.. && pwd)
REF_DIR := $(REPO_ROOT)/sw/ref
TEST_DIR := $(REPO_ROOT)/sw/tests/matmul

CFLAGS_HOST := -O1 -Wall -Wextra -I$(REF_DIR)
CFLAGS_RV := -O1 -Wall -Wextra -target riscv64-unknown-elf -march=rv64gc -mabi=lp64d -I$(REF_DIR)

.PHONY: all tier0 tier1 clean

all: tier0

tier0: test_host
	./test_host

test_host: $(TEST_DIR)/test_host.c $(REF_DIR)/matmul_ref.c $(REF_DIR)/matmul_ref.h
	$(CLANG) $(CFLAGS_HOST) $(TEST_DIR)/test_host.c $(REF_DIR)/matmul_ref.c -o test_host -lm

tier1: test_riscv
	$(CLANG) $(CFLAGS_RV) $(TEST_DIR)/test_riscv.c -o test_riscv.elf
	@echo "Run on Spike: $(SPIKE) --extension=matmul test_riscv.elf"

test_riscv: $(TEST_DIR)/test_riscv.c
	$(CLANG) $(CFLAGS_RV) $(TEST_DIR)/test_riscv.c -o test_riscv.elf

clean:
	rm -f test_host test_riscv.elf