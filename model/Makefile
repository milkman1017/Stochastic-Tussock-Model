# ----- toolchain -----
CXX      := /usr/bin/g++
CXXFLAGS := -std=c++17 -O3 -march=native -DNDEBUG -Wall
LDFLAGS  := -pthread

MKFILE_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))

SRC := $(MKFILE_DIR)/tussock_model.cpp
HDR := $(MKFILE_DIR)/tussock_model.h

# Binary lives in model/, as expected by parameterization.py.
OUT := $(MKFILE_DIR)/tussock_model

.PHONY: all clean
all: $(OUT)

$(OUT): $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(OUT) $(LDFLAGS)

clean:
	$(RM) -f $(OUT)
