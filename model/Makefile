CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -pthread
.PHONY: all clean
all: tussock_model
tussock_model_local: tussock_model.cpp tussock_model.h
	$(CXX) $(CXXFLAGS) tussock_model.cpp -o $@
clean:
	rm -f tussock_model
