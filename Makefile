CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -fopenmp -Wall -Wextra -Werror -fPIC
UNAME_S := $(shell uname -s)

ifeq ($(OS),Windows_NT)
    TARGET = aplrr3_core.dll
    CXXFLAGS = -O3 -std=c++17 -fopenmp -Wall -Wextra -Werror
else ifeq ($(UNAME_S),Darwin)
    TARGET = libaplrr3_core.dylib
else
    TARGET = libaplrr3_core.so
endif

.PHONY: all test bench clean

all: $(TARGET)

$(TARGET): aplrr3_core.cpp
	$(CXX) $(CXXFLAGS) -shared aplrr3_core.cpp -o $(TARGET)

test: $(TARGET)
	python3 tests/test_codec.py

bench: $(TARGET)
	python3 benchmark_everyday_files.py

clean:
	rm -f libaplrr3_core.so libaplrr3_core.dylib aplrr3_core.dll *.aplr *.restored
