CXX ?= g++
PYTHON ?= python3
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -Werror -Ihw/hls -Ihw/hls/weights
BUILD_DIR := build

.PHONY: all csim csim-learn test estimate lint example clean

all: csim csim-learn test

csim:
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) hw/hls/tb_nowa.cpp hw/hls/nowa_infer.cpp -o $(BUILD_DIR)/tb_nowa
	./$(BUILD_DIR)/tb_nowa

csim-learn:
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) hw/hls/tb_nowa_learn.cpp hw/hls/nowa_learn.cpp -o $(BUILD_DIR)/tb_nowa_learn
	./$(BUILD_DIR)/tb_nowa_learn

estimate:
	$(PYTHON) -m hw.hls.estimate_resources
	$(PYTHON) -m hw.hls.estimate_resources export_summary_iha.json

example:
	$(PYTHON) examples/quickstart_uav_pipeline.py

lint:
	$(PYTHON) -W error::SyntaxWarning -m compileall -q .

test:
	$(PYTHON) -m pytest tests/ -v

clean:
	rm -rf $(BUILD_DIR) .pytest_cache
