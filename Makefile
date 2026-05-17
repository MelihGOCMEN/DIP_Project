PYTHON ?= .venv/bin/python
SOURCE ?= parking_lot.mp4
SLOTS ?= parking_slots.json
OUTPUT ?= output_yolo_parking_step$(FRAME_STEP)_$(if $(RESIZE_WIDTH),$(RESIZE_WIDTH)w,full).mp4
METRICS ?= parking_metrics.csv
MODEL ?= yolo11n.pt
DEVICE ?=
CONF ?= 0.35
STATIONARY_SECONDS ?= 5
MOVEMENT_THRESHOLD ?= 0.03
SLOT_MATCH_DISTANCE ?= 90
FRAME_STEP ?= 30
RESIZE_WIDTH ?= 640
PROGRESS_EVERY ?= 5
MAX_FRAMES ?=
OPENCV_ROI ?=
OPENCV_MAX_SLOTS ?= 50
CARPARKPOS ?= CarParkPos
SLOT_WIDTH ?= 15
SLOT_HEIGHT ?= 20

MAX_FRAMES_ARG = $(if $(MAX_FRAMES),--max-frames $(MAX_FRAMES),)
OPENCV_ROI_ARG = $(if $(OPENCV_ROI),--opencv-roi $(OPENCV_ROI),)
RESIZE_WIDTH_ARG = $(if $(RESIZE_WIDTH),--resize-width $(RESIZE_WIDTH),)
DEVICE_ARG = $(if $(DEVICE),--device $(DEVICE),)

.PHONY: help install check detect-slots import-legacy edit-slots run-hybrid run-hybrid-short run-yolo clean

help:
	@echo "DIP Project quick commands"
	@echo ""
	@echo "make install              Install Python dependencies into .venv"
	@echo "make check                Syntax check yolo_parking_counter.py"
	@echo "make detect-slots         Generate OpenCV slot candidates into $(SLOTS)"
	@echo "make import-legacy        Import old CarParkPos rectangles into $(SLOTS)"
	@echo "make edit-slots           Open one-click rectangle slot editor for $(SLOTS)"
	@echo "make run-hybrid           Run YOLO tracking + polygon slot analysis"
	@echo "make run-hybrid-short     Run first 200 frames for a quick test"
	@echo "make run-yolo             Run basic YOLO vehicle-counting mode"
	@echo "make clean                Remove generated YOLO outputs/metrics"
	@echo ""
	@echo "Override examples:"
	@echo "  make run-hybrid SOURCE=parking_lot_1.mp4"
	@echo "  make detect-slots OPENCV_ROI=0,500,1364,1020 OPENCV_MAX_SLOTS=25"
	@echo "  make edit-slots SLOT_WIDTH=15 SLOT_HEIGHT=20"
	@echo "  make run-hybrid SLOT_MATCH_DISTANCE=120"
	@echo "  make run-hybrid DEVICE=0"
	@echo "  make run-hybrid FRAME_STEP=1 RESIZE_WIDTH="
	@echo "  make run-hybrid-short MAX_FRAMES=80"

install:
	$(PYTHON) -m pip install -r requirements.txt

check:
	$(PYTHON) -m py_compile yolo_parking_counter.py
	$(PYTHON) yolo_parking_counter.py --help >/dev/null

detect-slots:
	$(PYTHON) yolo_parking_counter.py \
		--source $(SOURCE) \
		--detect-slots-opencv \
		--slots-json $(SLOTS) \
		--opencv-max-slots $(OPENCV_MAX_SLOTS) \
		$(OPENCV_ROI_ARG)

import-legacy:
	$(PYTHON) yolo_parking_counter.py \
		--source $(SOURCE) \
		--slots-json $(SLOTS) \
		--import-carparkpos $(CARPARKPOS) \
		--slot-width $(SLOT_WIDTH) \
		--slot-height $(SLOT_HEIGHT)

edit-slots:
	$(PYTHON) yolo_parking_counter.py \
		--source $(SOURCE) \
		--edit-slots \
		--editor-mode rect \
		--slots-json $(SLOTS) \
		--slot-width $(SLOT_WIDTH) \
		--slot-height $(SLOT_HEIGHT)

run-hybrid:
	$(PYTHON) yolo_parking_counter.py \
		--source $(SOURCE) \
		--model $(MODEL) \
		$(DEVICE_ARG) \
		--confidence $(CONF) \
		--learn-slots \
		--slots-json $(SLOTS) \
		--stationary-seconds $(STATIONARY_SECONDS) \
		--movement-threshold $(MOVEMENT_THRESHOLD) \
		--slot-match-distance $(SLOT_MATCH_DISTANCE) \
		--frame-step $(FRAME_STEP) \
		$(RESIZE_WIDTH_ARG) \
		--progress-every $(PROGRESS_EVERY) \
		--output $(OUTPUT) \
		--metrics-csv $(METRICS) \
		$(MAX_FRAMES_ARG)

run-hybrid-short:
	$(MAKE) run-hybrid MAX_FRAMES=$(or $(MAX_FRAMES),200)

run-yolo:
	$(PYTHON) yolo_parking_counter.py \
		--source $(SOURCE) \
		--model $(MODEL) \
		$(DEVICE_ARG) \
		--confidence $(CONF) \
		--output $(OUTPUT) \
		$(MAX_FRAMES_ARG)

clean:
	rm -f output_yolo_*.mp4 output_yolo_*.jpg parking_metrics*.csv
