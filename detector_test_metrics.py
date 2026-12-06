#!/usr/bin/env python3
"""Compatibility entry point; detector scoring now lives in keypoint_detector_results/."""
from keypoint_detector_results.detector_test_metrics import (
    THRESHOLDS, frame_metrics, summarize_group, render, main,
)

if __name__ == "__main__":
    main()
