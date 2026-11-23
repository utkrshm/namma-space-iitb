"""Keep optional Apple integration tests out of ordinary collection.

Set EVAL_APPLE_TESTS=1 only in the Apple environment with its real artifacts.
"""

import os

collect_ignore = []
if os.environ.get("EVAL_APPLE_TESTS") != "1":
    collect_ignore = ["test_apple_depth_pro2.py", "test_apple_depth_pro2_video.py"]


def pytest_report_header():
    if collect_ignore:
        return "Apple artifact tests excluded: set EVAL_APPLE_TESTS=1 with real dependencies and artifacts"
