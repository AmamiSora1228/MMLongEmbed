import sys
import time
import traceback
import functools
from datetime import timedelta

from functools import wraps
from typing import Any, Callable, List


def timer(func: Callable) -> Callable:
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        duration = end_time - start_time
        hms_format = str(timedelta(seconds=int(duration)))
        print(f"⏱️  [Timer] '{func.__name__}' completed in {hms_format} ({duration:.2f}s)")
        return result  # FIX: was missing return statement
    return wrapper

def trap(func) :
    """Trap errors, don't let them escape."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            print(f"\n❌ Error in {func.__name__}: {e}")
            traceback.print_exc()
            sys.exit(1)
    return wrapper