import os
import time
from datetime import timedelta
from functools import wraps
from typing import Any, Callable, List


def timer(func: Callable) -> Callable:
    @wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        start_time = time.perf_counter()
        result = await func(*args, **kwargs)
        end_time = time.perf_counter()
        duration = end_time - start_time
        hms_format = str(timedelta(seconds=int(duration)))
        print(f"⏱️  [Timer] '{func.__name__}' completed in {hms_format} ({duration:.2f}s)")
        return result  # ✅ FIX: 原来缺少 return
    return wrapper


def ensure_directories(arg_name: str, path_fields: List[str]):
    """
    A decorator to automatically create parent directories for specified path fields 
    within a dataclass argument.

    Args:
        arg_name (str): The name of the function argument that holds the dataclass instance.
        path_fields (List[str]): A list of field names in the dataclass that contain file paths.
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            target_args = kwargs.get(arg_name)
            if not target_args and args:
                target_args = args[0]

            if target_args:
                for field_name in path_fields:
                    path = getattr(target_args, field_name, None)
                    
                    if path and isinstance(path, str):
                        directory = os.path.dirname(path)
                        
                        if directory and not os.path.exists(directory):
                            os.makedirs(directory, exist_ok=True)
                            print(f"📁 [DirectoryGuard] Created missing directory: {directory}")
            
            return await func(*args, **kwargs)
        return wrapper
    return decorator