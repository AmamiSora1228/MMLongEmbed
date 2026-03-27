from typing import List, Dict, Any
def dict_to_args(params: Dict[str, Any]) -> List[str]:
    """
    Universal utility to convert a Python dictionary into a CLI argument list.
    - Converts underscores to hyphens (max_model_len -> --max-model-len)
    - Handles Boolean flags (True -> --flag, False/None -> Skip)
    - Handles valued arguments (port: 8000 -> --port 8000)
    """
    arg_list = []
    for key, value in params.items():
        # Skip internal or null values
        if value is None or value is False:
            continue
            
        flag = "--" + key.replace("_", "-")
        
        if value is True:
            # It's a standalone flag
            arg_list.append(flag)
        else:
            # It's a key-value pair
            arg_list.extend([flag, str(value)])
            
    return arg_list