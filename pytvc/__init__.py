
def get_backend(name="python"):
    """Select an explicit backend without changing simulation configuration."""
    from importlib import import_module

    if name not in ("python", "cpp"):
        raise ValueError("backend must be 'python' or 'cpp'")
    return import_module(f"pytvc.{name}")
