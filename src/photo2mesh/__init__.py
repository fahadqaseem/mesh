"""photo2mesh: multi-view photos → lightweight, high-fidelity (anisotropic) meshes."""
__version__ = "0.1.0"

# Import order guard (Wayne State Grid, glibc 2.17; found 2026-12-06): if torch is imported before open3d, the
# process segfaults at exit inside libstdc++'s thread-local destructor fallback (glibc < 2.18 has no
# __cxa_thread_atexit_impl), so every job would end with rc 139 after its outputs are written. Loading open3d first
# avoids it (tests/test_import_order.py). Costs ~0.5 s per process; skipped when open3d is not installed.
try:
    import open3d as _open3d  # noqa: F401
except ImportError:
    pass
