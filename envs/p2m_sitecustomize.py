"""sitecustomize for the pipeline env (.envs/p2m), installed by slurm/setup_env.sbatch into its site-packages.

Wayne State Grid (glibc 2.17; found 2026-12-06): when open3d is loaded *after* certain other native libraries (torch;
trimesh's dependency stack), the process segfaults at exit inside libstdc++'s thread-local destructor fallback
(glibc < 2.18 has no __cxa_thread_atexit_impl): rc 139 after all outputs are written, which would also fail
`set -e` jobs. Loading open3d first avoids it in every order tested (tests/test_import_order.py). Python runs this
file at start-up, before any script imports, so the order no longer depends on each script. Costs ~0.5 s per process.
"""
try:
    import open3d  # noqa: F401
except Exception:  # never block interpreter start-up
    pass
