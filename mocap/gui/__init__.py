"""M2.5 desktop GUI (PySide6, software rendered, no OpenGL/GPU).

Run with `python -m mocap.gui` or the `mocap-gui` entry point.

The GUI is a thin shell over the same functions the CLI uses:
  * `mocap.pipeline.run_pipeline` / `export_bvh` run in a separate WORKER
    PROCESS (`mocap.gui.worker`), never in a thread, so a crash or OOM in a
    backend cannot take the window down;
  * `mocap.compare.compare_clip` powers "Compare backends";
  * `mocap.real_clips.startup_check` warns when samples/real/ is empty;
  * the preview plays back from the exported BVH via `mocap.export.bvh`.
"""
__all__ = ["__version__"]
__version__ = "0.1.0"
