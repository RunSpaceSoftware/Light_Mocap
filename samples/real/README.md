# Drop your real clip here

Put a video of a **moving person** in this folder (`samples/real/`).

- Formats: `.mp4`, `.mov`, `.mkv`, `.avi`, `.m4v`, `.webm` (H.264/H.265/MP4V; phone HEVC should work via FFmpeg).
- One full-body person in frame the whole time, fixed camera, good light.
- 5-20 seconds at 30 or 60 fps is plenty for a first check.
- Portrait or landscape both work; phone rotation metadata is handled.

Why: every measurement so far (Gate 1, Gate 2, the MediaPipe-vs-RTMPose
recommendation) was made on `samples/synthetic_walk.mp4`, a generated
mannequin clip. Those results are **provisional (synthetic only)**.
`mocap bench`, the GUI and `mocap compare` pick up clips from this folder;
`mocap bench` and the GUI warn at startup while it is empty.

Good first checks once a clip is here:

```powershell
mocap bench samples/real/your_clip.mp4
mocap compare samples/real/your_clip.mp4 -o compare_report.md
mocap-gui
```
