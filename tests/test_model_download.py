"""Tests for the shared model downloader (mocap.model_download) and the GUI
first-run model-download dialog (Part D4: no models bundled in the build)."""
from __future__ import annotations

import os
import zipfile

import numpy as np
import pytest

from mocap.config import load_config
from mocap.model_download import download_models, first_run_models, missing_models, model_entries


def test_model_entries_match_config():
    cfg = load_config()
    ents = model_entries(cfg)
    by = {(e["group"], e["name"]): e for e in ents}
    assert ("mediapipe", "mediapipe") in by and not by[("mediapipe", "mediapipe")]["zip"]
    assert ("hands", "hand landmarker") in by and not by[("hands", "hand landmarker")]["optional"]
    assert ("hands", "rtmpose hand") in by and by[("hands", "rtmpose hand")]["zip"]
    assert ("face", "face landmarker") in by
    assert ("rtmpose", "rtmpose-m") in by and by[("rtmpose", "rtmpose-m")]["zip"]
    # lifters are verified only (never downloaded by this tool)
    lf = [e for e in ents if e["group"] == "lifter"]
    assert lf and all(e["check_only"] for e in lf)
    # --only filters to one group
    assert {e["group"] for e in model_entries(cfg, only="hands")} == {"hands"}
    # paths resolve under the project root and end with the config file names
    assert by[("mediapipe", "mediapipe")]["path"].name == "pose_landmarker_heavy.task"


def test_first_run_models_offers_mediapipe_set_only():
    cfg = load_config()
    ents = first_run_models(cfg)
    assert [e["name"] for e in ents] == ["mediapipe", "hand landmarker", "face landmarker"]
    assert all(not e["optional"] for e in ents)
    # rtmpose user: the backend models are offered too, but the optional
    # RTMPose hand model and the research-only lifters are not
    cfg["pose2d"]["backend"] = "rtmpose"
    names_r = [e["name"] for e in first_run_models(cfg)]
    assert "rtmpose-m" in names_r and "mediapipe" in names_r
    assert "rtmpose hand" not in names_r and "MotionBERT-Lite" not in names_r


def test_download_models_from_file_url(tmp_path):
    """Offline end-to-end download: plain file and zip-with-onnx via file://."""
    cfg = load_config()
    src_plain = tmp_path / "src_plain.bin"
    src_plain.write_bytes(b"plain-model-bytes")
    src_zip = tmp_path / "src.zip"
    with zipfile.ZipFile(src_zip, "w") as zf:
        zf.writestr("inner/readme.txt", "meta")
        zf.writestr("inner/deep/model.onnx", b"onnx-bytes")
    dest_plain = tmp_path / "models" / "plain.task"
    dest_zip = tmp_path / "models" / "zip.onnx"
    ents = [
        {"name": "plain", "group": "mediapipe", "path": dest_plain, "url": src_plain.as_uri(),
         "zip": False, "optional": False, "check_only": False},
        {"name": "zipped", "group": "hands", "path": dest_zip, "url": src_zip.as_uri(),
         "zip": True, "optional": False, "check_only": False},
    ]
    lines: list[str] = []
    res = download_models(cfg, entries=ents, log=lines.append)
    assert res["ok"] is True
    assert dest_plain.read_bytes() == b"plain-model-bytes"
    assert dest_zip.read_bytes() == b"onnx-bytes"
    assert [r["status"] for r in res["results"]] == ["downloaded", "downloaded"]
    # second run: files exist -> present, nothing downloaded
    res2 = download_models(cfg, entries=ents, log=lines.append)
    assert res2["ok"] is True and [r["status"] for r in res2["results"]] == ["present", "present"]


def test_download_models_reports_failure_without_raising(tmp_path):
    cfg = load_config()
    ents = [{"name": "broken", "group": "mediapipe", "path": tmp_path / "x.task",
             "url": (tmp_path / "does_not_exist.bin").as_uri(), "zip": False,
             "optional": False, "check_only": False}]
    res = download_models(cfg, entries=ents, log=lambda *_a: None)
    assert res["ok"] is False and res["results"][0]["status"] == "failed"
    assert not (tmp_path / "x.task").exists()


def test_download_models_falls_back_to_mirror_url(tmp_path):
    """Regression: the RTMW primary URL 404s and the config mirror
    (pose2d.rtmw.model_fallback_url) was never used.  A failed primary
    download must retry the mirror; both failing still reports failed."""
    cfg = load_config()
    src = tmp_path / "mirror.bin"
    src.write_bytes(b"mirror-bytes")
    dest = tmp_path / "models" / "m.onnx"
    ents = [{"name": "rtmw-l", "group": "rtmpose", "path": dest,
             "url": (tmp_path / "missing.zip").as_uri(),
             "fallback_url": src.as_uri(), "zip": False,
             "optional": True, "check_only": False}]
    lines: list[str] = []
    res = download_models(cfg, entries=ents, log=lines.append)
    assert res["ok"] is True and res["results"][0]["status"] == "downloaded"
    assert dest.read_bytes() == b"mirror-bytes"
    assert any("trying mirror" in t for t in lines)
    # both URLs broken -> failed, no partial file left behind
    dest2 = tmp_path / "models" / "m2.onnx"
    ents[0] = {**ents[0], "path": dest2,
               "fallback_url": (tmp_path / "also_missing.bin").as_uri()}
    res2 = download_models(cfg, entries=ents, log=lambda *_a: None)
    assert res2["ok"] is False and res2["results"][0]["status"] == "failed"
    assert not dest2.exists()


def test_rtmw_entry_carries_config_mirror():
    cfg = load_config()
    rtmw = [e for e in model_entries(cfg) if e["name"] == "rtmw-l"]
    assert len(rtmw) == 1
    assert rtmw[0]["fallback_url"] == cfg["pose2d"]["rtmw"]["model_fallback_url"]
    assert rtmw[0]["fallback_url"] != rtmw[0]["url"]


def test_check_only_entry_reports_missing(tmp_path):
    cfg = load_config()
    ents = [{"name": "MotionBERT-Lite", "group": "lifter", "path": tmp_path / "m.onnx",
             "url": "https://example.invalid/src", "zip": False, "optional": True,
             "check_only": True}]
    res = download_models(cfg, entries=ents, log=lambda *_a: None)
    assert res["ok"] is False and res["results"][0]["status"] == "missing"
    (tmp_path / "m.onnx").write_bytes(b"x")
    res2 = download_models(cfg, entries=ents, log=lambda *_a: None)
    assert res2["ok"] is True and res2["results"][0]["status"] == "present"


def test_missing_models_lists_only_missing_downloadables(tmp_path):
    cfg = load_config()
    cfg["pose2d"]["mediapipe"]["model"] = str(tmp_path / "pose.task")
    miss = missing_models(cfg, only="mediapipe")
    assert len(miss) == 1 and miss[0]["path"] == tmp_path / "pose.task"
    (tmp_path / "pose.task").write_bytes(b"x")
    assert missing_models(cfg, only="mediapipe") == []


def test_gui_first_run_dialog_lists_missing_models(tmp_path, monkeypatch):
    pytest.importorskip("PySide6.QtWidgets")  # QtWidgets, not PySide6: skip when system Qt libs (libEGL) are missing
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox

    from mocap.gui.main_window import MainWindow

    # config in a clean root: project_root = tmp_path, no models/ there
    (tmp_path / "mocap").mkdir()
    cfg_src = (load_config()["_path"])
    import shutil
    shutil.copyfile(cfg_src, tmp_path / "mocap" / "config.yaml")
    seen: dict = {}

    def fake_exec(self) -> int:
        seen["title"] = self.windowTitle()
        seen["info"] = self.informativeText()
        return 0  # close with no button pressed ("Later")

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
    app = QApplication.instance() or QApplication([])
    w = MainWindow(settings_path=tmp_path / "s.json",
                   config_path=str(tmp_path / "mocap" / "config.yaml"), auto_check=False)
    try:
        assert w._missing_first_run_models()  # clean folder -> models missing
        w._first_run_models()
        assert "Download models" in seen.get("title", "")
        assert str(tmp_path / "models") in seen.get("info", "")
        assert "pose_landmarker_heavy.task" in seen.get("info", "")
        assert "hand_landmarker.task" in seen.get("info", "")
        assert w._model_dl_thread is None  # "Later" never starts a download
        # the completion slot is safe with a failed result and logs it
        w._model_download_done({"ok": False, "results": [{"status": "failed", "message": "boom"}]})
        assert any("download incomplete" in t for t in w._job_log)
    finally:
        w.close()
    app.processEvents()
