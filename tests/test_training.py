import json

import numpy as np
import torch

from amt.config import Config
from amt.data.cache import Piece
from amt.training.loop import train
from amt.utils.provenance import collect_run_info


def _piece(stem: str, T: int = 300, seed: int = 0) -> Piece:
    rng = np.random.default_rng(seed)
    frame = np.zeros((88, T), np.uint8)
    onset = np.zeros((88, T), np.uint8)
    for p, s in ((39, 10), (43, 100), (46, 200)):
        frame[p, s:s + 40] = 1
        onset[p, s] = 1
    cqt = (rng.normal(-40, 8, (88, T)) + 30 * frame).astype(np.float16)
    on = np.array([s / 62.5 for s in (10, 100, 200)])
    return Piece(stem, cqt, frame, onset, ref_onsets=on, ref_offsets=on + 40 / 62.5,
                 ref_pitches=np.array([60, 64, 67]))


def test_collect_run_info_fields():
    info = collect_run_info({"args": {"seed": 3}})
    for key in ("git_commit", "git_dirty", "python", "versions", "argv", "started_utc"):
        assert key in info
    assert info["args"] == {"seed": 3}


def test_checkpoints_record_resolved_epochs_and_run_info(tmp_path):
    cfg = Config()
    cfg.train.batch_size = 2
    cfg.train.segment_frames = 64
    cfg.train.device = "cpu"
    assert cfg.train.epochs != 1
    pieces = [_piece("a", seed=0), _piece("b", seed=1)]
    train(cfg, pieces, pieces, tmp_path, epochs=1, steps_per_epoch=2, log=lambda *_: None,
          run_info={"args": {"epochs": 1}})

    best = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=True)
    assert best["config"]["train"]["epochs"] == 1          # the override, not the YAML default
    assert best["run_info"]["epochs"] == 1
    assert best["run_info"]["total_steps"] == 2
    assert best["run_info"]["args"] == {"epochs": 1}
    last = torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False)
    assert "scaler" in last
    assert json.loads((tmp_path / "run_info.json").read_text())["steps_per_epoch"] == 2
    assert Config.from_yaml(tmp_path / "config.yaml").train.epochs == 1
    assert len(json.loads((tmp_path / "history.json").read_text())) == 1
