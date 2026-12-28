
import numpy as np
from scipy.io import savemat

from machinepulse.industrial.ims import load_ims_windows
from machinepulse.industrial.paderborn import bearing_code_label, load_paderborn_windows


def test_paderborn_code_labels_and_mat_loader(tmp_path):
    assert bearing_code_label("K001") == "normal"
    assert bearing_code_label("KI01") == "inner_race"
    assert bearing_code_label("KA01") == "outer_race"
    savemat(tmp_path / "N15_M07_F10_KI01_1.mat", {"vibration_1": np.arange(8192)})
    windows = load_paderborn_windows(tmp_path, window_samples=4096, stride_samples=4096)
    assert len(windows) == 2
    assert windows[0].bearing_code == "KI01"
    assert windows[0].signal.shape == (4096,)


def test_ims_text_loader(tmp_path):
    test_root = tmp_path / "1st_test"
    test_root.mkdir()
    np.savetxt(test_root / "2004.02.12.10.32.39", np.arange(8192).reshape(-1, 1))
    windows = load_ims_windows(tmp_path, test="1st_test", window_samples=4096, stride_samples=4096)
    assert len(windows) == 2
