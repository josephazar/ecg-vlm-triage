"""Linear transfer from a frozen diagnostic ECG network trained on Brazilian CODE recordings."""
import hashlib
import os

import joblib
import numpy as np
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

from protocol import RESULTS, RUN, asset, manifest, operating_point, save_json, save_predictions, split

CHECKSUM = "93232c0dcecf2ac62cfa17758b86beb6bbf1fff36a4fb228f383b03af181a661"


def model_input(rid):
    # The shared WFDB-derived signal has standard lead order and physical mV units.
    wave = np.load(asset(rid, ".npy"))
    assert wave.shape == (12, 1000) and np.isfinite(wave).all()
    signal = (2 * resample_poly(wave, 4, 1, axis=1)).T
    return np.pad(signal, ((48, 48), (0, 0)))


def main():
    ncpu = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    tf.config.threading.set_intra_op_parallelism_threads(ncpu)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    path = RUN / "checkpoints" / "ribeiro.hdf5"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CHECKSUM
    original = tf.keras.models.load_model(path, compile=False)
    assert original.input_shape == (None, 4096, 12) and original.output_shape == (None, 6)
    readout = original.layers[-1]
    frozen = tf.keras.Model(original.inputs, readout.input)
    frames = {part: split(manifest(), part) for part in ("train", "validation", "test")}
    matrices = {}
    for part, frame in frames.items():
        vectors = []
        for index in range(0, len(frame), 16):
            group = frame.iloc[index:index + 16]
            batch = np.stack([model_input(rid) for rid in group.record_id])
            features = frozen(batch, training=False)
            if index == 0:
                np.testing.assert_allclose(readout(features), original(batch, training=False), atol=1e-5)
            vectors.append(features.numpy().reshape(len(group), -1))
        matrices[part] = np.concatenate(vectors)
        assert np.isfinite(matrices[part]).all()
        print(part, matrices[part].shape, flush=True)
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=5000, random_state=42))
    probe.fit(matrices["train"], frames["train"].label)
    val = probe.predict_proba(matrices["validation"])[:, 1]
    threshold = operating_point(frames["validation"].label, val)
    out = RESULTS / "code_probe"
    save_predictions(out, frames["validation"], val, threshold, "validation")
    save_predictions(out, frames["test"], probe.predict_proba(matrices["test"])[:, 1], threshold, "test")
    joblib.dump(probe, out / "probe.joblib")
    save_json(out / "complete.json", {"threshold": threshold, "n_train": len(frames["train"]),
              "features": matrices["train"].shape[1], "weights_sha256": CHECKSUM,
              "release": "10.5281/zenodo.3765717", "amplitude_scale_from_mV": 2, "resampled_hz": 400})


if __name__ == "__main__":
    main()
