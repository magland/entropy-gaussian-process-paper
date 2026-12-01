"""Fetch the Neuropixels recording of Section 5.4 from DANDI 001290 (macaque V1), by streaming.

Saves data/np_ap_<t0>_<dur>s.npy with shape (n, n_channels), int16 ADC units (Delta = 1).
"""
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import remfile

ASSET = "78c99d23-da88-4ecd-9086-c488a126eac5"  # dandiset 001290 v0.260827.1449
URL = f"https://api.dandiarchive.org/api/assets/{ASSET}/download/"
RATE = 30000
T0, DUR = 100, 120  # seconds
STREAM = sys.argv[1] if len(sys.argv) > 1 else "AP"
if STREAM == "LF":
    RATE, T0, DUR = 2500, 0, 599
CHANNELS = list(range(128, 192))  # one chunk column block; all 64 channels come with each chunk anyway

out = Path(__file__).parent / "data"
out.mkdir(exist_ok=True)
t = time.time()
f = h5py.File(remfile.File(URL), "r")
d = f[f"acquisition/ElectricalSeries{STREAM}Imec/data"]
a, b = T0 * RATE, (T0 + DUR) * RATE
x = d[a:b, CHANNELS[0]:CHANNELS[-1] + 1]
np.save(out / f"np_{STREAM.lower()}_{T0}_{DUR}s.npy", x)
print(x.shape, x.dtype, f"{time.time() - t:.0f}s")
