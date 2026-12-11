"""Make src.data read the ERA5 file with h5py (this machine's xarray lacks a netCDF engine)."""
import sys, types
import numpy as np, pandas as pd, h5py

class _Var:
    def __init__(self, v): self.values = v

class _DS:
    def __init__(self, path): self.f = h5py.File(path, "r")
    def __enter__(self): return self
    def __exit__(self, *a): self.f.close()
    @property
    def time(self):
        h = self.f["time"][:]
        return _Var((pd.Timestamp("1959-01-01") + pd.to_timedelta(h, unit="h")).values)
    @property
    def county_id(self):
        return _Var(np.array([c.decode() for c in self.f["county_id"][:]]))
    def __getitem__(self, k):
        return _Var(np.array(self.f[k][:]))

fake = types.ModuleType("xarray")
fake.open_dataset = lambda path, *a, **k: _DS(path)
sys.modules["xarray"] = fake
