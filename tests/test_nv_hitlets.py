"""Offline checks of the NV photon response with controlled calibration
inputs."""

import unittest
from unittest.mock import patch

import numpy as np
import strax

from fuse.plugins.neutron_veto.nvhitlets import NeutronVetoHitlets, energy_to_wavelength


def _hits(times, channels=2000, events=1):
    dtype = [
        ("pmthitEnergy", np.float32),
        ("pmthitTime", np.float64),
        ("pmthitID", np.int16),
        ("evtid", np.int32),
    ] + strax.time_fields
    hits = np.zeros(len(times), dtype=dtype)
    hits["pmthitEnergy"] = 3.0
    hits["pmthitTime"] = times
    hits["pmthitID"] = channels
    hits["evtid"] = events
    hits["time"] = np.asarray(times, dtype=np.int64) + 1_000_000_000
    hits["endtime"] = hits["time"]
    return hits


def _response(hits, *, qe=100.0, ce=1.0, acceptance=1.0, stack=False, seed=42, spe=None):
    if spe is None:
        spe = {
            uid: {"pe": [1.5], "SPE_values": [1.0], "acceptance": acceptance}
            for uid in range(2000, 2120)
        }

    def qe_curve(wavelength):
        return np.full_like(wavelength, qe, dtype=np.float64)

    # Replace only calibration/config descriptors. Use the real plugin's
    # response, output dtype and random sampling without a database.
    with patch.multiple(
        NeutronVetoHitlets,
        nveto_pmt_qe=[qe_curve] * 120,
        nveto_spe_parameters=spe,
        ce_scaling=ce,
        stack_hitlets=stack,
    ):
        plugin = NeutronVetoHitlets()
        plugin.rng = np.random.default_rng(seed)
        return plugin.compute(hits)


class TestNVHitlets(unittest.TestCase):
    def test_empty_input_or_no_nv_channels(self):
        for hits in (_hits([]), _hits([10, 20], channels=[1999, 2120])):
            result = _response(hits, spe={}, stack=True)
            self.assertEqual(len(result), 0)
            self.assertEqual(result.dtype, np.dtype(NeutronVetoHitlets.dtype))

    def test_all_rejected(self):
        for options in (dict(qe=0), dict(ce=0), dict(acceptance=0)):
            for stack in (True, False):
                self.assertEqual(len(_response(_hits([1, 2]), stack=stack, **options)), 0)

    def test_channels_sorting_and_absolute_time(self):
        hits = _hits([7, 6, 5, 4], channels=[1999, 2119, 2000, 2120])
        original = hits.copy()
        result = _response(hits)
        np.testing.assert_array_equal(result["channel"], [2000, 2119])
        np.testing.assert_array_equal(result["time"], [1_000_000_005, 1_000_000_006])
        np.testing.assert_array_equal(result["area"], [1.5, 1.5])
        np.testing.assert_array_equal(strax.endtime(result), result["time"] + 10)
        np.testing.assert_array_equal(hits, original)

    def test_seeded_probability_and_charge(self):
        hits = _hits(np.arange(256))
        spe = {"2000": {"pe": [1.0, 2.0], "SPE_values": [0.25, 0.75], "acceptance": 0.5}}
        # 50% QE times 0.5 CE times 0.5 SPE acceptance gives p = 0.125.
        rng = np.random.default_rng(21)
        selected = rng.binomial(1, np.full(len(hits), 0.125)).astype(bool)
        charge = rng.choice([1.0, 2.0], p=[0.25, 0.75], size=np.count_nonzero(selected))
        for _ in range(2):
            result = _response(hits, qe=50, ce=0.5, seed=21, spe=spe)
            np.testing.assert_array_equal(result["time"], hits["time"][selected])
            np.testing.assert_array_equal(result["area"], charge)

    def test_stacking_preserves_event_and_channel(self):
        # Event 9 has a chain of hits with gaps of 8, 8 and 9 ns on PMT 2000.
        # A second event and another PMT overlap this chain in absolute time.
        hits = _hits(
            [0, 2, 4, 8, 16, 25],
            channels=[2000, 2000, 2001, 2000, 2000, 2000],
            events=[9, 1, 9, 9, 9, 9],
        )
        hits["pmthitTime"][1] = 0.0
        stacked = _response(hits, stack=True)
        np.testing.assert_array_equal(stacked["time"] - 1_000_000_000, [0, 2, 4, 25])
        np.testing.assert_array_equal(stacked["channel"], [2000, 2000, 2001, 2000])
        np.testing.assert_array_equal(stacked["area"], [4.5, 1.5, 1.5, 1.5])
        self.assertEqual(stacked["area"].sum(), _response(hits)["area"].sum())

    def test_invalid_calibration(self):
        with self.assertRaisesRegex(ValueError, "PMT 2000"):
            _response(_hits([0]), spe={})
        for qe in (-1, 101, np.nan):
            with self.assertRaisesRegex(ValueError, "probability"):
                _response(_hits([0]), qe=qe)

    def test_wavelength_units(self):
        self.assertAlmostEqual(energy_to_wavelength(3.0), 413.3, delta=0.2)


if __name__ == "__main__":
    unittest.main()
