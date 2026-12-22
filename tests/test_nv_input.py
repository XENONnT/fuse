"""Offline regressions for the G4 input reader, with times in ns and deposits
in keV."""

import logging
from unittest.mock import patch

import awkward as ak
import numpy as np
import pytest

from fuse.plugins.micro_physics.input import file_loader

SEED = 42
SPACING = 1024
RATE = 1e9 / SPACING
START = 1_000_000_000
LOG = logging.getLogger(__name__)


def _read(events, *, nv=True, **options):
    """Replace only ROOT I/O.

    Each row is (event ID, [(time, energy, is_NR)], [hit times]).
    """
    config = dict(event_rate=RATE, fixed_event_spacing=True, log=LOG)
    config.update(options)
    if nv:
        config["neutron_veto_output"] = True
    reader = file_loader(".", "synthetic.root", np.random.default_rng(SEED), **config)
    tpc = ak.Array(
        {
            "x": [[0.0 for _ in deposits] for _, deposits, _ in events],
            "t": [[float(t) for t, _, _ in deposits] for _, deposits, _ in events],
            "ed": [[float(e) for _, e, _ in deposits] for _, deposits, _ in events],
            "eventid": [[eid for _ in deposits] for eid, deposits, _ in events],
            "type": [
                ["neutron" if nr else "e-" for _, _, nr in deposits] for _, deposits, _ in events
            ],
            "edproc": [
                ["hadElastic" if nr else "eIoni" for _, _, nr in deposits]
                for _, deposits, _ in events
            ],
        }
    )
    source = (tpc, len(events), 0, len(events))
    if nv:
        hits = ak.Array(
            {
                "pmthitTime": [[float(t) for t in times] for _, _, times in events],
                "pmthitEnergy": [[3.0 for _ in times] for _, _, times in events],
                "pmthitID": [[2000 for _ in times] for _, _, times in events],
                "evtid": [[eid for _ in times] for eid, _, times in events],
            }
        )
        source += (hits,)
    with patch.object(reader, "_load_root_file", return_value=source):
        chunks = list(reader.output_chunk())
    assert chunks
    for i, chunk in enumerate(chunks):
        assert len(chunk) == (5 if nv else 4)
        _, left, right, done = chunk[:4]
        assert left < right
        assert bool(done) == (i == len(chunks) - 1)
        if i:
            assert chunks[i - 1][2] == left
        for data in (chunk[0], *chunk[4:]):
            assert np.all(np.diff(data["time"]) >= 0)
            assert np.all((left <= data["time"]) & (data["time"] < right))
    return chunks


def _join(chunks, index):
    return np.concatenate([chunk[index] for chunk in chunks])


@pytest.mark.parametrize(
    "rate,subtract,offset", [(RATE, True, START - 100), (RATE, False, START), (0, True, 0)]
)
def test_shared_origin_and_time_switches(rate, subtract, offset):
    events = [(42, [(180, 2, True), (150, 1, True)], [190, 100])]
    chunks = _read(events, event_rate=rate, subtract_first_interaction_time=subtract)
    tpc, nv = _join(chunks, 0), _join(chunks, 4)
    np.testing.assert_array_equal(tpc["time"], np.array([150, 180]) + offset)
    np.testing.assert_array_equal(nv["time"], np.array([100, 190]) + offset)
    np.testing.assert_array_equal(tpc["ed"], [1, 2])
    assert tpc["time"][0] - nv["time"][0] == 50


@pytest.mark.parametrize("fixed", [True, False])
def test_one_sided_and_empty_rows_do_not_shift_pairing(fixed):
    events = [
        (7, [(150, 1, True)], [100]),
        (13, [], [300]),
        (26, [(400, 3, False)], []),
        (45, [], []),
        (99, [(800, 2, True)], [835]),
    ]
    chunks = _read(events, fixed_event_spacing=fixed)
    tpc, nv = _join(chunks, 0), _join(chunks, 4)
    np.testing.assert_array_equal(np.sort(tpc["eventid"]), [7, 26, 99])
    np.testing.assert_array_equal(np.sort(nv["evtid"]), [7, 13, 99])
    tpc_times = dict(zip(tpc["eventid"], tpc["time"]))
    nv_times = dict(zip(nv["evtid"], nv["time"]))
    assert tpc_times[7] - nv_times[7] == 50
    assert nv_times[99] - tpc_times[99] == 35


@pytest.mark.parametrize("nv", [True, False])
def test_nr_selection_strict_threshold_only_filters_tpc(nv):
    events = [
        (10, [(10, 1, True), (20, 4.5, False)], [15]),
        (20, [(10, 1, True), (20, 5.0, False)], [15]),
        (30, [(10, 1, False)], [20]),
        (40, [(10, 0, True)], [15]),
        (50, [(10, 2, True)], [25]),
    ]
    chunks = _read(events, nv=nv, cut_nr_only=True, maximal_er_energy=5.0)
    tpc = _join(chunks, 0)
    np.testing.assert_array_equal(tpc["eventid"], [10, 10, 50])
    if nv:
        hits = _join(chunks, 4)
        np.testing.assert_array_equal(hits["evtid"], [10, 20, 30, 40, 50])
        np.testing.assert_array_equal(hits["time"][[0, 4]] - tpc["time"][[0, 2]], [5, 15])


def test_tpc_only_keeps_preselection_before_sampling():
    events = [
        (10, [(4, 1, True)], []),
        (20, [(7, 0, True)], []),
        (30, [(9, 2, True)], []),
    ]
    chunks = _read(events, nv=False, fixed_event_spacing=False)
    tpc = _join(chunks, 0)
    expected = np.random.default_rng(SEED).uniform(0, 3 * SPACING, size=2).astype(np.int64)
    np.testing.assert_array_equal(tpc["eventid"], [10, 30])
    np.testing.assert_array_equal(tpc["time"], np.sort(expected))


def test_delay_cut_is_relative_to_common_origin_and_strict():
    events = [(7, [(149, 1, True), (150, 2, True)], [100, 150, 151])]
    chunks = _read(events, cut_delayed=50)
    np.testing.assert_array_equal(_join(chunks, 0)["time"], [START + 49])
    np.testing.assert_array_equal(_join(chunks, 4)["time"], [START])


@pytest.mark.parametrize("nv", [False, True])
def test_split_after_gap_does_not_duplicate_or_lose_records(nv):
    events = [(eid, [(100, 1, True), (100, 2, True)], [100, 101]) for eid in [2, 5, 8]]
    options = dict(separation_scale=100, n_interactions_per_chunk=1)
    if nv:
        options["file_size_limit"] = 1e-6
    chunks = _read(events, nv=nv, **options)
    assert len(chunks) == 3
    for i, (chunk, event) in enumerate(zip(chunks, events)):
        eid = event[0]
        np.testing.assert_array_equal(chunk[0]["eventid"], [eid, eid])
        np.testing.assert_array_equal(chunk[0]["ed"], [1, 2])
        np.testing.assert_array_equal(chunk[0]["time"], [START + i * SPACING] * 2)
        if nv:
            np.testing.assert_array_equal(chunk[4]["evtid"], [eid, eid])
            np.testing.assert_array_equal(chunk[4]["time"] - chunk[0]["time"], [0, 1])


def test_sub_ns_arrival_order_before_time_quantization():
    chunks = _read([(7, [(150.9, 2, True), (150.1, 1, True)], [100.0, 122.8, 122.2])])
    tpc, nv = _join(chunks, 0), _join(chunks, 4)
    np.testing.assert_array_equal(tpc["time"], [START + 50, START + 50])
    np.testing.assert_array_equal(tpc["ed"], [1, 2])
    np.testing.assert_allclose(nv["pmthitTime"], [0, 22.2, 22.8])


@pytest.mark.parametrize("fixed", [True, False])
def test_empty_and_rejected_rows_keep_original_clock_slots(fixed):
    events = [
        (2, [(10, 1, True)], [5]),
        (4, [], []),
        (7, [(10, 2, False)], [12]),
        (9, [(10, 3, True)], [11]),
    ]
    chunks = _read(events, fixed_event_spacing=fixed, cut_nr_only=True)
    nv = _join(chunks, 4)
    shifts = START + SPACING * np.arange(4)
    if not fixed:
        shifts = np.sort(
            np.random.default_rng(SEED).uniform(0, 4 * SPACING, size=4).astype(np.int64)
        )
    np.testing.assert_array_equal(_join(chunks, 0)["eventid"], [2, 9])
    np.testing.assert_array_equal(nv["evtid"], [2, 7, 9])
    np.testing.assert_array_equal(nv["time"], shifts[[0, 2, 3]] + [0, 2, 1])


@pytest.mark.parametrize("rate,subtract", [(RATE, True), (RATE, False), (0, True)])
def test_nr_only_preserves_nv_photons_and_chunk_boundaries(rate, subtract):
    events = [
        (1, [(10, 3, False)], [12, 14]),
        (2, [], [1024]),
        (3, [(2048, 1, False)], []),
        (4, [(3072, 2, True)], [3071]),
    ]
    options = dict(
        event_rate=rate,
        subtract_first_interaction_time=subtract,
        separation_scale=100,
        file_size_limit=1e-6,
    )
    reference = _read(events, **options)
    selected = _read(events, cut_nr_only=True, **options)
    assert len(selected) == len(reference) == 4
    for before, after in zip(reference, selected):
        assert before[1:4] == after[1:4]
        np.testing.assert_array_equal(after[4], before[4])
    np.testing.assert_array_equal(_join(selected, 4)["evtid"], [1, 1, 2, 4])
    tpc = _join(reference, 0)
    np.testing.assert_array_equal(_join(selected, 0), tpc[tpc["eventid"] == 4])


def test_nr_only_uses_full_energy_and_original_nv_delay():
    # Late ER energy rejects the TPC event. Its first deposit still sets time zero.
    events = [(7, [(10, 1, True), (40, 10, False)], [12, 13])]
    chunks = _read(events, cut_nr_only=True, cut_delayed=3)
    assert not len(_join(chunks, 0))
    np.testing.assert_array_equal(_join(chunks, 4)["time"], [START + 2])


def test_no_rows_after_selection_gives_one_empty_chunk():
    chunks = _read([(7, [(1, 3, False)], [2])], cut_nr_only=True, cut_delayed=1)
    assert len(chunks) == 1
    assert not len(chunks[0][0]) and not len(chunks[0][4])


def test_joint_input_requires_root():
    loader = file_loader(".", "input.csv", np.random.default_rng(SEED), neutron_veto_output=True)
    with pytest.raises(ValueError, match="ROOT"):
        next(loader.output_chunk())


def _tree_reader(ids, *, missing=False, by_id=False):
    """Exercise ROOT field mapping with a minimal in-memory tree."""

    class Tree:
        def keys(self):
            return [] if missing else ["pmthitTime", "pmthitID", "pmthitEnergy"]

        def arrays(self, fields, *args, **kwargs):
            if fields == "eventid":
                return ak.Array({"eventid": ids})
            if "x_pri" in fields:
                return ak.Array({name: [[3.0, 5.0], []] for name in fields})
            if "pmthitTime" in fields:
                return ak.Array(
                    {
                        "pmthitTime": [[1e-9, 8e-9], [9e-9]],
                        "pmthitID": [[1050, 2001], [2119]],
                        "pmthitEnergy": [[2.1, 2.2], [3.1]],
                    }
                )
            return ak.Array({"x": [[0.0], [1.0]], "t": [[10.0], [8.0]], "ed": [[1.0], [2.0]]})

    reader = file_loader(
        ".",
        "synthetic.root",
        np.random.default_rng(SEED),
        log=LOG,
        neutron_veto_output=True,
        fixed_event_spacing=True,
        cut_by_eventid=by_id,
    )
    with patch.object(reader, "_get_ttree", return_value=(Tree(), len(ids))):
        return list(reader.output_chunk())


def test_primary_positions_and_non_nv_channels():
    chunks = _tree_reader([3, 7])
    tpc, nv = _join(chunks, 0), _join(chunks, 4)
    np.testing.assert_array_equal(tpc["x_pri"], [3.0, np.nan])
    np.testing.assert_array_equal(nv["pmthitID"], [2001, 2119])
    np.testing.assert_array_equal(nv["evtid"], [3, 7])
    np.testing.assert_array_equal(tpc["time"] - nv["time"], [2, -1])


def test_invalid_root_input_is_rejected():
    with pytest.raises(ValueError, match="unique"):
        _tree_reader([7, 7])
    with pytest.raises(ValueError, match="sorted"):
        _tree_reader([7, 5], by_id=True)
    with pytest.raises(ValueError, match="Missing NV branches"):
        _tree_reader([3, 7], missing=True)
    with pytest.raises(ValueError, match="int32"):
        _tree_reader([3, 2**31])


def test_context_opt_in_and_config_resolution(tmp_path):
    from fuse.context import microphysics_context
    from fuse.plugins.micro_physics import ChunkInput, ChunkInputWithNV
    from fuse.plugins.neutron_veto import NeutronVetoHitlets

    plain = microphysics_context(output_folder=str(tmp_path / "plain"))
    joint = microphysics_context(
        output_folder=str(tmp_path / "joint"),
        simulation_config_file="test_nv.json",
        clustering_method="lineage",
        nv_output=True,
    )
    assert plain._plugin_class_registry["geant4_interactions"] is ChunkInput
    assert "nv_pmthits" not in plain._plugin_class_registry
    assert joint._plugin_class_registry["geant4_interactions"] is ChunkInputWithNV
    assert joint._plugin_class_registry["nv_pmthits"] is ChunkInputWithNV
    assert joint._plugin_class_registry["nv_hitlets"] is NeutronVetoHitlets
    for key in ("nveto_pmt_qe", "nveto_spe_parameters", "ce_scaling"):
        assert "test_nv.json" in joint.config[key]
