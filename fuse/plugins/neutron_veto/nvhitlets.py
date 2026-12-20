import numpy as np
import scipy.constants as const
import strax
import straxen
from sklearn.cluster import DBSCAN

from ...dtypes import neutron_veto_hitlet_dtype
from ...plugin import FuseBasePlugin

export, __all__ = strax.exporter()


@export
class NeutronVetoHitlets(FuseBasePlugin):
    """Convert neutron veto PMT photons to simulated hitlets.

    The response models arrival time, channel and area in PE. Each
    output occupies one 10 ns sample. Waveform shape fields are left at
    zero.
    """

    __version__ = "0.0.2"

    depends_on = "nv_pmthits"
    provides = "nv_hitlets"
    data_kind = "nv_hitlets"
    dtype = neutron_veto_hitlet_dtype + strax.interval_dtype

    nveto_pmt_qe = straxen.URLConfig(
        default="nveto_pmt_qe://resource://simulation_config://"
        "SIMULATION_CONFIG_FILE.json?key=nveto_pmt_qe&fmt=json",
        cache=True,
        help="NV PMT quantum efficiency in percent, interpolated in nm",
    )

    nveto_spe_parameters = straxen.URLConfig(
        default="nveto_spe://resource://simulation_config://"
        "SIMULATION_CONFIG_FILE.json?key=nveto_pmt_spe&fmt=text",
        cache=True,
        help="SPE acceptance and charge distribution for each NV PMT",
    )

    stack_hitlets = straxen.URLConfig(
        default=False,
        type=bool,
        help="Group hits in the same event and PMT with consecutive gaps of at most 8 ns",
    )

    ce_scaling = straxen.URLConfig(
        type=(int, float),
        default="take://resource://SIMULATION_CONFIG_FILE.json?fmt=json&take=nveto_eCE",
        cache=True,
        help="Effective collection efficiency as a fraction",
    )

    def compute(self, nv_pmthits):
        if not len(nv_pmthits):
            return np.zeros(0, dtype=self.dtype)
        hits = self._nv_hitlets(nv_pmthits)
        result = np.zeros(len(hits), dtype=self.dtype)
        if not len(hits):
            return result

        result["time"] = hits["time"]
        result["length"] = 1
        result["dt"] = 10
        result["channel"] = hits["pmthitID"]
        result["area"] = hits["pe_area"]
        return strax.sort_by_time(result)

    def _nv_hitlets(self, pmthits):
        # The QE resource contains 120 channels, indexed by PMT id minus 2000.
        selected = (pmthits["pmthitID"] >= 2000) & (pmthits["pmthitID"] < 2120)
        pmthits = pmthits[selected]
        dtype = pmthits.dtype.descr + [
            ("pe_area", "<f4"),
            ("cluster_times_ns", "<f8"),
            ("labels", "<i4"),
            ("n_clusters_hits", "<i4"),
        ]
        if not len(pmthits):
            return np.empty(0, dtype=dtype)

        # Resolve the URL configurations once per chunk, outside the per-PMT loop.
        qe_curves = self.nveto_pmt_qe
        spe = self.nveto_spe_parameters
        ce = self.ce_scaling
        probability = np.empty(len(pmthits), dtype=np.float64)
        for uid in np.unique(pmthits["pmthitID"]):
            mask = pmthits["pmthitID"] == uid
            channel = _spe_channel(spe, uid)
            qe = QE_E(pmthits["pmthitEnergy"][mask], uid, qe_curves)
            probability[mask] = 0.01 * qe * ce * channel["acceptance"]

        if not np.all((probability >= 0) & (probability <= 1)):
            raise ValueError("NV detection probability must be finite and in [0, 1]")

        # Both random draws must use the generator initialized by FuseBasePlugin.
        detected = self.rng.binomial(1, probability).astype(bool)
        hits = np.zeros(np.count_nonzero(detected), dtype=dtype)
        if not len(hits):
            return hits
        for field in pmthits.dtype.names:
            hits[field] = pmthits[field][detected]

        for uid in np.unique(hits["pmthitID"]):
            mask = hits["pmthitID"] == uid
            channel = _spe_channel(spe, uid)
            hits["pe_area"][mask] = self.rng.choice(
                channel["pe"], p=channel["SPE_values"], size=np.count_nonzero(mask)
            )

        if not self.stack_hitlets:
            return hits

        # G4 events can be interleaved in absolute time. Sort the full rows
        # before grouping so the local times never move to a different hit.
        order = np.lexsort((hits["pmthitTime"], hits["pmthitID"], hits["evtid"]))
        hits = hits[order]
        boundaries = (hits["evtid"][1:] != hits["evtid"][:-1]) | (
            hits["pmthitID"][1:] != hits["pmthitID"][:-1]
        )
        stacked = []
        for group in np.split(hits, np.flatnonzero(boundaries) + 1):
            times = group["pmthitTime"].astype(np.float64)
            group["cluster_times_ns"] = times - times[0]
            labels = channel_cluster_nv(group["cluster_times_ns"])
            group["labels"] = labels
            for cluster in np.split(group, np.flatnonzero(np.diff(labels)) + 1):
                stacked.append(get_clusters_arrays(cluster, dtype))
        return np.concatenate(stacked)


def _spe_channel(spe, uid):
    # PMT identifiers can be strings after a JSON round trip.
    channel = spe.get(int(uid))
    if channel is None:
        channel = spe.get(str(uid))
    if channel is None:
        raise ValueError(f"Missing NV SPE calibration for PMT {uid}")
    return channel


def energy_to_wavelength(E):
    """Convert photon energy in eV to wavelength in nm using the original model
    constant."""
    joules_per_ev = 1.602e-19
    return 1e9 * const.h * const.c / (E * joules_per_ev)


def QE_E(E, ID, nveto_pmt_qe):
    """Evaluate the QE curve of one PMT at the supplied photon energies."""
    return nveto_pmt_qe[ID - 2000](energy_to_wavelength(E))


def channel_cluster_nv(t):
    """Cluster hits from a single event and PMT within 8 ns."""
    if len(t) < 2:
        return np.zeros(len(t), dtype=np.int32)
    return DBSCAN(eps=8, min_samples=1).fit_predict(np.asarray(t).reshape(-1, 1))


def get_clusters_arrays(arr, typ):
    """Sum charge within a cluster and retain its earliest absolute arrival
    time."""
    result = np.zeros(1, dtype=typ)
    result["n_clusters_hits"] = len(arr)
    for field in ("time", "pmthitTime", "cluster_times_ns"):
        result[field] = np.min(arr[field])
    result["endtime"] = np.max(arr["endtime"])
    for field in ("pe_area", "pmthitEnergy"):
        result[field] = np.sum(arr[field])
    for field in ("evtid", "pmthitID", "labels"):
        result[field] = arr[field][0]
    return result
