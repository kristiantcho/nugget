"""Inelastic neutrino -> lepton energy conversion, in PyTorch.

A neutrino of energy E interacting via CC gives a muon of energy E_lep and a hadronic cascade of
E - E_lep. The split is drawn from the differential cross section dsigma/dz of the nuSQuIDS-format
table (csms_square.h5), where z maps linearly onto the lepton energy:

    E_lep = min_e + z (E - min_e),     min_e = the lowest energy of the table

Any sampler can apply it to its events through the kwargs

    inelasticity          False (default), True (a shared default InelasticitySampler) or an InelasticitySampler
    inelasticity_channel  'CC' (default), 'NC', or one of 'CC_nu', 'CC_nubar', 'NC_nu', 'NC_nubar'

after which each event's 'energy' is the outgoing lepton energy (what the light models see), and
'neutrino_energy' and 'hadronic_energy' hold the primary and cascade energies. Weighting code reads
'neutrino_energy' when it is present. Energies must be in GeV.
"""

import numpy as np
import torch

KEYS = ("CC_nu", "CC_nubar", "NC_nu", "NC_nubar")


def _quantile_table(dsdy, zs, u, log10_table):
    """(n_e, n_u) quantile function z(u) per energy column of dsdy (n_z, n_e)."""
    table = np.empty((dsdy.shape[1], len(u)))
    for ie in range(dsdy.shape[1]):
        d = 10.0 ** dsdy[:, ie] if log10_table else np.clip(dsdy[:, ie], 0.0, None)
        # Trapezoid over the actual z spacing; a bare cumsum assumes a uniform grid.
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(zs))])
        if not cdf[-1] > 0.0:
            table[ie] = zs[0]
            continue
        cdf /= cdf[-1]
        # np.interp needs increasing x. Keep a point if the CDF rises on either side of it: keeping only
        # the first point of a flat run would put samples into a leading zero-density region.
        rise = np.diff(cdf) > 0.0
        keep = np.zeros(len(cdf), dtype=bool)
        keep[:-1] |= rise
        keep[1:] |= rise
        table[ie] = np.interp(u, cdf[keep], zs[keep])
    return table


def _interp(x, xp, fp):
    """Linear interpolation of fp(xp) at x, clamped to the ends (torch.interp does not exist)."""
    x = x.clamp(float(xp[0]), float(xp[-1]))
    i = (torch.searchsorted(xp, x.contiguous()) - 1).clamp(0, len(xp) - 2)
    t = (x - xp[i]) / (xp[i + 1] - xp[i])
    return fp[i] + t * (fp[i + 1] - fp[i])


class InelasticitySampler:
    """Vectorised inverse-transform sampling of the outgoing lepton energy.

    The quantile function z(u) is tabulated once on a (log10 E, u) grid per channel; sampling draws
    u ~ U(0, 1) per event and interpolates bilinearly. Between energy nodes this blends quantile
    functions, so the distribution's shape moves smoothly from one node to the next.

    Parameters
    ----------
    filename : the nuSQuIDS-format HDF5 table (default: csms_square.h5 in nugget's data directory)
    n_u : number of quantiles per energy (default 257)
    device : torch device of the tables and of the samples
    log10_table : whether dsdy is stored as log10. None (default) decides from the table: a linear
        cross section cannot be negative, a log10 one in cm^2 always is.
    """

    def __init__(self, filename=None, n_u=257, device=None, log10_table=None):
        import h5py

        if filename is None:
            # Imported here: nugget.losses imports nugget.samplers while it loads.
            from nugget.losses.effective_area import data_dir
            filename = data_dir / "csms_square.h5"
        with h5py.File(filename, "r") as hdl:
            loge = np.asarray(hdl["energies"][:], dtype=float) - 9.0  # log10(E / GeV)
            zs = np.asarray(hdl["zs"][:], dtype=float)
            dsdy = {k: np.asarray(hdl["dsdy_" + k][:], dtype=float) for k in KEYS}  # (n_z, n_e)
            log_sigma = {k: np.asarray(hdl["s_" + k][:], dtype=float) for k in KEYS}  # log10(cm^2)

        if zs[0] > zs[-1]:
            zs = zs[::-1]
            dsdy = {k: v[::-1] for k, v in dsdy.items()}
        if log10_table is None:
            log10_table = bool(min(np.nanmin(v) for v in dsdy.values()) < 0.0)

        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.min_e = float(10.0 ** loge.min())
        self.max_e = float(10.0 ** loge.max())
        self.n_u = int(n_u)
        u = np.linspace(0.0, 1.0, self.n_u)

        def t(a):
            return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=self.device)

        self.loge = t(loge)
        self.z = {k: t(_quantile_table(dsdy[k], zs, u, log10_table)) for k in KEYS}
        self.log_sigma = {k: t(log_sigma[k]) for k in KEYS}
        # Mean of z per energy node: the quantile function averaged over u (trapezoid, as it is
        # interpolated linearly in u).
        self.mean_z = {k: torch.trapezoid(v, dx=1.0 / (self.n_u - 1), dim=1) for k, v in self.z.items()}

    # ------------------------------------------------------------------ lookups

    def _energy(self, energy):
        energy = torch.as_tensor(energy, dtype=torch.float64, device=self.device)
        if torch.any(energy < self.min_e):
            raise ValueError(
                f"inelastic conversion needs energies in GeV of at least {self.min_e:.3g} (the cross-section "
                f"table's minimum); got {float(energy.min()):.3g}")
        return energy

    def total_xsec(self, energy, which="CC_nu"):
        """Total cross section in cm^2, interpolated in log-log and clamped at the table edges."""
        return 10.0 ** _interp(torch.log10(self._energy(energy)), self.loge, self.log_sigma[which])

    def _z_at(self, energy, u, which):
        """z at quantile u, bilinear in (log10 E, u)."""
        table = self.z[which]
        n_e, n_u = table.shape
        le = torch.log10(energy).clamp(float(self.loge[0]), float(self.loge[-1]))
        i = (torch.searchsorted(self.loge, le.contiguous()) - 1).clamp(0, n_e - 2)
        ti = (le - self.loge[i]) / (self.loge[i + 1] - self.loge[i])

        pos = u.clamp(0.0, 1.0) * (n_u - 1)
        j = pos.floor().long().clamp(0, n_u - 2)
        tj = pos - j

        z0 = table[i, j] * (1 - tj) + table[i, j + 1] * tj
        z1 = table[i + 1, j] * (1 - tj) + table[i + 1, j + 1] * tj
        return z0 * (1 - ti) + z1 * ti

    def _e_lep(self, z, energy):
        return z * (energy - self.min_e) + self.min_e

    def _p_nubar(self, energy, interaction):
        """Fraction of `interaction` ('CC' or 'NC') events from antineutrinos, for equal nu and nubar fluxes.

        Transmission is left out: it differs between nu and nubar only for upgoing events above ~10 TeV.
        """
        s_nu = self.total_xsec(energy, interaction + "_nu")
        s_nubar = self.total_xsec(energy, interaction + "_nubar")
        return s_nubar / (s_nu + s_nubar)

    # ---------------------------------------------------------------- sampling

    def sample(self, energy, channel="CC", generator=None, return_nubar=False):
        """Outgoing lepton energy in GeV, one draw per event.

        channel is one of KEYS, or 'CC' / 'NC' to draw nu or nubar per event in proportion to their
        cross sections. For NC the 'lepton' is the outgoing neutrino. With return_nubar, also returns
        the (N,) bool tensor of which events were antineutrinos.
        """
        energy = self._energy(energy)

        def rand():
            return torch.rand(energy.shape, generator=generator, device=self.device, dtype=torch.float64)

        if channel in KEYS:
            z = self._z_at(energy, rand(), channel)
            nubar = torch.full(energy.shape, channel.endswith("_nubar"), device=self.device)
        elif channel in ("CC", "NC"):
            nubar = rand() < self._p_nubar(energy, channel)
            u = rand()
            z = torch.where(nubar, self._z_at(energy, u, channel + "_nubar"), self._z_at(energy, u, channel + "_nu"))
        else:
            raise ValueError(f"channel must be one of {KEYS + ('CC', 'NC')}, got {channel!r}")

        e_lep = self._e_lep(z, energy)
        return (e_lep, nubar) if return_nubar else e_lep

    def mean(self, energy, channel="CC"):
        """Mean outgoing lepton energy in GeV, without random draws."""
        energy = self._energy(energy)
        le = torch.log10(energy)
        if channel in KEYS:
            return self._e_lep(_interp(le, self.loge, self.mean_z[channel]), energy)
        if channel in ("CC", "NC"):
            p = self._p_nubar(energy, channel)
            z_nu = _interp(le, self.loge, self.mean_z[channel + "_nu"])
            z_nubar = _interp(le, self.loge, self.mean_z[channel + "_nubar"])
            return self._e_lep((1 - p) * z_nu + p * z_nubar, energy)
        raise ValueError(f"channel must be one of {KEYS + ('CC', 'NC')}, got {channel!r}")


# ------------------------------------------------------------- event conversion

_DEFAULT_SAMPLERS = {}


def default_sampler(device=None):
    """One InelasticitySampler per device, built on first use (it reads and inverts the whole table)."""
    key = str(torch.device(device) if device is not None else torch.device("cpu"))
    if key not in _DEFAULT_SAMPLERS:
        _DEFAULT_SAMPLERS[key] = InelasticitySampler(device=device)
    return _DEFAULT_SAMPLERS[key]


def apply_inelasticity(events, sampler=True, channel="CC", generator=None, device=None):
    """Convert a list of event dicts from neutrino to outgoing lepton energy.

    Each event's 'energy' becomes the lepton energy; 'neutrino_energy' keeps the original and
    'hadronic_energy' gets E_nu - E_lep. Events already converted (they carry 'neutrino_energy')
    are returned unchanged. sampler is True for the shared default, or an InelasticitySampler.
    """
    if not events or "neutrino_energy" in events[0]:
        return events
    if sampler is True:
        sampler = default_sampler(device)
    if generator is not None and generator.device.type != sampler.device.type:
        generator = None  # a generator only draws on its own device

    e_nu = torch.stack([torch.as_tensor(e["energy"]).reshape(-1)[0] for e in events])
    e_lep = sampler.sample(e_nu.to(sampler.device, torch.float64), channel, generator=generator)

    out = []
    for i, e in enumerate(events):
        ref = torch.as_tensor(e["energy"])
        lep = e_lep[i:i + 1].to(device=ref.device, dtype=ref.dtype).reshape(ref.shape)
        out.append({**e, "energy": lep, "neutrino_energy": e["energy"], "hadronic_energy": ref - lep})
    return out


def neutrino_energy(event):
    """The primary neutrino energy of an event dict, whether or not it was converted."""
    return event["neutrino_energy"] if "neutrino_energy" in event else event["energy"]
