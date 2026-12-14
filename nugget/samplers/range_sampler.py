import math
import torch
from torch.utils.checkpoint import checkpoint as _checkpoint
from nugget.samplers.base_sampler import Sampler

# LeptonInjector ranged-mode injection as used for the P-ONE production in K. Bas, MSc thesis (2026), Sec. 5.1.
# Defaults are the nu_mu CC column of its Table 5.1.

# Earth model of that production (thesis Fig. 5.2): (r_inner, r_outer) in m, density at r_inner and r_outer in g/cm^3.
# Layers quoted with two densities are interpolated linearly in r, with the density rising inward.
EARTH_LAYERS = (
    (0.0,         1_221_500.0, 13.09, 12.76),     # inner core
    (1_221_500.0, 3_480_000.0, 12.17, 9.90),      # outer core
    (3_480_000.0, 5_701_000.0, 5.57, 4.38),       # lower mantle
    (5_701_000.0, 5_771_000.0, 3.99, 3.98),       # lower transition zone
    (5_771_000.0, 5_971_000.0, 3.98, 3.72),       # middle transition zone
    (5_971_000.0, 6_151_000.0, 3.54, 3.44),       # upper transition zone
    (6_151_000.0, 6_346_600.0, 3.38, 3.36),       # uppermost mantle
    (6_346_600.0, 6_356_000.0, 2.9, 2.9),         # inner crust
    (6_356_000.0, 6_375_477.0, 2.65, 2.65),       # bedrock
    (6_375_477.0, 6_378_134.0, 0.997, 0.997),     # ocean water
    (6_378_134.0, 6_478_000.0, 0.000811, 0.000811),  # atmosphere; the model ends here
)
# Distance of the detector origin from the Earth's centre, 500 m above the seabed (thesis Fig. 5.4).
DETECTOR_RADIUS = 6_375_977.0

M_TO_CM = 100.0
MWE_TO_GCM2 = 100.0  # 1 m water equivalent = 100 g/cm^2


def muon_range_mwe(energy):
    """LeptonInjector's 99.9% muon range (CPC 266 (2021) 108018, Eq. 2.2), in m water equivalent, for energy in GeV."""
    # d_a in GeV/mwe, d_b in 1/mwe; the argument of the log has to be E d_b / d_a to be dimensionless.
    d_a, d_b = 0.212 / 1.2, 0.251e-3 / 1.2
    return torch.log1p(energy * d_b / d_a) / d_b


def tau_range_mwe(energy):
    """LeptonInjector's 99.9% tau range (same paper, Eq. 2.3), in m water equivalent, for energy in GeV."""
    return muon_range_mwe(energy) + 3.8e4 * torch.log1p(energy / 5.6e7)


class EarthModel:
    """Radially layered density, zero outside the outermost layer."""

    def __init__(self, layers=EARTH_LAYERS, device=None):
        table = torch.tensor(layers, dtype=torch.float64, device=device)
        self.r_in, self.r_out, self.rho_in, self.rho_out = table.unbind(1)
        self.r_max = float(self.r_out.max())

    def density(self, r):
        """g/cm^3 at radius r (m)."""
        idx = torch.searchsorted(self.r_out, r.contiguous())
        inside = idx < len(self.r_out)
        idx = idx.clamp(max=len(self.r_out) - 1)
        r0, r1 = self.r_in[idx], self.r_out[idx]
        f = ((r - r0) / (r1 - r0)).clamp(0.0, 1.0)
        rho = self.rho_in[idx] + f * (self.rho_out[idx] - self.rho_in[idx])
        return torch.where(inside, rho, torch.zeros_like(rho))


def _perp_basis(d):
    """Two unit vectors (n, 3) spanning the plane perpendicular to each unit direction d (n, 3)."""
    ref = torch.zeros_like(d)
    ref[:, 2] = 1.0
    ref[d[:, 2].abs() > 0.9] = torch.tensor([1.0, 0.0, 0.0], dtype=d.dtype, device=d.device)
    e1 = torch.linalg.cross(d, ref)
    e1 = e1 / e1.norm(dim=1, keepdim=True)
    return e1, torch.linalg.cross(d, e1)


def _string_pair_softmax(string_xy, d, length, log_w, softness):
    """One chunk of soft_string_diameter: (diameter (b,), each string's share of the midpoint (b, S))."""
    delta = string_xy[:, None, :] - string_xy[None, :, :]                     # (S, S, 2)
    a = torch.einsum('bc,klc->bkl', d[:, :2], delta).abs()                    # |d_xy . delta|, (b, S, S)
    dz = length * d[:, 2].abs()[:, None, None]
    dist2 = (delta * delta).sum(-1) + length ** 2 - (a - dz) ** 2              # top-bottom pair, see below
    dist = torch.sqrt(dist2.clamp_min(0.0) + 1e-12)
    logits = dist / softness
    if log_w is not None:
        logits = logits + log_w[:, None] + log_w[None, :]
    prob = torch.softmax(logits.flatten(1), dim=1).view_as(dist)               # over all string pairs
    return (prob * dist).flatten(1).sum(1), prob.sum(2)


def soft_string_diameter(string_xy, string_length, d, softness=10.0, string_weights=None,
                         chunk_elements=10_000_000):
    """-> (diameter (n,), midpoint xy (n, 2)) of vertical strings of equal length, seen along each unit direction d (n, 3).

    Two strings at horizontal offset delta, with modules at heights differing by h in [-L, L], are
    |P v|^2 = |delta|^2 + h^2 - (d_xy . delta + d_z h)^2 apart once projected on the plane perpendicular
    to d. That is convex in h, so largest at h = +-L (the top of one string and the bottom of the other):
        D^2 = |delta|^2 + L^2 - (|d_xy . delta| - L |d_z|)^2
    (for a string with itself, L sin(theta): its own projected length). The diameter is the softmax-weighted
    mean of D over all string pairs with temperature `softness` (m): the largest as softness -> 0, never above
    it, differentiable in string_xy, string_length and string_weights. string_weights (S,) are the raw
    geom_dict weights: sigmoid(string_weights) multiplies each pair's softmax weight (once per string), so a
    string whose sigmoid goes to 0 drops out. The midpoint (graph-free) is the
    softmax-weighted midpoint of the pairs; it sits at mid-height of the strings.

    Cost n * S^2; events go in chunks of about chunk_elements entries, recomputed in the backward pass.
    """
    n, s_count = d.shape[0], string_xy.shape[0]
    d = d.detach().to(device=string_xy.device, dtype=string_xy.dtype)
    length = torch.as_tensor(string_length, device=string_xy.device, dtype=string_xy.dtype)
    centred = string_xy - string_xy.detach().mean(0)
    log_w = None
    if string_weights is not None:
        # log(sigmoid(w)), stable for strongly negative w.
        w = torch.as_tensor(string_weights).to(device=string_xy.device, dtype=string_xy.dtype).reshape(-1)
        log_w = torch.nn.functional.logsigmoid(w)
    keep_graph = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (string_xy, length, log_w))

    step = max(1, int(chunk_elements // max(s_count * s_count, 1)))
    diameter, share = [], []
    for s in range(0, n, step):
        args = (centred, d[s:s + step], length, log_w, softness)
        out = _checkpoint(_string_pair_softmax, *args, use_reentrant=False) if keep_graph else _string_pair_softmax(*args)
        diameter.append(out[0])
        share.append(out[1].detach())
    return torch.cat(diameter), torch.cat(share) @ string_xy.detach()


def _interp_grid(t_query, t, C):
    """C (n, T) on the shared grid t (T,), evaluated at t_query (n,)."""
    i = torch.searchsorted(t, t_query.contiguous()).clamp(1, len(t) - 1)
    f = ((t_query - t[i - 1]) / (t[i] - t[i - 1])).clamp(0.0, 1.0)
    c0 = C.gather(1, (i - 1).unsqueeze(1)).squeeze(1)
    c1 = C.gather(1, i.unsqueeze(1)).squeeze(1)
    return c0 + f * (c1 - c0)


def _invert_grid(X, t, C):
    """Per row of the non-decreasing C (n, T), the t where C reaches X (n,)."""
    i = torch.searchsorted(C.contiguous(), X.unsqueeze(1).contiguous()).squeeze(1).clamp(1, C.shape[1] - 1)
    c0 = C.gather(1, (i - 1).unsqueeze(1)).squeeze(1)
    c1 = C.gather(1, i.unsqueeze(1)).squeeze(1)
    f = ((X - c0) / (c1 - c0).clamp_min(1e-300)).clamp(0.0, 1.0)
    return t[i - 1] + f * (t[i] - t[i - 1])


class RangeSampler(Sampler):
    """LeptonInjector ranged-mode event sampler.

    Energy ~ E^-gamma, arrival direction uniform in cos(zenith) and azimuth, point of closest approach
    uniform on a disk of injection_radius perpendicular to the track, and the vertex drawn uniformly in
    column depth over 2 * endcap_length about it, extended upstream by the lepton range.
    Events have the CylinderSampler keys (zenith/azimuth/direction are the travel direction), plus
    'column_depth', the total column depth X_total of the sampling interval in g/cm^2, which the
    OneWeight needs for the forced-interaction probability.

    Parameters
    ----------
    gamma, E_min, E_max : spectral index and energy range in GeV (default 1.5, 1e2, 1e7)
    energy_dist : 'power_law' (default, E^-gamma) or 'log_uniform' (uniform in log E, i.e. gamma = 1)
    zenith_range, azimuth_range : arrival-direction ranges in rad (default (0, pi), (0, 2 pi))
    injection_radius, endcap_length : R_inj and L_end in m (default 1100, 1100)
    range_mode : 'muon' (default), 'tau', 'none', or a callable E [GeV] -> range [m w.e.]
    detector_center : nugget coordinates of the injection origin (default (0, 0, 0))
    detector_radius, earth_layers : position in and layers of the Earth model (defaults above)
    column_depth_step : integration step near the detector in m (default 10)
    chunk_size : events per column-depth integration pass, to bound memory (default 1000)
    seed : seeds a generator created once, so successive calls draw different events
    inelasticity, inelasticity_channel : the inelastic conversion of base_sampler / interaction_sampler
    muon_propagation : False (default), True (a shared default MuonPropagator) or a MuonPropagator. Moves
        each muon from its vertex to the first point within propagation_radius of an OM (see propagate_muons)
    propagation_radius : that distance in m (default 100); also the margin of the adaptive injection disk
    adaptive_injection : False (default) or True: per event, a disk of radius = half the soft diameter of the
        strings seen along the neutrino direction + propagation_radius, centred on that diameter (see injection_disk)
    injection_softness : softmax temperature of that diameter in m (default 10)
    geometry : the geom_dict ('points_3d'; 'string_xy' and optionally 'string_weights' for adaptive_injection),
        when not given to sample_events
    Each event also carries 'injection_radius' (its disk radius, for the weights) and 'vertex_uniforms'
    (the three uniforms that placed its vertex, to place it again on another disk).
    """

    def __init__(self, device=None, dim=3, domain_size=2, **kwargs):
        super().__init__(device, dim, domain_size)
        self.kwargs = kwargs
        self.event_type = kwargs.get('event_type', 'signal')
        self.gamma = float(kwargs.get('gamma', 1.5))
        self.E_min = float(kwargs.get('E_min', 1e2))
        self.E_max = float(kwargs.get('E_max', 1e7))  # 1e6 for the other samples in the thesis
        self.energy_dist = kwargs.get('energy_dist', 'power_law')
        if self.energy_dist not in ('power_law', 'log_uniform'):
            raise ValueError(f"energy_dist must be 'power_law' or 'log_uniform', got {self.energy_dist!r}")
        self.zenith_range = tuple(kwargs.get('zenith_range', (0.0, math.pi)))
        self.azimuth_range = tuple(kwargs.get('azimuth_range', (0.0, 2 * math.pi)))
        self.injection_radius = float(kwargs.get('injection_radius', 1100.0))
        self.endcap_length = float(kwargs.get('endcap_length', 1100.0))
        self.range_mode = kwargs.get('range_mode', 'muon')
        self.detector_radius = float(kwargs.get('detector_radius', DETECTOR_RADIUS))
        self.detector_center = torch.as_tensor(kwargs.get('detector_center', (0.0, 0.0, 0.0)),
                                               dtype=torch.float64, device=self.device)
        self.earth = EarthModel(kwargs.get('earth_layers', EARTH_LAYERS), device=self.device)
        self.column_depth_step = float(kwargs.get('column_depth_step', 10.0))
        self.chunk_size = int(kwargs.get('chunk_size', 1000))
        seed = kwargs.get('seed', None)
        self.rng = None if seed is None else torch.Generator(device=self.device).manual_seed(seed)

        propagation = kwargs.get('muon_propagation', False)
        self.muon_propagation = propagation is not False and propagation is not None
        self._propagator = None if propagation is True or not self.muon_propagation else propagation
        self.propagation_radius = float(kwargs.get('propagation_radius', 100.0))
        self.geometry = kwargs.get('geometry', None)
        self.adaptive_injection = bool(kwargs.get('adaptive_injection', False))
        self.injection_softness = float(kwargs.get('injection_softness', 10.0))
        if self.muon_propagation and (self.range_mode == 'tau'
                                      or str(kwargs.get('inelasticity_channel', 'CC')).startswith('NC')):
            raise ValueError("muon_propagation needs muon events: range_mode 'muon' and a CC inelasticity_channel")

        # Path-length grid upstream of the far end of the fixed segment: fine where the vertex can lie in
        # water or rock, coarse beyond, out to past the longest atmospheric path inside the model.
        fine_end = 60_000.0
        fine = torch.arange(0.0, fine_end, self.column_depth_step, dtype=torch.float64, device=self.device)
        coarse = torch.arange(fine_end, 2_000_000.0 + 1.0, 1000.0, dtype=torch.float64, device=self.device)
        self.t_grid = torch.cat([fine, coarse])

    def _rand(self, n):
        return torch.rand(n, generator=self.rng, device=self.device, dtype=torch.float64)

    def sample_energy(self, n):
        """Power law E^-gamma, or uniform in log E, on [E_min, E_max]."""
        u = self._rand(n)
        if self.energy_dist == 'log_uniform' or abs(self.gamma - 1.0) < 1e-12:
            return self.E_min * (self.E_max / self.E_min) ** u
        k = 1.0 - self.gamma
        return (self.E_min ** k + u * (self.E_max ** k - self.E_min ** k)) ** (1.0 / k)

    def lepton_range_column_depth(self, energy):
        """Range extension of the sampling interval, in g/cm^2."""
        if self.range_mode == 'none':
            return torch.zeros_like(energy)
        if self.range_mode == 'muon':
            return muon_range_mwe(energy) * MWE_TO_GCM2
        if self.range_mode == 'tau':
            return tau_range_mwe(energy) * MWE_TO_GCM2
        return torch.as_tensor(self.range_mode(energy), dtype=torch.float64, device=self.device) * MWE_TO_GCM2

    def _column_depth(self, start, d):
        """(n, T) column depth in g/cm^2 from start (n, 3) upstream along -d, at the path lengths t_grid."""
        q0 = start - self.detector_center
        q0 = q0 + torch.tensor([0.0, 0.0, self.detector_radius], dtype=torch.float64, device=self.device)
        t = self.t_grid
        # |q0 - t d|^2 = |q0|^2 - 2 t (q0 . d) + t^2, for unit d
        r2 = (q0 * q0).sum(1, keepdim=True) - 2.0 * t * (q0 * d).sum(1, keepdim=True) + t ** 2
        rho = self.earth.density(torch.sqrt(r2.clamp_min(0.0)))
        steps = 0.5 * (rho[:, 1:] + rho[:, :-1]) * (t[1:] - t[:-1]) * M_TO_CM
        return torch.cat([torch.zeros_like(rho[:, :1]), torch.cumsum(steps, dim=1)], dim=1)

    @torch.no_grad()
    def place_vertices(self, energy, d, center, radius, u=None):
        """-> (vertex (n, 3), X_total (n,) in g/cm^2) for tracks along the unit travel directions d (n, 3).

        The closest approach is uniform on the disk of `radius` (n,) around `center` (n, 3) perpendicular
        to d, and the vertex uniform in column depth along the ranged interval. u (n, 3) are the uniforms
        in [0, 1) driving that (drawn here if None). Graph-free: center and radius enter as numbers only.
        """
        n = d.shape[0]
        if u is None:
            u = torch.stack([self._rand(n), self._rand(n), self._rand(n)], dim=1)
        d, center, radius = d.detach(), center.detach(), radius.detach()
        e1, e2 = _perp_basis(d)
        rad = radius * torch.sqrt(u[:, 0])
        psi = 2 * math.pi * u[:, 1]
        pca = center + rad.unsqueeze(1) * (torch.cos(psi).unsqueeze(1) * e1 + torch.sin(psi).unsqueeze(1) * e2)

        # Column depth measured upstream from the downstream end of the fixed segment.
        end = pca + self.endcap_length * d
        C = self._column_depth(end, d)
        x_fixed = _interp_grid(torch.full_like(energy, 2 * self.endcap_length), self.t_grid, C)
        # The range extension cannot reach past the edge of the Earth model.
        x_total = torch.minimum(x_fixed + self.lepton_range_column_depth(energy), C[:, -1])

        # X_trav is uniform in [0, X_total] from the upstream entry point, i.e. X_total - X_trav from the end.
        t_vertex = _invert_grid(x_total * (1.0 - u[:, 2]), self.t_grid, C)
        return end - t_vertex.unsqueeze(1) * d, x_total

    def _sample_chunk(self, n, geometry=None):
        energy = self.sample_energy(n)

        th_lo, th_hi = self.zenith_range
        cos_zen = math.cos(th_hi) + self._rand(n) * (math.cos(th_lo) - math.cos(th_hi))
        zen = torch.acos(cos_zen.clamp(-1.0, 1.0))
        az = self.azimuth_range[0] + self._rand(n) * (self.azimuth_range[1] - self.azimuth_range[0])
        # The sampled angles are where the neutrino comes from; it travels the opposite way.
        arrival = torch.stack([torch.sin(zen) * torch.cos(az), torch.sin(zen) * torch.sin(az), cos_zen], dim=1)
        d = -arrival

        # Point of closest approach on the injection disk: fixed around the detector origin, or fitted
        # around the strings as seen along d. The uniforms are kept, to place the vertex again on another disk.
        u = torch.stack([self._rand(n), self._rand(n), self._rand(n)], dim=1)
        if self.adaptive_injection:
            with torch.no_grad():
                center, radius = self.injection_disk(d, geometry)
            center = center.to(device=self.device, dtype=torch.float64)
            radius = radius.to(device=self.device, dtype=torch.float64)
        else:
            center, radius = self.detector_center.expand(n, 3), torch.full_like(energy, self.injection_radius)
        vertex, x_total = self.place_vertices(energy, d, center, radius, u)

        zen_travel = math.pi - zen
        az_travel = torch.remainder(az + math.pi, 2 * math.pi)
        return energy, zen_travel, az_travel, vertex, d, x_total, radius, u

    @property
    def needs_geometry(self):
        return self.muon_propagation or self.adaptive_injection

    def _geometry(self, geometry=None):
        geom = self.geometry if geometry is None else geometry
        if geom is None:
            raise ValueError("muon_propagation and adaptive_injection need the geometry: pass geometry=geom_dict "
                             "to sample_events, or set sampler.geometry")
        return geom

    def _om_tensor(self, geometry=None):
        """The OM positions (M, 3) of a geom_dict (or of a (M, 3) tensor), graph kept."""
        geom = self._geometry(geometry)
        return torch.as_tensor(geom['points_3d'] if isinstance(geom, dict) else geom).reshape(-1, 3)

    def injection_disk(self, d, geometry=None):
        """-> (center (n, 3), radius (n,)) of the adaptive injection disk for travel directions d (n, 3).

        The strings are vertical, at geometry['string_xy'], all as long as the z-range of the OMs.
        radius = half their soft diameter seen along d (soft_string_diameter over all string pairs, with
        injection_softness and sigmoid(geometry['string_weights']) if present) + propagation_radius, differentiable
        in string_xy and the string weights. center (graph-free) is the midpoint of that diameter at
        mid-height, moved along d into the plane through detector_center, so the fixed segment stays
        centred on the detector. Returned on the device of string_xy.
        """
        geom = self._geometry(geometry)
        if not isinstance(geom, dict) or geom.get('string_xy') is None:
            raise ValueError("adaptive_injection needs a geom_dict with 'string_xy'")
        string_xy = torch.as_tensor(geom['string_xy']).reshape(-1, 2)
        z = self._om_tensor(geom)[:, 2].to(string_xy)
        z_lo, z_hi = z.min(), z.max()
        diameter, mid_xy = soft_string_diameter(string_xy, z_hi - z_lo, d, self.injection_softness,
                                                geom.get('string_weights'))
        mid = torch.cat([mid_xy, (0.5 * (z_lo + z_hi)).detach().expand(mid_xy.shape[0], 1)], dim=1)
        d = d.detach().to(mid)
        c0 = self.detector_center.to(mid)
        center = mid - ((mid - c0) * d).sum(1, keepdim=True) * d
        return center, diameter / 2 + self.propagation_radius

    def sample_events(self, num_events, geometry=None):
        """List of event dicts, as CylinderSampler.sample_events.

        geometry (the geom_dict) is for muon_propagation and adaptive_injection; default self.geometry.
        """
        geometry = self._geometry(geometry) if self.needs_geometry else None
        events = []
        for start in range(0, num_events, self.chunk_size):
            n = min(self.chunk_size, num_events - start)
            energy, zen, az, vertex, d, x_total, radius, u = self._sample_chunk(n, geometry)
            for i in range(n):
                events.append({
                    'energy': energy[i:i + 1],
                    'zenith': zen[i:i + 1],
                    'azimuth': az[i:i + 1],
                    'position': vertex[i:i + 1],
                    'direction': d[i],
                    'column_depth': x_total[i:i + 1],
                    'injection_radius': radius[i:i + 1],
                    'vertex_uniforms': u[i:i + 1],
                })
        # After the vertices: the range extension is computed from the neutrino energy, as in LeptonInjector.
        events = self._apply_inelasticity(events)
        if self.muon_propagation:
            events = self.propagate_muons(events, geometry)
        return events

    @property
    def propagator(self):
        if self._propagator is None:
            from nugget.samplers.muon_propagator import default_propagator
            self._propagator = default_propagator(self.device)
        return self._propagator

    @torch.no_grad()
    def propagate_muons(self, events, geometry=None, generator=None):
        """Move each event's muon from its vertex to the first point within propagation_radius of an OM.

        A vertex already that close stays put. A track that never comes that close goes to its closest
        approach to the OMs. The energy loss is drawn from the muon table over the column depth of the
        path, in the Earth model, converted to the table's medium. Sets
            'interaction_vertex'    the vertex, (1, 3)
            'position'              where the muon now is, (1, 3)
            'energy'                its energy there in GeV (M_MU if it stopped on the way)
            'lepton_energy'         its energy at the vertex
            'neutrino_energy'       kept, or the vertex energy if there was no inelastic conversion
            'propagation_distance'  vertex -> position, in m
            'muon_stopped'          (1,) bool, the muon stopped before getting there
            'reached_detector'      (1,) bool, it came within propagation_radius of an OM and had not stopped
        Starts from 'interaction_vertex' and 'lepton_energy' when the events have them, so it can be
        rerun for a new geometry. geometry: a geom_dict or the (M, 3) OM positions in m; default self.geometry.
        Graph-free, like place_vertices: no gradient reaches the OM positions.
        """
        if not events:
            return events
        om = self._om_tensor(geometry).detach().to(device=self.device, dtype=torch.float64)
        prop = self.propagator
        if generator is None:
            generator = self.rng

        def stack(key, fallback, size):
            return torch.stack([torch.as_tensor(e.get(key, e[fallback])).reshape(-1)[:size] for e in events]).to(
                device=self.device, dtype=torch.float64)

        vertex = stack('interaction_vertex', 'position', 3)
        d = stack('direction', 'direction', 3)
        e_vertex = stack('lepton_energy', 'energy', 1).squeeze(1)

        n = len(events)
        t_stop = torch.empty(n, dtype=torch.float64, device=self.device)
        x_path = torch.empty(n, dtype=torch.float64, device=self.device)
        within = torch.empty(n, dtype=torch.bool, device=self.device)
        from nugget.samplers.muon_propagator import distance_to_detector, M_MU
        for s in range(0, n, self.chunk_size):
            sl = slice(s, s + self.chunk_size)
            t, within[sl] = distance_to_detector(vertex[sl], d[sl], om, self.propagation_radius,
                                                 return_reached=True)
            # Column depth from the stop point back upstream to the vertex.
            C = self._column_depth(vertex[sl] + t.unsqueeze(1) * d[sl], d[sl])
            x_path[sl] = _interp_grid(t, self.t_grid, C)
            t_stop[sl] = t
        distance = x_path / (MWE_TO_GCM2 * prop.table_density)  # m of the table's medium
        e_mu = prop.sample_energy(e_vertex, distance, generator=generator).to(self.device)
        stopped = e_mu <= M_MU * (1 + 1e-6)
        reached = within & ~stopped
        position = vertex + t_stop.unsqueeze(1) * d

        def like(x, ref):
            return x.to(device=ref.device, dtype=ref.dtype).reshape(ref.shape)

        out = []
        for i, e in enumerate(events):
            pos_ref = torch.as_tensor(e.get('interaction_vertex', e['position']))
            e_ref = torch.as_tensor(e.get('lepton_energy', e['energy']))
            out.append({
                **e,
                'neutrino_energy': e.get('neutrino_energy', e_ref),
                'lepton_energy': e_ref,
                'interaction_vertex': pos_ref,
                'position': like(position[i:i + 1], pos_ref),
                'energy': like(e_mu[i:i + 1], e_ref),
                'propagation_distance': like(t_stop[i:i + 1], e_ref),
                'muon_stopped': stopped[i:i + 1].to(e_ref.device),
                'reached_detector': reached[i:i + 1].to(e_ref.device),
            })
        return out
