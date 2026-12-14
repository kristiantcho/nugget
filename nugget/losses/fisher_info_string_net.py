"""Resolution loss from an MLP trained to predict each vertical string's summed Fisher matrix.

The per-string counterpart of fisher_info_om_net: one net row per (event, string) instead of
one per (event, OM), so a batch costs n_events x n_strings rows rather than
n_events x n_OMs (20x fewer for 20-OM strings). All strings are assumed identical: vertical,
with OMs at the heights ``string_z`` the net was trained with, so a string's (x, y) is its
only geometric input. Targets are the flow models' per-OM Fisher (exact or single-draw MC,
as for the OM net) summed over a string's OMs.

Everything that does not depend on the input features (log-Cholesky targets, the 'exact' and
'mc' losses, normalisers, the online training loop, the replay buffer, persistence) is
inherited from OMFisherNetLoss.
"""

import math

import numpy as np
import torch

from nugget.losses.fisher_info_om_net import (OMFisherNetLoss, OMFisherTargets, _as_t,
                                              _azimuth_cs, _unit_travel, resolution_from_fisher)

_M_MU = 0.1056583745        # GeV; a muon that stopped before the detector is left at rest


def _z_list(z):
    """OM heights as a plain list of floats (stored in checkpoints)."""
    z = z.detach().cpu() if isinstance(z, torch.Tensor) else torch.as_tensor(z)
    return [float(v) for v in z.reshape(-1).tolist()]


def _string_xy(geom_dict, device):
    """(n_strings, 2) from geom_dict['string_xy'] (a tensor or a list of (x, y)); keeps the graph."""
    sxy = geom_dict.get('string_xy', None)
    if sxy is None:
        raise ValueError("StringFisherNetLoss needs geom_dict['string_xy']")
    if isinstance(sxy, torch.Tensor):
        return _as_t(sxy, device).reshape(-1, 2)
    return torch.stack([torch.stack([_as_t(s[0], device).reshape(()),
                                     _as_t(s[1], device).reshape(())]) for s in sxy])


# --------------------------------------------------------------------------- #
#  Loss                                                                        #
# --------------------------------------------------------------------------- #

class StringFisherNetLoss(OMFisherNetLoss):
    """Angular / energy / vertex resolution from an MLP's per-string Fisher.

    Same contract as OMFisherNetLoss, so it drops into AnalysisLoss(fisher_loss=...):
    fisher_per_event(geom_dict, ...) gives each event's Fisher summed over strings, each
    weighted by sigmoid(string_weights) when present; __call__ gives the resolutions and one
    metric. The geometry enters through geom_dict['string_xy'] only, and gradients flow to
    it ('direct' keeps the whole graph; 'chunked' accumulates d loss / d string_xy in blocks).

    Features of an (event, string) row, in the track's frame when rotate_to_track:
      - the horizontal offset vertex -> string axis (2), the string centre's height above
        the vertex, the direction (sin and cos zenith; the raw 3-vector without rotation),
        log10 E;
      - add_log_distances: log10 of the horizontal vertex-string distance, of the string's
        OM-to-track (perpendicular) distance and of its OM-to-vertex distance; the latter
        two are soft minima over the string's OMs (scale softmin_scale m), smooth in
        string_xy;
      - add_dist_long: the along-track position of the OMs closest to the track (linear
        and asinh), signed: negative is behind the muon's start.

    Parameters
    ----------
    string_z : sequence of float or None
        Heights of the OMs on every string (absolute, m). Stored in the checkpoint; None
        takes them from the targets at training. A geometry with other heights gets a
        warning on the first call.
    rotate_to_track : bool
        Rotate each row about z so the track's azimuth is 0. The Fisher does not change
        under that rotation except for the vertex x, y block, which is rotated back exactly
        (F = J^T F_track J), so the net does not have to learn the symmetry and has one
        input fewer.
    softmin_scale : float
        Temperature (m) of the soft minima over a string's OMs.
    vertex_frame : 'global' or 'track'
        As OMFisherNetLoss. 'track' puts the whole vertex block in the 3-d track frame (along
        the track, horizontally perpendicular, perpendicular in its vertical plane), which
        includes rotate_to_track's azimuthal rotation; 'global' with rotate_to_track rotates
        only x, y about z.
    Everything else as OMFisherNetLoss.
    """

    def __init__(self, device=None, fisher_params=('energy', 'zenith', 'azimuth'),
                 resolution_type='angular', param_scales=None, string_z=None,
                 domain_size=20000, rotate_to_track=True, add_log_distances=True,
                 add_dist_long=True, softmin_scale=10.0, ly_eps=1e-6, width=256, depth=6,
                 dropout=0.0, learning_rate=1e-3, lr_schedule='onecycle', warmup_frac=0.1,
                 weight_decay=0.0, eps_floor=1e-6, weight_tau='median', target_mode='exact',
                 geometry_grads='chunked', net_dtype=None, print_loss=False,
                 vertex_frame='global'):
        super().__init__(device=device, fisher_params=fisher_params,
                         resolution_type=resolution_type, param_scales=param_scales,
                         domain_size=domain_size, ly_eps=ly_eps,
                         add_log_distances=add_log_distances, add_dist_long=add_dist_long,
                         width=width, depth=depth, dropout=dropout,
                         learning_rate=learning_rate, lr_schedule=lr_schedule,
                         warmup_frac=warmup_frac, weight_decay=weight_decay,
                         eps_floor=eps_floor, weight_tau=weight_tau, target_mode=target_mode,
                         geometry_grads=geometry_grads, net_dtype=net_dtype,
                         print_loss=print_loss, vertex_frame=vertex_frame)
        self.string_z = None if string_z is None else _z_list(string_z)
        self.rotate_to_track = bool(rotate_to_track)
        self.softmin_scale = float(softmin_scale)
        if self.rotate_to_track and (('x' in self.fisher_params) != ('y' in self.fisher_params)):
            raise ValueError("rotate_to_track needs both or neither of 'x' and 'y' in fisher_params")
        self._z_checked = False

    _CONTEXT_FLAGS = ('domain_size', 'ly_eps', 'rotate_to_track', 'add_log_distances',
                      'add_dist_long', 'softmin_scale', 'string_z')

    @property
    def context_dim(self):
        d = 2 + 1 + 1                                   # horizontal offset, centre height, log10 E
        d += 2 if self.rotate_to_track else 3           # direction
        d += 3 * int(self.add_log_distances)
        return d + 2 * int(self.add_dist_long)

    @property
    def _norm(self):
        ds = self.domain_size
        return float(ds[0] if isinstance(ds, (tuple, list)) else ds) / 2.0

    @property
    def _xy(self):
        """Fisher rows of 'x', 'y' when the vertex block is rotated, else None."""
        if not self.rotate_to_track or 'x' not in self.fisher_params:
            return None
        return self.fisher_params.index('x'), self.fisher_params.index('y')

    def _z(self, dtype, device):
        if self.string_z is None:
            raise ValueError("string_z (the OM heights on every string) is not set: pass it, "
                             "or train / load_model first")
        return torch.tensor(self.string_z, dtype=dtype, device=device)

    # ---------------- features and targets ----------------

    def _vertex_basis(self, u):
        """The 3-d track frame (vertex_frame='track'), else with rotate_to_track the rotation
        of x, y about z into the frame where the track's azimuth is 0, else None."""
        if self.vertex_frame == 'track' or self._xy is None:
            return super()._vertex_basis(u)
        c, s = _azimuth_cs(u)
        R = torch.stack([torch.stack([c, s], dim=1), torch.stack([-s, c], dim=1)], dim=1)
        return R, list(self._xy)

    def build_context(self, string_xy, vertex, energy, direction):
        """(N,2) string positions, (N,3) vertex, (N,) energy, (N,3) travel direction
        -> (N, context_dim)."""
        norm = self._norm
        sxy = string_xy.reshape(-1, 2)
        dt = sxy.dtype
        v = vertex.reshape(-1, 3).to(dt)
        u = direction.reshape(-1, 3).to(dt)
        u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-12)
        d = sxy - v[:, :2]                               # vertex -> string axis, horizontal
        if self.rotate_to_track:
            c, s = _azimuth_cs(u)
            d = torch.stack([c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0]], dim=1)
            st = c * u[:, 0] + s * u[:, 1]               # sin(zenith)
            u = torch.stack([st, torch.zeros_like(st), u[:, 2]], dim=1)
            dir_cols = [u[:, [0, 2]]]
        else:
            dir_cols = [u]
        z = self._z(dt, sxy.device)
        log_e = torch.log10(energy.reshape(-1).to(dt) + self.ly_eps) / 8.0
        cols = [d / norm, ((z.mean() - v[:, 2]) / norm).unsqueeze(1), *dir_cols,
                log_e.unsqueeze(1)]
        if self.add_log_distances or self.add_dist_long:
            # every OM of the string relative to the vertex, (N, K, 3)
            rel = torch.cat([d.unsqueeze(1).expand(-1, z.shape[0], -1),
                             (z.unsqueeze(0) - v[:, 2:3]).unsqueeze(2)], dim=2)
            along = (rel * u.unsqueeze(1)).sum(2)
            perp = torch.sqrt(((rel - along.unsqueeze(2) * u.unsqueeze(1)) ** 2).sum(2) + 1e-6)
            w_perp = torch.softmax(-perp / self.softmin_scale, dim=1)
            if self.add_log_distances:
                r = torch.sqrt((rel ** 2).sum(2) + 1e-6)
                h = torch.sqrt((d ** 2).sum(1) + 1e-6)
                r_min = (torch.softmax(-r / self.softmin_scale, dim=1) * r).sum(1)
                cols += [(torch.log10(1.0 + t) / 3.0).unsqueeze(1)
                         for t in (h, (w_perp * perp).sum(1), r_min)]
            if self.add_dist_long:
                s_ca = (w_perp * along).sum(1)
                cols += [(s_ca / norm).unsqueeze(1), (torch.asinh(s_ca / 10.0) / 8.0).unsqueeze(1)]
        return torch.cat(cols, dim=1)

    def _tensors(self, data):
        """-> context, log-Cholesky target, tr F', and F' upper triangle, in the net's frame.

        predict_fisher (inherited) takes (string_xy, vertex, energy, direction) and returns
        the string's Fisher in global x, y, z.
        """
        dev = self.device
        E = data['energy'].double().to(dev)
        u = _unit_travel(data['zenith'].double(), data['azimuth'].double()).to(dev)
        ctx = self.build_context(data['string_xy'].double().to(dev),
                                 data['vertex'].double().to(dev), E, u)
        F = self._reframe(data['F'].double().to(dev), u, to_net=True)
        y, tr = self.fisher_to_target(F, E)
        iu, ju, _ = self._triu(dev)
        return ctx, y, tr, self._scaled(F, E)[:, iu, ju]

    # ---------------- training ----------------

    def fit_online(self, targets, *args, **kwargs):
        """OMFisherNetLoss.fit_online on StringFisherTargets; takes string_z from them if unset."""
        z = getattr(targets, 'string_z', None)
        if z is not None:
            z = _z_list(z)
            if self.string_z is None:
                self.string_z = z
            elif len(z) != len(self.string_z) or max(abs(a - b) for a, b in
                                                     zip(z, self.string_z)) > 1e-6:
                raise ValueError("targets.string_z differs from this loss's string_z")
        return super().fit_online(targets, *args, **kwargs)

    # ---------------- loss ----------------

    def _check_z(self, geom_dict):
        """Warn once if the geometry's OM heights are not those the net was trained for."""
        if self._z_checked or self.string_z is None or geom_dict.get('points_3d') is None:
            return
        self._z_checked = True
        p = geom_dict['points_3d']
        z = (p.detach() if torch.is_tensor(p) else torch.as_tensor(p)).reshape(-1, 3)[:, 2]
        zu = torch.unique((z.double().cpu() * 1000.0).round() / 1000.0)
        ref = torch.tensor(sorted(self.string_z), dtype=torch.float64)
        if zu.shape != ref.shape or float((zu - ref).abs().max()) > 1.0:
            print(f"Warning: {type(self).__name__} was trained for {ref.numel()} OMs per string at "
                  f"z = {float(ref[0]):.0f} ... {float(ref[-1]):.0f} m; this geometry has "
                  f"{zu.numel()} OM heights over {float(zu[0]):.0f} ... {float(zu[-1]):.0f} m")

    def _per_string(self, sxy, ev, chunk):
        """(n_events, n_strings, P, P), events in blocks of ~chunk (event, string) rows."""
        n_str, P = sxy.shape[0], self.P
        n_ev = ev['energy'].shape[0]
        B = max(int(chunk) // max(n_str, 1), 1)
        out = []
        for b0 in range(0, n_ev, B):
            b1 = min(b0 + B, n_ev)
            rep = lambda t: t[b0:b1].repeat_interleave(n_str, 0)
            F = self.predict_fisher(sxy.repeat(b1 - b0, 1), rep(ev['vertex']),
                                    rep(ev['energy']), rep(ev['u']))
            out.append(F.reshape(b1 - b0, n_str, P, P))
        return torch.cat(out)

    def _position_grad(self, sxy, ev, A, chunk):
        """dL/d(string_xy) from A = dL/dF_str, one block of events at a time."""
        leaf = sxy.detach().requires_grad_(True)
        n_str, n_ev = leaf.shape[0], ev['energy'].shape[0]
        B = max(int(chunk) // max(n_str, 1), 1)
        G = torch.zeros_like(leaf)
        for b0 in range(0, n_ev, B):
            b1 = min(b0 + B, n_ev)
            sub = {k: v[b0:b1] for k, v in ev.items()}
            s = (A[b0:b1].detach() * self._per_string(leaf, sub, chunk)).sum()
            G += torch.autograd.grad(s, leaf)[0]
        return G

    def _sum_strings(self, F_str, geom_dict):
        w = geom_dict.get('string_weights', None)
        if w is None:
            return F_str.sum(dim=1)
        w = torch.sigmoid(_as_t(w, self.device)).reshape(1, -1, 1, 1)
        return (w * F_str).sum(dim=1)

    def fisher_per_event(self, geom_dict, **kwargs):
        """-> (F (n_events, P, P) summed over strings, event tensors), for signal_event_params.

        Keeps the full graph to string_xy when it requires grad (as geometry_grads='direct').
        """
        if self.net is None:
            raise ValueError("train (fit_online) or load_model first")
        self._check_z(geom_dict)
        sxy = _string_xy(geom_dict, self.device)
        ev = self._event_tensors(kwargs['signal_event_params'])
        track = bool(self.geometry_grads) and sxy.requires_grad and torch.is_grad_enabled()
        with torch.set_grad_enabled(track):
            F_str = self._per_string(sxy if track else sxy.detach(), ev,
                                     int(kwargs.get('fisher_info_chunk_size', 65536)))
        return self._sum_strings(F_str, geom_dict), ev

    def __call__(self, geom_dict, **kwargs):
        """Same contract as OMFisherNetLoss.__call__; 'fisher_info_chunk_size' counts
        (event, string) rows per net pass."""
        if self.net is None:
            raise ValueError("train (fit_online) or load_model first")
        params = kwargs.get('signal_event_params', None)
        if params is None:
            sampler = kwargs.get('signal_sampler', None)
            if sampler is None:
                raise ValueError("provide signal_event_params or a signal_sampler")
            params = sampler.sample_events(int(kwargs.get('num_events', 100)))
        metric = kwargs.get('fisher_res_metric', 'fom')
        use_rel_e = bool(kwargs.get('use_relative_energy', False))
        chunk = int(kwargs.get('fisher_info_chunk_size', 65536))

        self._check_z(geom_dict)
        sxy = _string_xy(geom_dict, self.device)
        ev = self._event_tensors(params)
        track = bool(self.geometry_grads) and sxy.requires_grad and torch.is_grad_enabled()
        chunked = track and self.geometry_grads == 'chunked'

        with torch.set_grad_enabled(track and not chunked):
            F_str = self._per_string(sxy if track and not chunked else sxy.detach(), ev, chunk)
        F_in = F_str.detach().requires_grad_(True) if chunked else F_str
        F = self._sum_strings(F_in, geom_dict)

        res = resolution_from_fisher(F, self.fisher_params, ev['energy'], ev['zenith'],
                                     self.resolution_type, use_rel_e)
        total = self._aggregate(res, metric)

        if chunked:
            A, = torch.autograd.grad(total, F_in, retain_graph=True, allow_unused=True)
            if A is not None:
                G = self._position_grad(sxy, ev, A, chunk)
                corr = (sxy * G).sum()           # value 0, gradient G w.r.t. string_xy
                total = total + (corr - corr.detach())

        key = f'{self.resolution_type}_resolution'
        return {f'{key}_loss': total, f'{key}_per_event': res,
                'resolution_params': params,
                'fisher_info_per_string_per_event': F_str.detach()}


# --------------------------------------------------------------------------- #
#  Training data                                                               #
# --------------------------------------------------------------------------- #

class StringFisherTargets(OMFisherTargets):
    """On-the-fly per-string Fisher targets: fresh events, identical strings placed around each.

    The string counterpart of OMFisherTargets. Calling it with n_events returns a batch dict
    (on the Fisher loss's device): string_xy (N, 2), vertex, energy, zenith, azimuth (travel),
    event_id, and F (N, P, P): fisher_loss's per-OM Fisher summed over the string's OMs at
    heights string_z. FlowFisherResolutionLoss gives exact targets; FlowFisherMCResolutionLoss
    single-draw MC ones, whose string sums are again unbiased.

    string_z : (K,) heights of the OMs on every string (absolute, m).

    Most strings go around the track: at a point of it, plus a horizontal offset that is
    log-uniform in d_perp_range with a uniform angle. With a region (dict: center (x, y),
    radius of the disk the strings can occupy) the point is uniform along the track's passage
    through that disk times the strings' z-range, extended by d_perp_range[1] (around the
    closest approach to the centre if it misses); a fraction uniform_frac of the strings is
    uniform in the disk. Without a region the point is uniform in d_long_range from the
    vertex, and the uniform fraction lies in a square of half-size uniform_half_size about it.

    drop_stopped : bool
        Redraw events whose muon stopped before reaching the detector (energy at the muon
        mass; only with a RangeSampler that propagates muons).
    chunk : int
        (event, OM) rows per fisher_per_om pass.
    """

    def __init__(self, fisher_loss, sampler, string_z, strings_per_event=16,
                 d_perp_range=(1.0, 400.0), d_long_range=(-200.0, 1500.0), uniform_frac=0.1,
                 uniform_half_size=600.0, region=None, drop_stopped=False, chunk=8192,
                 seed=None):
        if fisher_loss.sample_hits:
            print("StringFisherTargets: fisher_loss.sample_hits=True samples the hit "
                  "selection; use sample_hits=False for exact targets.")
        self.fisher_loss, self.sampler = fisher_loss, sampler
        self.string_z = _z_list(string_z)
        self.strings_per_event, self.chunk = int(strings_per_event), int(chunk)
        self.d_perp_range, self.d_long_range = tuple(d_perp_range), tuple(d_long_range)
        self.uniform_frac, self.uniform_half_size = float(uniform_frac), float(uniform_half_size)
        z = np.asarray(self.string_z)
        # _passage (inherited) works on a cylinder: the disk times the strings' z-range
        self.region = None if region is None else dict(
            center=np.array([*np.asarray(region.get('center', (0.0, 0.0)), float).reshape(-1)[:2],
                             0.5 * (z.min() + z.max())]),
            radius=float(region['radius']), height=float(z.max() - z.min()))
        self.drop_stopped = bool(drop_stopped)
        self.rng = np.random.default_rng(seed)

    def _events(self, n):
        if not self.drop_stopped:
            return self.sampler.sample_events(n)
        evs, tries = [], 0
        while len(evs) < n:
            new = self.sampler.sample_events(int(1.8 * (n - len(evs))) + 8)
            if self.drop_stopped:
                new = [e for e in new
                       if float(torch.as_tensor(e['energy']).reshape(-1)[0]) > _M_MU * (1 + 1e-6)]
            evs += new
            tries += 1
            if tries > 50 and len(evs) < n:
                raise RuntimeError("StringFisherTargets: almost every muon stopped before the "
                                   "detector; use drop_stopped=False")
        return evs[:n]

    def _place(self, ev):
        """(strings_per_event, 2) string positions around one event's track, and its vertex."""
        n_u = int(round(self.uniform_frac * self.strings_per_event))
        n_t = self.strings_per_event - n_u
        v = np.asarray(torch.as_tensor(ev['position']).detach().cpu(), float).reshape(3)
        zen = float(torch.as_tensor(ev['zenith']).reshape(-1)[0])
        azi = float(torch.as_tensor(ev['azimuth']).reshape(-1)[0])
        u = np.array([math.sin(zen) * math.cos(azi), math.sin(zen) * math.sin(azi), math.cos(zen)])
        s = self.rng.uniform(*(self.d_long_range if self.region is None
                               else self._passage(v, u)), n_t)
        lo, hi = math.log(self.d_perp_range[0]), math.log(self.d_perp_range[1])
        dp = np.exp(self.rng.uniform(lo, hi, n_t))
        ph = self.rng.uniform(0.0, 2.0 * math.pi, n_t)
        xy_t = (v[:2] + s[:, None] * u[:2]
                + dp[:, None] * np.column_stack([np.cos(ph), np.sin(ph)]))
        if self.region is None:
            xy_u = v[:2] + self.rng.uniform(-self.uniform_half_size, self.uniform_half_size,
                                            (n_u, 2))
        else:
            r = self.region['radius'] * np.sqrt(self.rng.random(n_u))
            phi = self.rng.uniform(0.0, 2.0 * math.pi, n_u)
            xy_u = self.region['center'][:2] + np.column_stack([r * np.cos(phi), r * np.sin(phi)])
        return np.concatenate([xy_t, xy_u]), v

    def __call__(self, n_events):
        fl = self.fisher_loss
        dev, dt = fl.device, fl.dtype
        evs = self._events(int(n_events))
        placed = [self._place(ev) for ev in evs]
        S, z = self.strings_per_event, torch.tensor(self.string_z, dtype=torch.float64, device=dev)
        K = z.shape[0]
        sxy = torch.as_tensor(np.concatenate([p for p, _ in placed]), dtype=torch.float64,
                              device=dev)                                     # (n S, 2)
        om = torch.cat([sxy.repeat_interleave(K, 0), z.repeat(sxy.shape[0]).unsqueeze(1)], dim=1)
        om_ev = torch.arange(len(evs), device=dev).repeat_interleave(S * K)   # (n S K,)
        col = lambda k: torch.tensor([float(torch.as_tensor(e[k]).reshape(-1)[0]) for e in evs],
                                     dtype=torch.float64, device=dev)
        vert = torch.as_tensor(np.stack([v for _, v in placed]), dtype=torch.float64, device=dev)
        E, zen, azi = col('energy'), col('zenith'), col('azimuth')
        F = fl.fisher_per_om(om.to(dt), evs, om_ev, chunk=self.chunk)   # needs autograd inside
        P = F.shape[-1]
        F = F.detach().double().reshape(-1, K, P, P).sum(1)
        row = torch.arange(len(evs), device=dev).repeat_interleave(S)
        return {'string_xy': sxy, 'vertex': vert[row], 'energy': E[row], 'zenith': zen[row],
                'azimuth': azi[row], 'event_id': row, 'F': F, 'fisher_params': self.fisher_params}
