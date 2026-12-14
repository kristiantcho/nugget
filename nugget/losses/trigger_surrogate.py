"""Differentiable surrogate g(event, geometry) ~ E[M | event, geometry], M the number of distinct
OMs in the largest causal cluster of L2 hits (KM3NeT online filter, arXiv:2506.05881 4.2-4.6),
learned from simulated pulses of nu_mu events in random sub-geometries of the dense grid. Same
network and torch inputs as the FlavorSurrogate, so g is differentiable in the OM positions."""

import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from torch.utils.data import Dataset, DataLoader, BatchSampler, RandomSampler, SequentialSampler

from nugget.losses.base_loss import LossFunction
from nugget.losses.flavor_surrogate import (
    ENERGY_COLUMNS, VERTEX_COLUMNS, FlavorSurrogate, FlavorSurrogateNet, _event_tensors,
    point_strings, string_layout,
)
from nugget.surrogates.FlowMatchLY import _reseed_dataset_rng_in_worker, _resolve_pin_memory
from nugget.surrogates.FlowMatchReco import RecoFlowDataset, _ragged_indices

C_VAC = 0.299792458   # m/ns
# L1/L2 windows and L2 angle: paper Table 1; extra time: 4.7; group index of this simulation's
# water (the paper's is ~1.35). max_multiplicity caps M (None = exact).
TRIGGER_DEFAULTS = dict(l1_window=20.0, l2_window=10.0, l2_max_angle=90.0, group_index=1.38,
                        t_extra=25.0, max_multiplicity=None)


# --------------------------------------------------------------------------- #
#  Trigger                                                                     #
# --------------------------------------------------------------------------- #

def l2_hits(om, pmt, t, pmt_dir, l1_window=20.0, l2_window=10.0, l2_max_angle=90.0):
    """Pulses (OM, PMT index into pmt_dir, time) -> (om, time) of the L2 hits. L1: pulses of one
    OM chained by gaps <= l1_window; L2: an L1 with two pulses on different PMTs within
    l2_window whose axes are <= l2_max_angle apart. A hit's time is its first pulse's."""
    n = len(t)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0)
    o = np.lexsort((t, om))
    om, pmt, t = om[o], pmt[o], t[o]
    new = np.ones(n, dtype=bool)
    new[1:] = (om[1:] != om[:-1]) | (np.diff(t) > l1_window)
    grp = np.cumsum(new) - 1
    l2 = np.zeros(int(grp[-1]) + 1, dtype=bool)
    cos_min = math.cos(math.radians(l2_max_angle)) - 1e-9
    # pairs (a, a + k) for growing k; once a pair leaves the group or the window, so do all
    # later ones of that a
    a, k = np.arange(n - 1), 1
    while len(a):
        a = a[(grp[a + k] == grp[a]) & (t[a + k] - t[a] <= l2_window)]
        b = a + k
        ok = (pmt[a] != pmt[b]) & ((pmt_dir[pmt[a]] * pmt_dir[pmt[b]]).sum(1) >= cos_min)
        l2[grp[a[ok]]] = True
        k += 1
        a = a[~l2[grp[a]] & (a + k < n)]
    first = np.flatnonzero(new)[l2]
    return om[first], t[first]


def _causal(x, t, slowness, t_extra, block=2048):
    """(m, m) bool: |t_i - t_j| <= slowness |x_i - x_j| + t_extra."""
    out = np.empty((len(t), len(t)), dtype=bool)
    for s in range(0, len(t), block):
        out[s:s + block] = (np.abs(t[s:s + block, None] - t[None])
                            <= slowness * cdist(x[s:s + block], x) + t_extra)
    return out


def cluster_multiplicity(om, t, om_pos, group_index=1.38, t_extra=25.0, max_multiplicity=None,
                         return_hits=False):
    """Distinct OMs in the largest causal cluster of the L2 hits (om, t): per primary hit, the
    later hits causally related to it, thinned by dropping the least-connected hit until all
    pairs are related (the paper's clique step); the max over primaries. return_hits: also the
    indices into (om, t) of that cluster's hits."""
    if len(t) == 0:
        return (0, np.empty(0, dtype=np.int64)) if return_hits else 0
    o = np.argsort(t, kind='stable')
    om, t = om[o], t[o]
    x = om_pos[om]
    slowness = group_index / C_VAC
    cap = math.inf if max_multiplicity is None else max_multiplicity
    best, hits = 1, o[:1]
    for i in range(len(t)):
        # a cluster has no more OMs than hits
        if len(t) - i <= best:
            break
        dx = np.linalg.norm(x[i:] - x[i], axis=1)
        cand = i + np.flatnonzero(t[i:] - t[i] <= slowness * dx + t_extra)
        if len(cand) <= best or len(np.unique(om[cand])) <= best:
            continue
        A = _causal(x[cand], t[cand], slowness, t_extra)
        deg = A.sum(1)
        alive = np.ones(len(cand), dtype=bool)
        n = len(cand)
        while n > best:
            j = int(np.argmin(np.where(alive, deg, n + 1)))
            if deg[j] == n:       # degrees count the hit itself
                break
            alive[j] = False
            deg -= A[j]
            n -= 1
        if n > best:
            k = len(np.unique(om[cand[alive]]))
            if k > best:
                best, hits = k, o[cand[alive]]
        if best >= cap:
            break
    best = int(min(best, cap))
    return (best, hits) if return_hits else best


# --------------------------------------------------------------------------- #
#  Dataset                                                                     #
# --------------------------------------------------------------------------- #

def _geometry_tensors(geo, active, n_om):
    """Per-event bool OM masks -> om_pos (B, S, O, 3), om_mask (B, S, O), str_mask (B, S)."""
    strings = [np.flatnonzero(np.logical_or.reduceat(a, geo.str_om_start)) for a in active]
    n, S = len(active), max(max(len(s) for s in strings), 1)
    om_pos = np.zeros((n, S, n_om, 3), dtype=np.float32)
    om_mask = np.zeros((n, S, n_om), dtype=bool)
    str_mask = np.zeros((n, S), dtype=bool)
    for i, (s, act) in enumerate(zip(strings, active)):
        on = np.arange(n_om) < geo.str_om_count[s][:, None]
        om = np.where(on, geo.str_om_start[s][:, None] + np.arange(n_om), 0)
        om_pos[i, :len(s)] = geo.om_pos[om]
        om_mask[i, :len(s)] = on & act[om]
        str_mask[i, :len(s)] = True
    return torch.from_numpy(om_pos), torch.from_numpy(om_mask), torch.from_numpy(str_mask)


class TriggerSurrogateDataset(Dataset):
    """nu_mu events of one parquet, each in its own random sub-geometry of the dense grid (its
    strings drawn per event, their number per batch): the surrogate's inputs and M of one
    simulated response (0 when the sub-geometry sees no light, no pulse or no L2 hit).
    deterministic: every batch's draws are a function of seed and its indices, so a validation
    set is the same on every pass. extra_columns: more per-event parquet columns, kept in
    self.source.event_columns."""

    def __init__(self, parquet_path, geometry_csv_path, energy_column='neutrino_energy',
                 num_events_per_epoch=None, seed=None, uniform_energy_zenith=True,
                 n_energy_bins=20, n_coszen_bins=20, n_strings_range=(10, 500),
                 om_drop_prob=0.5, om_drop_range=(0.0, 0.5), pulse_params=None,
                 trigger_params=None, parquet_dir_is_arrival=True, deterministic=False,
                 event_filter=None, extra_columns=(), verbose=True):
        unknown = set(trigger_params or {}) - set(TRIGGER_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown trigger parameters {sorted(unknown)}")
        self.trigger = {**TRIGGER_DEFAULTS, **(trigger_params or {})}
        self.source = RecoFlowDataset(
            parquet_path, geometry_csv_path, num_events_per_epoch=num_events_per_epoch,
            seed=seed, energy_column=energy_column, use_pulses=True, pulse_params=pulse_params,
            n_strings_range=n_strings_range, om_drop_prob=om_drop_prob,
            om_drop_range=om_drop_range, uniform_energy_zenith=uniform_energy_zenith,
            n_energy_bins=n_energy_bins, n_coszen_bins=n_coszen_bins,
            event_filter=event_filter,
            event_columns=tuple(dict.fromkeys((*VERTEX_COLUMNS, *extra_columns))),
            verbose=verbose)
        src, geo = self.source, self.source.geometry
        self._seed = 0 if seed is None and deterministic else seed
        self.deterministic = bool(deterministic)
        self.num_samples_per_epoch = src.num_samples_per_epoch
        self._n_om = int(geo.str_om_count.max())
        self.vertex = np.stack([src.event_columns[c] for c in VERTEX_COLUMNS],
                               axis=1).astype(np.float32)
        # muon parquet zenith/azimuth point back to where the neutrino came from
        self.travel = -src._dir if parquet_dir_is_arrival else src._dir.copy()
        self.log10e = src._log10e
        self.config = {**src.masking, 'energy_column': energy_column,
                       'uniform_energy_zenith': bool(uniform_energy_zenith),
                       'pulse_params': dict(src.pulses.params), 'trigger': dict(self.trigger),
                       'parquet_dir_is_arrival': bool(parquet_dir_is_arrival)}

    @property
    def _rng(self):
        return self.source._rng

    @_rng.setter
    def _rng(self, rng):
        self.source._rng = rng

    def __len__(self):
        return self.num_samples_per_epoch

    def multiplicity(self, e, om_active=None):
        """M of one simulated response of event e in the OMs om_active (None = all)."""
        src, geo, tr = self.source, self.source.geometry, self.trigger
        rows = np.arange(src._ev_start[e], src._ev_end[e])
        g = src._row_geo[rows].astype(np.int64)
        if om_active is not None:
            keep = om_active[geo.pmt_om[g]]
            rows, g = rows[keep], g[keep]
        if len(rows) == 0:
            return 0
        cnt = src._row_ph_count[rows]
        t = src._times[_ragged_indices(src._row_ph_start[rows], cnt)].astype(np.float64)
        tok, t, _ = src.pulses(np.repeat(g, cnt), t, self._rng)
        if len(t) == 0:
            return 0
        om, th = l2_hits(geo.pmt_om[tok], tok, t, geo.pmt_dir, tr['l1_window'],
                         tr['l2_window'], tr['l2_max_angle'])
        return cluster_multiplicity(om, th, geo.om_pos, tr['group_index'], tr['t_extra'],
                                    tr['max_multiplicity'])

    def get_batch(self, indices):
        """Dict: om_pos (B, S, O, 3), om_mask (B, S, O), str_mask (B, S), vertex, travel,
        log10_e, m (B,) and event."""
        idx = np.asarray(indices).reshape(-1)
        if self.deterministic:
            self._rng = np.random.default_rng([int(self._seed), int(idx[0])])
        src, geo = self.source, self.source.geometry
        # sub-geometries drawn independently of the events, and every draw kept
        ev = src._sample_events(len(idx))
        masking = dict(src.masking)
        if masking['n_strings_range'] is not None:
            # one string count for the whole batch, so no event is padded to a larger one
            lo, hi = masking['n_strings_range']
            n = int(self._rng.integers(lo, hi + 1))
            masking['n_strings_range'] = (n, n)
        active = [geo.sample_active(self._rng, **masking) for _ in ev]
        m = np.array([self.multiplicity(e, a) for e, a in zip(ev, active)], dtype=np.float32)
        om_pos, om_mask, str_mask = _geometry_tensors(geo, active, self._n_om)
        return {'om_pos': om_pos, 'om_mask': om_mask, 'str_mask': str_mask,
                'vertex': torch.from_numpy(self.vertex[ev]),
                'travel': torch.from_numpy(self.travel[ev]),
                'log10_e': torch.from_numpy(self.log10e[ev]),
                'm': torch.from_numpy(m), 'event': torch.from_numpy(ev)}

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            idx = np.arange(len(self))[idx]
        if isinstance(idx, (list, np.ndarray)):
            return self.get_batch(idx)
        return self.get_batch([idx])


# --------------------------------------------------------------------------- #
#  Model                                                                       #
# --------------------------------------------------------------------------- #

class TriggerSurrogate:
    """g(event, geometry) ~ E[M | event, geometry]; the network's one output is log E[M]."""

    _CONFIG_KEYS = ('energy_type', 'd_model', 'om_depth', 'string_depth', 'n_heads',
                    'ffn_dim', 'cond_dim', 'dropout', 'head_width', 'head_depth', 'mlp_ratio',
                    'head_dropout', 'length_scale', 'log10e_mean', 'log10e_std')

    # same inputs, dtype, optimisation and checkpoint plumbing as the flavor surrogate
    param_dtype = FlavorSurrogate.param_dtype
    _prep = FlavorSurrogate._prep
    _autocast = FlavorSurrogate._autocast
    _build_scheduler = FlavorSurrogate._build_scheduler
    _scheduler_step = FlavorSurrogate._scheduler_step
    save_model = FlavorSurrogate.save_model
    load_model = FlavorSurrogate.load_model

    def __init__(self, device=None, energy_type='neutrino', d_model=64, om_depth=2,
                 string_depth=4, n_heads=4, ffn_dim=256, cond_dim=128, dropout=0.0,
                 head_width=256, head_depth=4, mlp_ratio=2, head_dropout=0.0,
                 length_scale=500.0, learning_rate=3e-4, weight_decay=1e-5,
                 lr_schedule='warmup_cosine', warmup_steps=1000, warmup_frac=0.1, min_lr=1e-5,
                 amp=False):
        if energy_type not in ENERGY_COLUMNS:
            raise ValueError(f"energy_type must be one of {sorted(ENERGY_COLUMNS)}")
        if lr_schedule not in ('warmup_cosine', 'onecycle', 'constant'):
            raise ValueError("lr_schedule must be 'warmup_cosine', 'onecycle' or 'constant'")
        self.device = device if device is not None else torch.device('cpu')
        self.energy_type = energy_type
        self.d_model, self.om_depth, self.string_depth = d_model, om_depth, string_depth
        self.n_heads, self.ffn_dim, self.cond_dim, self.dropout = n_heads, ffn_dim, cond_dim, dropout
        self.head_width, self.head_depth, self.mlp_ratio = head_width, head_depth, mlp_ratio
        self.head_dropout, self.length_scale = head_dropout, length_scale
        self.log10e_mean, self.log10e_std = None, None
        self.learning_rate, self.weight_decay = learning_rate, weight_decay
        self.lr_schedule, self.warmup_steps = lr_schedule, warmup_steps
        self.warmup_frac, self.min_lr = warmup_frac, min_lr
        self.amp = amp

        self.data_config = None
        self.net = None
        self.optimizer = None
        self.lr_scheduler = None
        self.train_losses, self.val_losses, self.metrics = [], [], []
        self.best_state_dict = None
        self.is_trained = False

    # ---------------- network ----------------

    def build_network(self):
        # explicit float32: nugget sets a float64 default dtype
        self.net = FlavorSurrogateNet(
            self.d_model, self.om_depth, self.string_depth, self.n_heads, self.ffn_dim,
            self.cond_dim, self.dropout, self.head_width, self.head_depth, self.mlp_ratio,
            self.head_dropout).to(device=self.device, dtype=torch.float32)
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.learning_rate,
                                           weight_decay=self.weight_decay)
        print(f"TriggerSurrogate: {self.energy_type} energy, d_model={self.d_model}, "
              f"OM/string depth {self.om_depth}/{self.string_depth}, head "
              f"{self.head_width}x{self.head_depth} "
              f"({sum(p.numel() for p in self.net.parameters()):,} params)")

    # ---------------- prediction ----------------

    def log_mean(self, om_pos, om_mask, str_mask, vertex, travel, log10_e, amp=None):
        """(B,) log E[M] for OMs om_pos (B, S, O, 3) on strings (axis 1; om_mask/str_mask mark
        the present ones) and events vertex, travel (B, 3), log10_e (B,)."""
        return FlavorSurrogate.logits(self, om_pos, om_mask, str_mask, vertex, travel,
                                      log10_e, amp)

    def batch_log_mean(self, batch):
        return self.log_mean(batch['om_pos'], batch['om_mask'], batch['str_mask'],
                             batch['vertex'], batch['travel'], batch['log10_e'])

    def as_trained(self, event_params):
        """Sampler events -> the inputs it was trained on: the interaction vertex and neutrino
        energy for energy_type='neutrino'; a muon-level surrogate takes the propagated muon."""
        if self.energy_type != 'neutrino':
            return event_params
        return [{**e, 'position': e.get('interaction_vertex', e['position']),
                 'energy': e.get('neutrino_energy', e['energy'])} for e in event_params]

    def predict_geometry(self, points_3d, event_params, string_xy=None, events_per_batch=64,
                         amp=False):
        """(n_events,) E[M] of event_params (sampler dicts: travel directions; see as_trained)
        in the detector points_3d, differentiable in points_3d. Points form strings by exact
        (x, y)."""
        self.net.eval()
        pts = torch.as_tensor(points_3d, device=self.device)
        row, n_rows = point_strings(pts, string_xy)
        idx = string_layout(row, n_rows)
        om_pos, om_mask = pts[idx.clamp(min=0)], idx >= 0
        str_mask = om_mask.any(1)
        V, U, logE = _event_tensors(self.as_trained(event_params), self.device)
        out = []
        for s in range(0, len(V), events_per_batch):
            B = len(V[s:s + events_per_batch])
            out.append(torch.exp(self.log_mean(
                om_pos.expand(B, -1, -1, -1), om_mask.expand(B, -1, -1),
                str_mask.expand(B, -1), V[s:s + B], U[s:s + B], logE[s:s + B], amp=amp)))
        return torch.cat(out)

    # ---------------- training ----------------

    @staticmethod
    def poisson_loss(z, m):
        """Mean of exp(z) - m z: minimised by exp(z) = E[M | inputs] whatever M's distribution."""
        return F.poisson_nll_loss(z, m.to(z), log_input=True, full=False)

    @torch.no_grad()
    def evaluate(self, dataloader, max_batches=None, n_bins=10):
        """Poisson NLL, MSE and R^2 against the sampled M, and the calibration error over
        n_bins quantile bins of the prediction (sum over bins of |sum pred - sum M|, / sum M)."""
        self.net.eval()
        z, m = [], []
        for i, batch in enumerate(dataloader):
            if max_batches is not None and i >= max_batches:
                break
            z.append(self.batch_log_mean(batch).double().cpu())
            m.append(batch['m'].double())
        z, m = torch.cat(z), torch.cat(m)
        nll = float(self.poisson_loss(z, m))
        p, m = torch.exp(z).numpy(), m.numpy()
        mse = float(np.mean((p - m) ** 2))
        edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
        b = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, n_bins - 1)
        gap = np.abs(np.bincount(b, p, n_bins) - np.bincount(b, m, n_bins))
        return {'nll': nll, 'mse': mse, 'r2': 1.0 - mse / max(float(np.var(m)), 1e-12),
                'calib': float(gap.sum() / max(m.sum(), 1e-12)),
                'mean_pred': float(p.mean()), 'mean_target': float(m.mean()),
                'frac_zero': float(np.mean(m == 0)), 'n_events': int(len(p))}

    def train_with_dataloader(self, train_dataloader, val_dataloader=None, epochs=100,
                              verbose=True, early_stopping_patience=20, grad_clip=1.0,
                              save_every_n_epochs=None, checkpoint_path=None, val_batches=None):
        """Poisson NLL against M of one sampled response per (event, geometry). Early stopping
        and best weights on val NLL."""
        ds = train_dataloader.dataset
        if self.log10e_mean is None:
            self.log10e_mean, self.log10e_std = float(ds.log10e.mean()), float(ds.log10e.std())
        if self.net is None:
            self.build_network()
        self.data_config = dict(ds.config)
        self._build_scheduler(len(train_dataloader) * epochs)

        best_val, patience = float('inf'), 0
        for epoch in range(epochs):
            self.net.train()
            t0 = time.time()
            tl, nb = 0.0, 0
            for batch in train_dataloader:
                self.optimizer.zero_grad(set_to_none=True)
                loss = self.poisson_loss(self.batch_log_mean(batch),
                                         batch['m'].to(self.device))
                loss.backward()
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), grad_clip)
                self.optimizer.step()
                self._scheduler_step()
                tl += loss.item()
                nb += 1
            tl /= max(nb, 1)
            self.train_losses.append(tl)

            m = None
            if val_dataloader is not None:
                m = self.evaluate(val_dataloader, max_batches=val_batches)
                self.val_losses.append(m['nll'])
                self.metrics.append({'epoch': epoch + 1, **m})
                if m['nll'] < best_val:
                    best_val, patience = m['nll'], 0
                    self.best_state_dict = {k: v.detach().clone()
                                            for k, v in self.net.state_dict().items()}
                else:
                    patience += 1

            if verbose:
                msg = f"Epoch {epoch+1}/{epochs}  train {tl:.5f}"
                if m is not None:
                    msg += (f"  val {m['nll']:.5f}  mse {m['mse']:.3f}  r2 {m['r2']:.4f}  "
                            f"calib {m['calib']:.4f}  mean {m['mean_pred']:.3f}/"
                            f"{m['mean_target']:.3f}")
                print(msg + f"  lr {self.optimizer.param_groups[0]['lr']:.2e}"
                      f"  ({time.time()-t0:.1f}s)", flush=True)

            if val_dataloader is not None and patience >= early_stopping_patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch+1} (best val {best_val:.5f})")
                break

            if save_every_n_epochs and checkpoint_path and (
                    (epoch + 1) % save_every_n_epochs == 0 or epoch + 1 == epochs):
                d = os.path.dirname(checkpoint_path)
                if d:
                    os.makedirs(d, exist_ok=True)
                self.save_model(checkpoint_path, state=self.best_state_dict)

        if self.best_state_dict is not None:
            self.net.load_state_dict(self.best_state_dict)
            if verbose:
                print(f"Restored best weights (val {best_val:.5f})")
        self.is_trained = True
        return {'train_loss': self.train_losses, 'val_loss': self.val_losses,
                'metrics': self.metrics}

    # ---------------- dataloaders ----------------

    def create_dataloader(self, parquet_path, geometry_csv_path, num_events_per_epoch=None,
                          batch_size=128, shuffle=True, num_workers=0, seed=None,
                          event_filter=None, deterministic=False, pin_memory=None, **data_kw):
        """Loader over a nu_mu parquet; event_filter: set of (run_id, event_id) to use. data_kw
        go to TriggerSurrogateDataset (sub-geometries, pulse/trigger params, ...)."""
        ds = TriggerSurrogateDataset(
            parquet_path, geometry_csv_path, energy_column=ENERGY_COLUMNS[self.energy_type],
            num_events_per_epoch=num_events_per_epoch, seed=seed, deterministic=deterministic,
            event_filter=event_filter, **data_kw)
        base = RandomSampler(ds) if shuffle else SequentialSampler(ds)
        kw = dict(dataset=ds, batch_size=None,
                  sampler=BatchSampler(base, batch_size=batch_size, drop_last=False),
                  num_workers=num_workers,
                  pin_memory=_resolve_pin_memory(self.device, pin_memory))
        if num_workers > 0:
            kw['worker_init_fn'] = _reseed_dataset_rng_in_worker
            kw['persistent_workers'] = True
        return DataLoader(**kw)

    def create_val_dataloader(self, parquet_path, geometry_csv_path, num_events_per_epoch=None,
                              batch_size=128, num_workers=0, seed=0, **kw):
        """Fixed draws: every pass sees the same events, sub-geometries and responses."""
        return self.create_dataloader(
            parquet_path, geometry_csv_path, num_events_per_epoch=num_events_per_epoch,
            batch_size=batch_size, shuffle=False, num_workers=num_workers, seed=seed,
            deterministic=True, **kw)


# --------------------------------------------------------------------------- #
#  Loss                                                                        #
# --------------------------------------------------------------------------- #

class TriggerSurrogateLoss(LossFunction):
    """1 - mean soft trigger of the signal events in geom_dict['points_3d'], a soft cut at n_min
    on the surrogate's E[M]: 'sigmoid' sigmoid(ln(E[M] / n_min) / softness), or 'poisson'
    P(M' >= n_min) for M' Poisson with mean E[M] (M is overdispersed, so this is sharper).

    Returns 'trigger_surrogate_loss', 'trigger_surrogate_efficiency',
    'trigger_surrogate_t_per_event' and 'trigger_surrogate_m_per_event'. kwargs:
    'signal_event_params' (or 'signal_sampler' + 'num_events'),
    'trigger_surrogate_events_per_batch' (64), 'trigger_surrogate_event_weights'.
    """

    def __init__(self, surrogate, n_min=5.0, softness=0.2, cut='sigmoid', device=None):
        super().__init__(device)
        if cut not in ('sigmoid', 'poisson'):
            raise ValueError(f"cut must be 'sigmoid' or 'poisson', got {cut!r}")
        if isinstance(surrogate, str):
            surrogate = TriggerSurrogate(device=self.device).load_model(surrogate)
        self.surrogate = surrogate
        self.surrogate.net.requires_grad_(False)
        self.n_min, self.softness, self.cut = float(n_min), float(softness), cut

    def efficiency(self, m):
        if self.cut == 'poisson':
            k = torch.full_like(m, math.ceil(self.n_min))
            return torch.special.gammainc(k, m.clamp_min(0.0))
        return torch.sigmoid(torch.log(m.clamp_min(1e-30) / self.n_min) / self.softness)

    def __call__(self, geom_dict, **kwargs):
        params = kwargs.get('signal_event_params', None)
        if params is None:
            sampler = kwargs.get('signal_sampler', None)
            if sampler is None:
                raise ValueError("provide signal_event_params or a signal_sampler")
            params = sampler.sample_events(int(kwargs.get('num_events', 100)))
        m = self.surrogate.predict_geometry(
            geom_dict['points_3d'], params, string_xy=geom_dict.get('string_xy', None),
            events_per_batch=int(kwargs.get('trigger_surrogate_events_per_batch', 64)))
        t = self.efficiency(m)
        w = kwargs.get('trigger_surrogate_event_weights', None)
        if w is None:
            eff = t.mean()
        else:
            w = torch.as_tensor(w, device=t.device, dtype=t.dtype)
            eff = (w * t).sum() / w.sum()
        return {'trigger_surrogate_loss': 1.0 - eff, 'trigger_surrogate_efficiency': eff,
                't_per_event': t, 'trigger_surrogate_m_per_event': m}
