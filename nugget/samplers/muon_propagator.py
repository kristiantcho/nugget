"""Muon transport from a table of pre-propagated muons, in PyTorch.

Port of fishNeT's MuonTable / MuonPropagator (github.com/ojanik/fishNeT), used by RangeSampler's
muon_propagation option. The table (muon_energy_loss_table_full.npz in nugget's data directory) holds

    energy_grid          (n_E,)                    start energies, GeV
    distance_grid        (n_dist,)                 distances, m of the table's medium
    all_energy_profiles  (n_E, n_muons, n_dist)    energy of each simulated muon at each distance, GeV

with n_muons independent muons per start energy; a muon that has stopped has its rest energy M_MU.
One draw picks one of these muons and reads off its energy, so survival is part of the draw.

Changes from fishNeT:
- The drawn table muon started at a grid energy, not at the event's energy. Its loss is moved onto the
  event's energy through E + a/b, the variable that dE/dx = -(a + b E) shrinks by a fixed factor.
- Below the first distance node, ln(E + a/b) is interpolated linearly in distance (exact for that
  dE/dx). fishNeT interpolated ln E, which treats every loss as radiative: a 10 GeV muon kept about
  1 GeV at 500 m instead of stopping at about 40 m. A table muon that has stopped by the first node
  stops at its continuous-loss range, if that is shorter.
- Beyond the last distance node the muon is stopped instead of being looked up at the last node.
"""

import numpy as np
import torch

M_MU = 0.1056583745  # GeV, muon rest energy: the energy the table gives a stopped muon


class MuonPropagator:
    """Muon energy after a given distance, one random draw per event.

    Parameters
    ----------
    filename : the .npz table (default: muon_energy_loss_table_full.npz in nugget's data directory)
    device : torch device of the table and of the draws
    stochastic_bins : pick the energy and distance node at random between the two neighbours, with
        the interpolation weight as probability (default True); False takes the nearest node
    a, b : continuous loss dE/dx = -(a + b E) of the table's medium, in GeV/m and 1/m (default 0.24,
        3.0e-4: water). Only used below the first distance node and to move a table muon from its grid
        energy to the event's energy.
    table_density : density of the table's medium in g/cm^3 (default 1.0, water), to turn column depth
        into a distance in the table's medium
    """

    def __init__(self, filename=None, device=None, stochastic_bins=True, a=0.24, b=3.0e-4, table_density=1.0):
        if filename is None:
            # Imported here: nugget.losses imports nugget.samplers while it loads.
            from nugget.losses.effective_area import data_dir
            filename = data_dir / "muon_energy_loss_table_full.npz"
        with np.load(filename) as data:
            energy_grid = np.asarray(data["energy_grid"], dtype=float)
            distance_grid = np.asarray(data["distance_grid"], dtype=float)
            profiles = np.asarray(data["all_energy_profiles"], dtype=float)

        self.device = torch.device(device) if device is not None else torch.device("cpu")

        def t(x):
            return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64, device=self.device)

        self.energy_grid = t(energy_grid)
        self.log_energy_grid = t(np.log(energy_grid))
        self.log_distance_grid = t(np.log(distance_grid))
        self.profiles = t(profiles)
        self.n_muons = profiles.shape[1]
        self.min_energy, self.max_energy = float(energy_grid[0]), float(energy_grid[-1])
        self.min_distance, self.max_distance = float(distance_grid[0]), float(distance_grid[-1])
        self.stochastic_bins = bool(stochastic_bins)
        self.a, self.b = float(a), float(b)
        self.eps = self.a / self.b  # GeV; radiative losses dominate above it, ionisation below
        self.table_density = float(table_density)

    def _rand(self, shape, generator):
        return torch.rand(shape, generator=generator, device=self.device, dtype=torch.float64)

    def _node(self, log_value, log_grid, generator):
        """Grid node per value: the lower or upper neighbour, the upper with probability equal to the
        interpolation weight. Averaging the two would narrow the spread, as they hold independent muons."""
        i = (torch.searchsorted(log_grid, log_value.contiguous()) - 1).clamp(0, len(log_grid) - 2)
        w = ((log_value - log_grid[i]) / (log_grid[i + 1] - log_grid[i])).clamp(0.0, 1.0)
        up = self._rand(w.shape, generator) < w if self.stochastic_bins else w > 0.5
        return i + up.long()

    def continuous_range(self, energy):
        """Distance (m of the table's medium) at which dE/dx = -(a + b E) brings `energy` (GeV) to rest."""
        return torch.log((energy + self.eps) / (M_MU + self.eps)) / self.b

    def sample_energy(self, energy, distance, generator=None):
        """One draw of the muon energy (GeV) after `distance` (m of the table's medium) from `energy` (GeV).

        A muon that stops on the way comes back with M_MU. distance <= 0 returns `energy` unchanged.
        """
        energy = torch.as_tensor(energy, dtype=torch.float64, device=self.device)
        distance = torch.as_tensor(distance, dtype=torch.float64, device=self.device)
        if generator is not None and generator.device.type != self.device.type:
            generator = None  # a generator only draws on its own device
        if torch.any(energy > self.max_energy * (1 + 1e-9)):
            raise ValueError(f"muon energy up to {float(energy.max()):.3e} GeV exceeds the table maximum "
                             f"{self.max_energy:.3e} GeV")
        e0 = energy.clamp_min(M_MU)
        eps = self.eps

        # One simulated muon per event: a start-energy node and one of the n_muons muons started there.
        ie = self._node(torch.log(e0.clamp(self.min_energy, self.max_energy)), self.log_energy_grid, generator)
        im = torch.randint(0, self.n_muons, e0.shape, generator=generator, device=self.device)
        e_grid = self.energy_grid[ie]

        def at(i_dist):
            """That muon at distance node i_dist, moved from its grid energy to e0; and whether it stopped."""
            e_tab = self.profiles[ie, im, i_dist]
            stopped = e_tab <= M_MU * (1 + 1e-6)
            moved = (e0 + eps) * (e_tab + eps) / (e_grid + eps) - eps
            moved = torch.minimum(moved, e0).clamp_min(M_MU)
            return torch.where(stopped, torch.full_like(moved, M_MU), moved), stopped

        # Within the table: the node at (or, at random, next to) the distance.
        i_dist = self._node(torch.log(distance.clamp(self.min_distance, self.max_distance)),
                            self.log_distance_grid, generator)
        e_far, _ = at(i_dist)

        # Before the first node: ln(E + eps) linear in distance, from e0 at 0 to the muon's value at the first
        # node; or to M_MU at the continuous-loss range, if the muon had stopped there and that is shorter.
        e_first, stopped_first = at(torch.zeros_like(i_dist))
        length = torch.where(stopped_first, self.continuous_range(e0).clamp(max=self.min_distance),
                             torch.full_like(e0, self.min_distance)).clamp_min(1e-9)
        f = (distance.clamp_min(0.0) / length).clamp(max=1.0)
        e_near = (torch.exp(torch.log(e0 + eps) + f * (torch.log(e_first + eps) - torch.log(e0 + eps))) - eps)
        e_near = e_near.clamp_min(M_MU)

        out = torch.where(distance < self.min_distance, e_near, e_far)
        out = torch.where(distance > self.max_distance, torch.full_like(out, M_MU), out)
        return torch.where(distance <= 0.0, energy, out)


# --------------------------------------------------------------------- geometry

def distance_to_detector(vertex, direction, om_positions, radius, return_reached=False):
    """Path length (m) along each track from its vertex to the first point within `radius` of any OM.

    0 if the vertex already is that close. A track that never comes that close goes to its closest
    approach to the OMs (0 if it only moves away from them), which joins the first case continuously.
    vertex, direction (unit) : (n, 3); om_positions : (M, 3); all in m. Memory goes as n * M.
    return_reached: also return (n,) bool, whether the track comes within `radius` of an OM at all.
    """
    rel = om_positions.unsqueeze(0) - vertex.unsqueeze(1)              # (n, M, 3) vertex -> OM
    foot = (rel * direction.unsqueeze(1)).sum(-1)                       # path length to the closest approach
    perp2 = ((rel * rel).sum(-1) - foot ** 2).clamp_min(0.0)            # squared closest-approach distance
    half = (radius ** 2 - perp2).clamp_min(0.0).sqrt()                  # half the chord through the sphere
    crosses = (perp2 <= radius ** 2) & (foot + half >= 0.0)             # a sphere not entirely behind the vertex
    inf = torch.full_like(foot, float("inf"))
    enter = torch.where(crosses, (foot - half).clamp_min(0.0), inf).amin(1)

    t_closest = foot.clamp_min(0.0)
    d2 = perp2 + (foot - t_closest) ** 2                                # squared distance to each OM at t >= 0
    closest = t_closest.gather(1, d2.argmin(1, keepdim=True)).squeeze(1)
    reached = torch.isfinite(enter)
    t = torch.where(reached, enter, closest)
    return (t, reached) if return_reached else t


# ------------------------------------------------------------------ shared table

_DEFAULT_PROPAGATORS = {}


def default_propagator(device=None):
    """One MuonPropagator per device, built on first use (the table is 80 MB)."""
    key = str(torch.device(device) if device is not None else torch.device("cpu"))
    if key not in _DEFAULT_PROPAGATORS:
        _DEFAULT_PROPAGATORS[key] = MuonPropagator(device=device)
    return _DEFAULT_PROPAGATORS[key]
