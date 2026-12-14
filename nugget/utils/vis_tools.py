import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, FuncFormatter
import math
import re # Added for regex pattern matching in GIF frame sorting
from typing import List, Dict, Union, Tuple, Optional, Any, Callable
import io # Added for GIF generation
import imageio # Added for GIF generation
from scipy.interpolate import griddata
import os # Added for file management
import tempfile # Added for temporary directory management
import glob # Added for file pattern matching
import shutil # Added for directory operations
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullLocator
# IPython is optional. In some HPC/CLI environments, importing IPython can fail
# due to missing native runtime symbols (e.g. sqlite/libstdc++ ABI issues).
try:
    from IPython.display import clear_output, display
except Exception:
    def clear_output(wait=False):
        return None

    def display(*args, **kwargs):
        return None

# Try importing plotly for interactive 3D plotting, but don't fail if not available
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# Try importing shapely for polygon union operations (e.g. unioning ROV safe
# spaces across strings), but don't fail if not available.
try:
    from shapely.geometry import Polygon as ShapelyPolygon
    from shapely.ops import unary_union
    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False

def sph_to_cart(theta, phi):
    """Converts spherical coordinates (zenith, azimuth) to a 3D Cartesian vector."""
    st, ct = torch.sin(theta), torch.cos(theta)
    sp, cp = torch.sin(phi), torch.cos(phi)
    return torch.stack([st * cp, st * sp, ct], dim=-1)

def cart_to_sph(vec):
    """Converts a 3D Cartesian vector to spherical coordinates (zenith, azimuth)."""
    vec = vec.squeeze()
    x, y, z = vec[..., 0], vec[..., 1], vec[..., 2]
    theta = torch.acos(torch.clamp(z, -1.0, 1.0))  # Zenith
    phi = torch.atan2(y, x)  # Azimuth
    return theta, phi


class Visualizer:
    """Base class for visualization tools in geometry optimization."""
    
    @staticmethod
    def _safe_tensor_convert(tensor_input, allow_none=True):
        """
        Safely convert torch tensors by cloning, detaching, and moving to CPU.
        Other data types are returned unchanged.
        
        Parameters:
        -----------
        tensor_input : Any
            Input that might be a torch tensor, list of tensors, or other data type.
        allow_none : bool
            Whether to allow None values to pass through.
            
        Returns:
        --------
        Any
            For torch.Tensor: cloned, detached tensor on CPU
            For list of tensors: list of cloned, detached tensors on CPU
            For other types: unchanged input
        """
        if tensor_input is None and allow_none:
            return None
        if torch.is_tensor(tensor_input):
            return tensor_input.clone().detach().cpu()
        elif isinstance(tensor_input, list):
            # Handle lists that might contain tensors
            return [Visualizer._safe_tensor_convert(item, allow_none) for item in tensor_input]
        return tensor_input
    
    # Define plot types as class constants
    PLOT_LOSS = "loss"
    PLOT_UW_LOSS = "uw_loss"
    PLOT_SNR_HISTORY = "snr_history"
    PLOT_LLR_HISTORY = "llr_history"
    PLOT_3D_POINTS = "3d_points"
    PLOT_STRING_XY = "string_xy"
    PLOT_Z_DIST = "z_distribution"
    PLOT_XY_PROJECTION = "xy_projection"
    PLOT_SIGNAL_CONTOUR = "signal_contour"
    PLOT_BACKGROUND_CONTOUR = "background_contour"
    PLOT_PARAM_1D = "parameter_1d"
    PLOT_PARAM_2D = "parameter_2d"
    PLOT_STRING_DIST = "string_distribution"
    PLOT_TRUE_FUNCTION = "true_function"
    PLOT_INTERP_FUNCTION = "interp_function"
    PLOT_ERROR_FUNCTION = "error_function"
    PLOT_SURROGATE_FUNCTION = "surrogate_function"
    PLOT_STRING_WEIGHTS_SCATTER = "string_weights_scatter"
    PLOT_LLR_CONTOUR = "llr_contour"
    PLOT_SIGNAL_LLR_CONTOUR = "signal_llr_contour"
    PLOT_BACKGROUND_LLR_CONTOUR = "background_llr_contour"
    PLOT_SIGNAL_LLR_CONTOUR_POINTS = "signal_llr_contour_points"
    PLOT_BACKGROUND_LLR_CONTOUR_POINTS = "background_llr_contour_points"
    PLOT_LLR_HISTOGRAM = "llr_histogram"
    PLOT_SNR_CONTOUR = "snr_contour"
    PLOT_TRUE_SIGNAL_LLR_CONTOUR = "true_signal_llr_contour"
    PLOT_TRUE_BACKGROUND_LLR_CONTOUR = "true_background_llr_contour"
    PLOT_SIGNAL_LIGHT_YIELD_CONTOUR = "signal_light_yield_contour"
    PLOT_SIGNAL_LIGHT_YIELD_CONTOUR_POINTS = "signal_light_yield_contour_points"
    PLOT_FISHER_INFO_CONTOUR = "fisher_info_contour"
    PLOT_ANGULAR_RESOLUTION = "angular_resolution"
    PLOT_ENERGY_RESOLUTION = "energy_resolution"
    PLOT_ENERGY_RESOLUTION_HIST = "energy_resolution_hist"
    PLOT_POINTSOURCE_FOM = "pointsource_fom"
    PLOT_ANGULAR_RESOLUTION_HISTORY = "angular_resolution_history"
    PLOT_ENERGY_RESOLUTION_HISTORY = "energy_resolution_history"
    PLOT_ANGULAR_RESOLUTION_VS_ZENITH = "angular_resolution_vs_zenith"
    PLOT_ANGULAR_RESOLUTION_VS_ENERGY = "angular_resolution_vs_energy"
    PLOT_ENERGY_RESOLUTION_VS_ENERGY = "energy_resolution_vs_energy"
    PLOT_POINTSOURCE_FOM_VS_ENERGY = "pointsource_fom_vs_energy"
    PLOT_EFFECTIVE_AREA_VS_ENERGY = "effective_area_vs_energy"
    PLOT_EVENTS_VS_ENERGY = "events_vs_energy"
    PLOT_LOSS_COMPONENTS = "loss_components"
    PLOT_UW_LOSS_COMPONENTS = "uw_loss_components"
    PLOT_LLR_HISTOGRAM_POINTS = "llr_histogram_points"
    PLOT_STRING_XY_ROV_PENALTY = "string_xy_rov_penalty"
    PLOT_STRING_XY_LOCAL_STRING_REPULSION = "string_xy_local_string_repulsion_penalty"
    PLOT_STRING_HISTORY = "string_history"
    PLOT_ALM_MU = "alm_mu"
    PLOT_ALM_LAMBDA = "alm_lambda"
    PLOT_DETECTOR_EFFICIENCY_HISTORY = "detector_efficiency_history"
    PLOT_EFFECTIVE_AREA_HISTORY = "effective_area_history"
    PLOT_FLUX_VARIANCE_HISTORY = "flux_variance_history"
    PLOT_FLUX_LIKELIHOOD_SCAN = "flux_likelihood_scan"
    PLOT_NN_DISTANCE_HISTORY = "nn_distance_history"
    PLOT_STRING_XY_CJB_PENALTY = "string_xy_cjb_penalty"
    PLOT_COST_HISTORY = "cost_history"


    def __init__(self, device=None, dim=3, domain_size=2.0, gif_temp_dir=None):
        """
        Initialize the visualizer.
        
        Parameters:
        -----------
        device : torch.device or None
            Device to use for computations.
        dim : int
            Dimensionality of the space (2 or 3).
        domain_size : float
            Size of the domain from -domain_size/2 to domain_size/2 in each dimension.
        """
        self.device = device if device is not None else torch.device('cpu')
        self.dim = dim
        self.domain_size = domain_size
        self.half_domain = domain_size / 2
        self.gif_frames = [] # Added to store frames for the GIF
        self.gif_temp_dir = gif_temp_dir# Temporary directory for storing individual images
        self.gif_image_paths = [] # List to track saved image paths

        # Running histories of scalar summaries derived from per-iteration tensors
        # (e.g. mean detector efficiency, mean effective area) that aren't already
        # accumulated in the optimizer's loss_dict/uw_loss_dict. Each entry is stored
        # as {iteration: value} so the plotted x-axis reflects the actual optimizer
        # iteration count (see Optimizer.optimize in basic_optimizer.py) rather than
        # the number of times visualize_progress happened to be called, and so a
        # NaN-revert (which replays the same iteration) overwrites instead of duplicating.
        self._mean_detector_efficiency_history = {}
        self._mean_effective_area_history = {}
        # Angular resolution history aggregated from resolution_per_event (via
        # resolution_stat), rather than the scalar angular_resolution_loss already
        # tracked in uw_loss_dict. Also keyed by iteration.
        self._angular_resolution_per_event_history = {}
        # Same for the energy resolution, from energy_resolution_per_event.
        self._energy_resolution_per_event_history = {}
        # vs-energy plots: {key: (iteration, bin edges, binned values)} of the first iteration seen,
        # drawn in grey under the current ones; a run restarting at an earlier iteration replaces it.
        self._initial_energy_bins = {}
        # History of the (weighted) average per-string mean distance to its 5 nearest
        # neighbours, accumulated across iterations for the 'nn_distance_history' plot.
        # Keyed by iteration (see the iteration-dict rationale on the detector
        # efficiency / effective area histories above) so the x-axis reflects the
        # actual optimizer iteration count and NaN-revert replays overwrite cleanly.
        self._nn_distance_history = {}
        # History of the global (weighted-softmin, if string_weights given) minimum
        # pairwise string-string distance, also shown on the 'nn_distance_history' plot.
        self._min_pairwise_distance_history = {}
        # CostLoss outputs per iteration: {iteration: {'total', 'cable', 'cjb_count', 'connection'}}.
        self._cost_history = {}

        # Cache of string XY positions (and weights) snapshotted once per unique
        # iteration whenever a 'string_history' plot is requested, so the full
        # trajectory each string traced over optimization can be drawn without the
        # caller needing to pass the starting positions or intermediate snapshots
        # themselves. The first snapshot recorded is treated as the starting geometry.
        self._string_xy_history = []
        self._string_weights_history = []
        self._string_history_iterations = []
        self._last_recorded_iteration_string_history = None

    @staticmethod
    def _z_value_for_confidence(confidence_level: float = 0.95) -> float:
        """Return the (two-sided) z-value for a given confidence level.

        Falls back to the 95% normal z-value if SciPy stats is unavailable.
        """
        try:
            confidence_level = float(confidence_level)
        except Exception:
            confidence_level = 0.95

        confidence_level = float(np.clip(confidence_level, 0.0, 1.0))
        if confidence_level <= 0.0:
            return 0.0

        try:
            from scipy.stats import norm

            return float(norm.ppf(0.5 + confidence_level / 2.0))
        except Exception:
            # Common default.
            return 1.959963984540054

    def _expand_likelihood_scans(self, plot_types, params):
        """'flux_likelihood_scan' -> one 'flux_likelihood_scan:<param>' entry per name when params is a list."""
        if plot_types is None or not isinstance(params, (list, tuple)):
            return plot_types
        out = []
        for plot_type in plot_types:
            if plot_type == self.PLOT_FLUX_LIKELIHOOD_SCAN:
                out.extend(f'{self.PLOT_FLUX_LIKELIHOOD_SCAN}:{p}' for p in params)
            else:
                out.append(plot_type)
        return out

    @staticmethod
    def _likelihood_scan_inputs(kwargs, param=None):
        """-> (name, theta_hat, has_value, sigma_conditional, sigma_profiled) for the scanned flux parameter, or None.

        param (e.g. from 'flux_likelihood_scan:<param>') overrides 'likelihood_scan_param'; a list there means its first.

        Asimov: -2 Delta ln L(theta) = (theta - theta_hat)^T F (theta - theta_hat). Scanning one parameter
        with the others fixed gives F_ii (Delta theta_i)^2; re-fitting the others at each point (profiling)
        gives (Delta theta_i)^2 / (F^-1)_ii, whose curvature is the Schur complement F_ii - F_in F_nn^-1 F_ni.
        """
        F = kwargs.get('analysis_fisher_matrix', None)
        names = kwargs.get('analysis_param_names', None)
        if F is None or not names:
            return None
        F = np.asarray(F.detach().cpu().numpy() if isinstance(F, torch.Tensor) else F, dtype=float)
        name = param or kwargs.get('likelihood_scan_param', None)
        if isinstance(name, (list, tuple)):
            name = name[0] if name else None
        name = name or (kwargs.get('flux_param_names', None) or names)[0]
        if name not in names:
            return None
        i = list(names).index(name)
        sigma_cond = 1.0 / np.sqrt(F[i, i]) if F[i, i] > 0 else np.nan
        sigma_prof = float(np.sqrt(max(np.linalg.pinv(F)[i, i], 0.0)))
        values = kwargs.get('analysis_param_values', None) or {}
        return name, float(values.get(name, 0.0)), name in values, float(sigma_cond), sigma_prof

    @staticmethod
    def _likelihood_scan_axes(ax, name, has_value, nsigma):
        """Labels, 68% / 95% lines and y range of a -2 Delta ln L scan."""
        for level, text in ((1.0, '68.3%'), (3.84, '95%')):
            ax.axhline(level, color='gray', linestyle=':', linewidth=1)
            ax.text(1.0, level, f' {text}', transform=ax.get_yaxis_transform(), va='center', fontsize=8,
                    color='gray', clip_on=False)
        ax.set_ylim(0.0, max(nsigma ** 2, 4.5))
        ax.set_title(f'Likelihood scan: {name}')
        ax.set_xlabel(name if has_value else rf'$\Delta$ {name}')
        ax.set_ylabel(r'$-2\,\Delta \ln L$')
        ax.grid(True, alpha=0.3)

    @staticmethod
    def _event_energies(event_params, axis=None):
        """Per-event energies (GeV) for the vs-energy plots. axis: 'neutrino', 'muon' (at the detector) or
        None (the params' 'energy'); params without that key fall back to 'energy'."""
        key = {'neutrino': 'neutrino_energy', 'muon': 'muon_energy'}.get(axis, 'energy')
        out = []
        for p in event_params:
            if isinstance(p, dict) and 'energy' in p:
                e = p.get(key, p['energy'])
                out.append(float(torch.as_tensor(e).detach().reshape(-1)[0].cpu()) if torch.is_tensor(e)
                           else float(np.asarray(e).reshape(-1)[0]))
        return np.array(out, dtype=float)

    @staticmethod
    def _energy_axis_label(axis=None, log10=False):
        name = {'neutrino': r'$E_\nu$', 'muon': r'$E_\mu$ at detector'}.get(axis, 'Energy')
        return f'log$_{{10}}$({name} / GeV)' if log10 else f'{name} (GeV)'

    @staticmethod
    def _ci_band_label(stat, percentiles=None, level=None):
        if stat == 'mean':
            return 'Mean ± 2σ'
        q_lo, q_hi = 16.0, 84.0
        try:
            if percentiles is not None and len(percentiles) == 2:
                q_lo, q_hi = sorted(float(q) for q in percentiles)
            elif level is not None:
                alpha = 0.5 * (1.0 - float(np.clip(float(level), 0.0, 1.0)))
                q_lo, q_hi = 100.0 * alpha, 100.0 * (1.0 - alpha)
        except Exception:
            q_lo, q_hi = 16.0, 84.0
        return f"Residual band (p{q_lo:g}-p{q_hi:g})"

    @staticmethod
    def _efficiency_weights(kwargs, n):
        """Per-event detector efficiencies as weights for the vs-energy statistics, or None if unavailable."""
        eff = kwargs.get('detector_efficiency_per_event', None)
        if eff is None:
            print("Warning: weight_by_efficiency needs 'detector_efficiency_per_event'; using unweighted statistics")
            return None
        w = (eff.detach().cpu().numpy() if torch.is_tensor(eff) else np.asarray(eff)).astype(float).reshape(-1)
        if len(w) != n:
            print(f"Warning: {len(w)} detector efficiencies for {n} events; using unweighted statistics")
            return None
        return w

    @staticmethod
    def _weighted_percentile(vals, weights, q):
        """Percentile q (0-100) of vals with weights (np.nanpercentile if weights is None)."""
        vals = np.asarray(vals, dtype=float)
        if weights is None:
            return float(np.nanpercentile(vals, q))
        w = np.asarray(weights, dtype=float)
        ok = np.isfinite(vals) & np.isfinite(w) & (w > 0)
        if not np.any(ok):
            return np.nan
        order = np.argsort(vals[ok])
        v, w = vals[ok][order], w[ok][order]
        cdf = (np.cumsum(w) - 0.5 * w) / w.sum()
        return float(np.interp(q / 100.0, cdf, v))

    @classmethod
    def _weighted_center(cls, vals, weights, stat):
        """(center, spread): weighted mean and std for stat='mean', weighted median and NaN otherwise."""
        vals = np.asarray(vals, dtype=float)
        if weights is None:
            if stat == 'mean':
                return float(np.nanmean(vals)), float(np.nanstd(vals))
            return float(np.nanmedian(vals)), np.nan
        if stat != 'mean':
            return cls._weighted_percentile(vals, weights, 50.0), np.nan
        w = np.asarray(weights, dtype=float)
        ok = np.isfinite(vals) & np.isfinite(w)
        if w[ok].sum() <= 0:
            return np.nan, np.nan
        mean = float(np.average(vals[ok], weights=w[ok]))
        return mean, float(np.sqrt(np.average((vals[ok] - mean) ** 2, weights=w[ok])))

    def _draw_initial_energy_bins(self, ax, key, iteration, edges, values, bar_style,
                                  log10_x=False, positive=False, show=True):
        """Store the first iteration's binned values for key; on later iterations draw them in grey
        (bars or dashed line) under the current ones. Edges in GeV."""
        it = -1 if iteration is None else int(iteration)
        stored = self._initial_energy_bins.get(key)
        if stored is None or it <= stored[0]:
            self._initial_energy_bins[key] = (it, np.asarray(edges, dtype=float).copy(),
                                              np.asarray(values, dtype=float).copy())
            return
        if not show:
            return
        _, e0, v0 = stored
        c0 = np.sqrt(e0[:-1] * e0[1:])
        if log10_x:
            e0, c0 = np.log10(e0), np.log10(c0)
        if bar_style:
            self._draw_energy_bars(ax, e0, c0, v0, label='Initial geometry', color='0.6',
                                   positive=positive, zorder=2)
        else:
            ok = np.isfinite(v0) & ((v0 > 0) if positive else True)
            ax.plot(c0[ok], v0[ok], 'o--', color='0.6', linewidth=1.5, markersize=5,
                    label='Initial geometry', zorder=1)

    @staticmethod
    def _decade_energy_xaxis(ax):
        """Log energy x-axis with ticks only at the decades, labelled 10^n, and no minor ticks."""
        
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,), numticks=50))
        ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.xaxis.set_minor_locator(NullLocator())

    @staticmethod
    def _draw_energy_bars(ax, edges, centers, values, lower=None, upper=None, yerr=None,
                          label=None, band_label=None, color='C0', positive=False, zorder=3):
        """Per-bin values as horizontal bars spanning each bin (edges, centers in plot x units); lower/upper
        as shaded boxes, yerr as error bars at the centers. positive: drop non-positive values (log y)."""
        values = np.asarray(values, dtype=float)
        lo, hi = np.asarray(edges[:-1], dtype=float), np.asarray(edges[1:], dtype=float)
        ok = np.isfinite(values) & ((values > 0) if positive else True)
        if not np.any(ok):
            return
        # Histogram outline as one Line2D (so legend loc='best' avoids it): adjacent bins are joined by
        # vertical steps; an empty bin breaks the line.
        xs, ys = [], []
        for i in range(len(values)):
            if not ok[i]:
                continue
            if xs and not ok[i - 1]:
                xs.append(np.nan); ys.append(np.nan)
            xs += [lo[i], hi[i]]; ys += [values[i], values[i]]
        ax.plot(xs, ys, color=color, linewidth=2.5, label=label, zorder=zorder)
        if lower is not None and upper is not None:
            lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
            band = ok & np.isfinite(lower) & np.isfinite(upper) & ((lower > 0) if positive else True)
            if np.any(band):
                ax.bar(lo[band], (upper - lower)[band], width=(hi - lo)[band], bottom=lower[band], align='edge',
                       color=color, alpha=0.2, linewidth=0, label=band_label, zorder=1)
        if yerr is not None:
            yerr = np.asarray(yerr, dtype=float)
            err = ok & np.isfinite(yerr)
            if np.any(err):
                ax.errorbar(np.asarray(centers, dtype=float)[err], values[err], yerr=yerr[err], fmt='none',
                            ecolor=color, elinewidth=1.5, capsize=3, zorder=2)

    @staticmethod
    def _compute_fom_from_resolution(values, min_resolution=1e-12):
        """Compute FOM and propagated uncertainty from per-event resolutions.

        FOM is defined as sqrt(sum_i(1 / r_i^2)). The uncertainty is propagated as
        (1 / (2 * FOM)) * sqrt(sum_i(1 / r_i^4)).
        """
        # Use float64 explicitly to avoid overflow in 1/r^4 on float32 inputs.
        vals = np.asarray(values, dtype=np.float64)
        min_resolution = float(min_resolution)
        valid_mask = np.isfinite(vals) & (vals > min_resolution)
        vals = vals[valid_mask]
        if vals.size == 0:
            return np.nan, np.nan

        inv_sq = 1.0 / np.square(vals)
        fom = float(np.sqrt(np.sum(inv_sq)))
        if not np.isfinite(fom) or fom < 0.0:
            return np.nan, np.nan

        inv_four = np.square(inv_sq)
        fom_err = float((0.5 / fom) * np.sqrt(np.sum(inv_four)))
        if not np.isfinite(fom_err):
            fom_err = np.nan
        return fom, fom_err

    @staticmethod
    def _moving_average(values, window):
        """Trailing (causal) moving average, defined at every index like the input.

        At index i, averages values[max(0, i-window+1):i+1] so the returned array
        has the same length as the input and the first `window-1` points are
        averaged over however many samples are actually available (no NaN warm-up).
        `None` entries (used elsewhere to represent skipped iterations) are treated
        as missing and excluded from the local average.
        """
        window = max(1, int(window))
        arr = np.array([np.nan if v is None else v for v in values], dtype=np.float64)
        n = arr.shape[0]
        result = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            lo = max(0, i - window + 1)
            segment = arr[lo:i + 1]
            finite_segment = segment[np.isfinite(segment)]
            if finite_segment.size > 0:
                result[i] = np.mean(finite_segment)
        return result

    @staticmethod
    def _compute_pointsource_fom_from_resolution_and_aeff(res_values, aeff_values, min_resolution=1e-12):
        """Compute pointsource FoM and propagated uncertainty.

        FoM is defined as sqrt(sum_i(A_i / (4*pi*r_i^2))).
        """
        res = np.asarray(res_values, dtype=np.float64)
        aeff = np.asarray(aeff_values, dtype=np.float64)
        min_resolution = float(min_resolution)

        valid_mask = np.isfinite(res) & np.isfinite(aeff) & (res > min_resolution) & (aeff >= 0.0)
        res = res[valid_mask]
        aeff = aeff[valid_mask]
        if res.size == 0:
            return np.nan, np.nan

        terms = aeff / (4.0 * np.pi * np.square(res))
        fom = float(np.sqrt(np.sum(terms)))
        if not np.isfinite(fom) or fom < 0.0:
            return np.nan, np.nan

        # First-order propagation for F = sqrt(S): sigma_F ≈ (1/(2F)) * sigma_S.
        # Here we estimate sigma_S via sqrt(sum(term_i^2)).
        fom_err = float((0.5 / fom) * np.sqrt(np.sum(np.square(terms))))
        if not np.isfinite(fom_err):
            fom_err = np.nan
        return fom, fom_err

    @staticmethod
    def _pad_frames_to_max_size(frames, background_value=255):
        """Pad frames to the maximum (H, W) using a white background.

        Matplotlib can produce slightly different pixel sizes between frames when
        saving with bbox_inches='tight' (e.g., due to colorbars, legends, or twinx axes).
        Padding keeps the final GIF size consistent while preserving each frame's
        original rendering.
        """
        if not frames:
            return frames

        valid = [f for f in frames if isinstance(f, np.ndarray) and f.ndim >= 2]
        if not valid:
            return frames

        target_h = int(max(f.shape[0] for f in valid))
        target_w = int(max(f.shape[1] for f in valid))

        padded_frames = []
        for frame in frames:
            if not isinstance(frame, np.ndarray) or frame.ndim < 2:
                padded_frames.append(frame)
                continue

            h, w = frame.shape[0], frame.shape[1]
            if h == target_h and w == target_w:
                padded_frames.append(frame)
                continue

            y0 = (target_h - h) // 2
            x0 = (target_w - w) // 2

            if frame.ndim == 2:
                canvas = np.full((target_h, target_w), background_value, dtype=frame.dtype)
                canvas[y0:y0 + h, x0:x0 + w] = frame
                padded_frames.append(canvas)
            else:
                channels = frame.shape[2]
                canvas = np.full((target_h, target_w, channels), background_value, dtype=frame.dtype)
                canvas[y0:y0 + h, x0:x0 + w, :] = frame
                padded_frames.append(canvas)

        return padded_frames
    
    def _standardize_axis_formatting(self, ax, max_ticks=5, label_precision=2, fontsize=8):
        """
        Standardize axis formatting for consistent GIF frame sizing.
        
        Parameters:
        -----------
        ax : matplotlib.axes.Axes
            The axis to format
        max_ticks : int
            Maximum number of ticks on each axis
        label_precision : int
            Number of decimal places for tick labels
        fontsize : int
            Font size for tick labels
        """
        def _ticks_are_integers(ticks, atol=1e-9):
            ticks = np.asarray(ticks, dtype=float)
            if ticks.size == 0:
                return False
            finite = np.isfinite(ticks)
            if not np.any(finite):
                return False
            ticks = ticks[finite]
            return np.allclose(ticks, np.round(ticks), atol=atol, rtol=0.0)

        if hasattr(ax, 'xaxis') and hasattr(ax, 'yaxis'):
            # Limit number of ticks to prevent overcrowding
            # ax.locator_params(axis='x', nbins=max_ticks)
            # ax.locator_params(axis='y', nbins=max_ticks)
            
            # Format tick labels to consistent precision only if not log scaled
            if ax.get_xscale() != 'log':
                xticks = ax.get_xticks()
                if _ticks_are_integers(xticks):
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=max_ticks, integer=True))
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{int(round(x))}'))
                else:
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=max_ticks))
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:.{label_precision}f}'))
            if ax.get_yscale() != 'log':
                yticks = ax.get_yticks()
                if _ticks_are_integers(yticks):
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=max_ticks, integer=True))
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, p: f'{int(round(y))}'))
                else:
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=max_ticks))
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, p: f'{y:.{label_precision}f}'))
            
            # Set consistent tick label size
            ax.tick_params(axis='both', which='major', labelsize=fontsize)
            
            # Ensure tick labels don't extend beyond plot area
            ax.tick_params(axis='x', rotation=0, pad=3)
            ax.tick_params(axis='y', rotation=0, pad=3)
    
    def _draw_slice_lines(self, ax, xy_np=None, **kwargs):
        """Overlay the N-fold slice (wedge) boundaries on an XY plot.

        Used by the string_xy family of plots. `n_folds` reaches here
        automatically via the geometry dict (the optimizer merges it into
        vis_kwargs), so the wedges appear whenever the geometry is N-fold
        symmetric -- e.g. NFoldString -- and nothing is drawn otherwise.

        Parameters
        ----------
        ax : matplotlib axes
            Axes to draw on. Its limits are restored afterwards so the long
            boundary lines never rescale the view.
        xy_np : np.ndarray or None
            String XY positions, used only as a fallback for the line length
            when the axes have no usable limits yet.

        Recognised kwargs: ``n_folds``, ``fold_angle``, ``fold_offset``,
        ``draw_slice_lines`` (default True), ``shade_slice`` (default False),
        ``slice_line_color`` (default 'grey').
        """
        n_folds = kwargs.get('n_folds', None)
        if n_folds is None or not kwargs.get('draw_slice_lines', True):
            return
        n_folds = int(n_folds)
        # n_folds == 1 is degenerate: the whole plane is a single fold.
        if n_folds <= 1:
            return

        fold_offset = float(kwargs.get('fold_offset', 0.0) or 0.0)
        fold_angle = kwargs.get('fold_angle', None)
        fold_angle = (2 * np.pi / n_folds) if fold_angle is None else float(fold_angle)

        # Extend the lines past the plot edge so the wedges stay visible no
        # matter how far out the strings wander.
        x_lim, y_lim = ax.get_xlim(), ax.get_ylim()
        line_len = max(abs(x_lim[0]), abs(x_lim[1]), abs(y_lim[0]), abs(y_lim[1])) * 1.5
        if not np.isfinite(line_len) or line_len <= 0:
            xy_np = np.asarray(xy_np) if xy_np is not None else None
            line_len = float(np.max(np.abs(xy_np))) * 1.5 if (xy_np is not None and xy_np.size) else 1.0

        slice_line_color = kwargs.get('slice_line_color', 'grey')
        for k in range(n_folds):
            ang = fold_offset + k * fold_angle
            ax.plot(
                [0, line_len * np.cos(ang)],
                [0, line_len * np.sin(ang)],
                color=slice_line_color,
                linestyle=':',
                linewidth=1.0,
                alpha=0.5,
                zorder=0,
            )

        # Optionally shade the first fold to show which wedge is the one
        # actually being parameterized.
        if kwargs.get('shade_slice', False):
            ax.add_patch(mpatches.Wedge(
                (0.0, 0.0),
                line_len,
                np.degrees(fold_offset),
                np.degrees(fold_offset + fold_angle),
                color=slice_line_color,
                alpha=0.08,
                zorder=0,
            ))

        # Restore limits -- the long lines/wedge would otherwise rescale the
        # axes and shrink the strings.
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)

    def _draw_rov_safe_space(self, ax, rov_penalty=None, position='bottom_left', scale_factor=1, zoom_range=None, half_domain=None):
        """
        Draw ROV safe space shape on the given axes.

        Parameters:
        -----------
        ax : matplotlib.axes.Axes
            The axis to draw on
        rov_penalty : ROVPenalty object or None
            ROV penalty object to get dimensions from
        position : str
            Where to place the ROV shape ('bottom_left', 'bottom_right', etc.)
        scale_factor : float
            Scale factor for the ROV shape relative to plot domain
        half_domain : float or None
            Half-width of the domain actually plotted on `ax` (e.g. an auto-expanded
            domain when strings lie outside the nominal one). Falls back to
            `self.half_domain` if not provided. Ignored if `zoom_range` is given.
        """
        if rov_penalty is None:
            return

        # Get ROV dimensions
        # rov_rec_width = rov_penalty.rov_rec_width
        rov_rec_width = rov_penalty.rov_rec_width
        rov_height = rov_penalty.rov_height
        rov_tri_length = rov_penalty.rov_tri_length
        if zoom_range is not None:
            ax_lims = zoom_range*2
        else:
            ax_lims = (half_domain * 2) if half_domain is not None else self.domain_size
        
        # Scale dimensions to fit in corner of plot
        scale = scale_factor #* self.domain_size
        rec_width = rov_rec_width * scale
        rec_height = rov_height * scale
        tri_length = rov_tri_length * scale
        
        # Position in bottom left corner
        if position == 'bottom_left':
            x_offset = -ax_lims/2 + 0.05 * ax_lims
            y_offset = -ax_lims/2 + 0.05 * ax_lims
        elif position == 'bottom_right':
            x_offset = ax_lims/2 - (rec_width + tri_length) - 0.05 * ax_lims
            y_offset = -ax_lims/2 + 0.05 * ax_lims
        else:  # default to bottom_left
            x_offset = -ax_lims/2 + 0.05 * ax_lims
            y_offset = -ax_lims/2 + 0.05 * ax_lims

        # Intended shape (to match ROVPenalty): triangle nose first, then rectangle.
        # Triangle from x_offset .. x_offset+tri_length widening to full height,
        # followed by rectangle of constant height.

        # Draw triangular part (nose)
        tri_x = [x_offset, x_offset + tri_length, x_offset + tri_length, x_offset]
        tri_y = [y_offset, y_offset - rec_height/2, y_offset + rec_height/2, y_offset]
        ax.plot(tri_x, tri_y, 'r-', linewidth=2, alpha=0.7, label='ROV Safe Space')

        # Draw rectangular part (corridor)
        rect_x = [x_offset + tri_length, x_offset + tri_length + rec_width, x_offset + tri_length + rec_width, x_offset + tri_length, x_offset + tri_length]
        rect_y = [y_offset - rec_height/2, y_offset - rec_height/2, y_offset + rec_height/2, y_offset + rec_height/2, y_offset - rec_height/2]
        ax.plot(rect_x, rect_y, 'r-', linewidth=2, alpha=0.7)

        # Fill the combined shape
        fill_x = [x_offset, x_offset + tri_length, x_offset + tri_length + rec_width, x_offset + tri_length + rec_width, x_offset + tri_length]
        fill_y = [y_offset, y_offset - rec_height/2, y_offset - rec_height/2, y_offset + rec_height/2, y_offset + rec_height/2]
        ax.fill(fill_x, fill_y, 'red', alpha=0.2)

        # Add "ROV" text inside the rectangular part of the safe space.
        # Compute a fontsize that fits the rectangle *in display pixels*, so it
        # stays consistent under different axis limits/zoom levels.
        text_x = x_offset + tri_length + rec_width / 2  # Center of rectangle
        text_y = y_offset  # Center vertically

        text_artist = ax.text(
            text_x,
            text_y,
            'ROV',
            fontsize=10.0,
            fontweight='bold',
            ha='center',
            va='center',
            color='darkred',
            alpha=0.8,
        )

        # Fit fontsize to the rectangle bounds. This requires a renderer.
        try:
            fig = ax.figure
            if fig is not None and fig.canvas is not None:
                # Ensure a renderer exists.
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()

                rect_x0 = x_offset + tri_length
                rect_x1 = rect_x0 + rec_width
                rect_y0 = y_offset - rec_height / 2
                rect_y1 = y_offset + rec_height / 2

                (x0_px, y0_px), (x1_px, y1_px) = ax.transData.transform(
                    np.array([[rect_x0, rect_y0], [rect_x1, rect_y1]], dtype=float)
                )
                rect_w_px = float(abs(x1_px - x0_px))
                rect_h_px = float(abs(y1_px - y0_px))

                bbox = text_artist.get_window_extent(renderer=renderer)
                text_w_px = float(bbox.width)
                text_h_px = float(bbox.height)

                if rect_w_px > 0 and rect_h_px > 0 and text_w_px > 0 and text_h_px > 0:
                    # Scale linearly with fontsize; keep a small margin.
                    margin = 0.90
                    scale = margin * min(rect_w_px / text_w_px, rect_h_px / text_h_px)
                    new_fontsize = float(np.clip(10.0 * scale, 1.0, 72.0))
                    if np.isfinite(new_fontsize) and new_fontsize > 0:
                        text_artist.set_fontsize(new_fontsize)
        except Exception:
            # Best-effort sizing; keep default fontsize on failure.
            pass

    def _rov_safe_space_vertices_at_string(self, origin_xy, angle_rad, rov_penalty=None):
        """Compute the world-space vertices of a string's ROV safe-space corridor.

        The geometry matches `ROVPenalty`.
        Note: the angle convention is the one used in `ROVPenalty`'s rotation
        (local->world is a rotation by `-angle_rad`).

        Returns
        -------
        np.ndarray of shape (5, 2), or None if inputs are invalid.
        """
        if rov_penalty is None or origin_xy is None or angle_rad is None:
            return None

        try:
            x0 = float(origin_xy[0])
            y0 = float(origin_xy[1])
            a = float(angle_rad)
        except Exception:
            return None

        L_rect = float(rov_penalty.rov_rec_width)
        W_rect = float(rov_penalty.rov_height)
        L_tri = float(rov_penalty.rov_tri_length)
        half_height = W_rect / 2.0

        # Local polygon (x forward, y sideways): triangle nose then rectangle.
        poly_local = np.array(
            [
                [0.0, 0.0],
                [L_tri, -half_height],
                [L_tri + L_rect, -half_height],
                [L_tri + L_rect, half_height],
                [L_tri, half_height],
            ],
            dtype=float,
        )

        # Transform local -> world. (Inverse of the rotation used in ROVPenalty.)
        c = float(np.cos(a))
        s = float(np.sin(a))
        rot = np.array([[c, s], [-s, c]], dtype=float)
        poly_world = poly_local @ rot.T
        poly_world[:, 0] += x0
        poly_world[:, 1] += y0

        return poly_world

    def _draw_rov_safe_space_at_string(
        self,
        ax,
        origin_xy,
        angle_rad,
        rov_penalty=None,
        *,
        alpha=0.12,
        line_alpha=0.55,
        linewidth=1.5,
        zorder=2,
    ):
        """Draw a rotated ROV safe-space corridor anchored at a string.

        The geometry matches `ROVPenalty`.
        Note: the angle convention is the one used in `ROVPenalty`'s rotation
        (local->world is a rotation by `-angle_rad`).
        """
        poly_world = self._rov_safe_space_vertices_at_string(origin_xy, angle_rad, rov_penalty)
        if poly_world is None:
            return

        poly_world_closed = np.vstack([poly_world, poly_world[0]])
        ax.plot(
            poly_world_closed[:, 0],
            poly_world_closed[:, 1],
            color='red',
            linewidth=linewidth,
            alpha=float(np.clip(line_alpha, 0.0, 1.0)),
            zorder=zorder,
        )
        ax.fill(
            poly_world[:, 0],
            poly_world[:, 1],
            color='red',
            alpha=float(np.clip(alpha, 0.0, 1.0)),
            zorder=zorder,
        )

    @staticmethod
    def _rov_space_color_for_index(idx):
        """Deterministic rainbow color for a given (global) string index.

        Picks a pseudo-random point on the `rainbow` colormap seeded by the string
        index, so the same string always gets the same color across iterations while
        different strings get well-scattered colors.
        """
        rng = np.random.default_rng(int(idx))
        return plt.cm.rainbow(float(rng.random()))

    # Offset added to a CJB's index when picking its per-space color, so CJB
    # corridors never share a color key with a string's.
    _CJB_COLOR_INDEX_OFFSET = 1_000_003

    @staticmethod
    def _to_numpy_or_none(value):
        """Detach/convert a tensor or array-like to a numpy array (None passes through)."""
        if value is None:
            return None
        if torch.is_tensor(value):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    @classmethod
    def _get_cjb_plot_data(cls, kwargs):
        """`(cjb_xy, cjb_probs)` as numpy, or `(None, None)`. `cjb_weights` are already probabilities."""
        cjb_xy_np = cls._to_numpy_or_none(kwargs.get('cjb_xy', None))
        if cjb_xy_np is None or cjb_xy_np.size == 0:
            return None, None
        cjb_xy_np = cjb_xy_np.reshape(-1, 2).astype(float)
        cjb_probs_np = cls._to_numpy_or_none(kwargs.get('cjb_weights', None))
        if cjb_probs_np is not None:
            cjb_probs_np = cjb_probs_np.reshape(-1).astype(float)
        else:
            cjb_probs_np = np.ones(cjb_xy_np.shape[0], dtype=float)
        return cjb_xy_np, cjb_probs_np

    def _cjbs_shown(self, plot_type, kwargs):
        """Whether CJBs (if present) are drawn in this plot type."""
        if plot_type == self.PLOT_STRING_XY_CJB_PENALTY:
            return True
        if not kwargs.get('show_cjbs', True):
            return False
        if plot_type == self.PLOT_STRING_XY:
            return bool(kwargs.get('string_xy_show_cjbs', False))
        return plot_type in (self.PLOT_STRING_XY_ROV_PENALTY, self.PLOT_STRING_XY_LOCAL_STRING_REPULSION)

    @classmethod
    def _cjb_connection_probs(cls, kwargs, n_strings, n_cjbs):
        """(n_strings, n_cjbs) connection weights, or None.

        Uses the geometry's `assignment_weights` (sigmoid or softmax already applied),
        else sigmoid(`assignment_logits`) for older geom_dicts.
        """
        weights = cls._to_numpy_or_none(kwargs.get('assignment_weights', None))
        if weights is not None and weights.shape == (n_strings, n_cjbs):
            return weights.astype(float)
        logits = cls._to_numpy_or_none(kwargs.get('assignment_logits', None))
        if logits is None or logits.shape != (n_strings, n_cjbs):
            return None
        return 1.0 / (1.0 + np.exp(-logits.astype(float)))

    def _draw_cjbs(self, ax, kwargs, xy_np, cjb_xy_np, cjb_probs_np, marker_size,
                   values=None, cmap=None, norm=None, color='lightgray'):
        """Draw string-CJB connections, CJB squares and the strings/CJBs legend."""
        from matplotlib.collections import LineCollection
        from matplotlib.colors import to_rgba
        from matplotlib.lines import Line2D

        drew_connections = False
        if kwargs.get('show_cjb_connections', True):
            conn = self._cjb_connection_probs(kwargs, len(xy_np), len(cjb_xy_np))
            if conn is not None:
                i_idx, j_idx = np.nonzero(conn >= float(kwargs.get('cjb_connection_min_alpha', 0.01)))
                if i_idx.size > 0:
                    segments = np.stack([xy_np[i_idx], cjb_xy_np[j_idx]], axis=1)  # (n_seg, 2, 2)
                    rgba = np.tile(to_rgba(kwargs.get('cjb_connection_color', 'black')), (i_idx.size, 1))
                    rgba[:, 3] = np.clip(conn[i_idx, j_idx], 0.0, 1.0)
                    ax.add_collection(LineCollection(segments, colors=rgba, linewidths=0.7, zorder=0.9))
                    drew_connections = True

        scatter_kwargs = dict(s=1.5 * marker_size, marker='s', alpha=np.clip(cjb_probs_np, 0.05, 1.0),
                              edgecolors='black', linewidths=0.4, zorder=3)
        if values is not None:
            sc = ax.scatter(cjb_xy_np[:, 0], cjb_xy_np[:, 1], c=values, cmap=cmap, norm=norm, **scatter_kwargs)
        else:
            sc = ax.scatter(cjb_xy_np[:, 0], cjb_xy_np[:, 1], c=color, **scatter_kwargs)

        handles = [
            Line2D([], [], marker='o', linestyle='None', markerfacecolor='lightgray',
                   markeredgecolor='black', markersize=6, label='Strings'),
            Line2D([], [], marker='s', linestyle='None', markerfacecolor='lightgray',
                   markeredgecolor='black', markersize=7, label='CJBs'),
        ]
        if drew_connections:
            handles.append(Line2D([], [], color=kwargs.get('cjb_connection_color', 'black'),
                                  linewidth=0.7, label='Connections'))
        ax.legend(handles=handles, loc='upper right', fontsize=8, framealpha=0.8)
        return sc

    @staticmethod
    def _weighted_mean_nn_distance(string_xy, string_weights=None, num_neighbours=5, nn_tau=None):
        """Weighted average of each string's mean distance to its 5 nearest neighbours.

        All strings are included; the contribution of each string (and each of its
        neighbours) is weighted by string_weights, matching the soft neighbour-
        weighting used by ROVPenalty. `string_weights` is expected to already be in
        [0, 1] (i.e. sigmoid(raw_weights)) - the same convention `_create_plot` uses
        everywhere else (it sigmoids `kwargs['string_weights']` once, up front) - so
        this does NOT re-apply sigmoid internally; pass raw (pre-sigmoid) logits only
        if you also apply sigmoid() yourself before calling this. The "5 nearest" is
        a soft selection via softmax over -distance (like
        ROVPenalty._compute_away_theta), so the metric varies smoothly:

            w_ij   = w_j * softmax_j(-dist_ij / tau)     (over j != i)
            d_i    = sum_j w_ij * dist_ij / sum_j w_ij
            metric = sum_i w_i * d_i / sum_i w_i

        tau defaults to 0.5 * (median k-th nearest distance) so it is robust to the
        absolute coordinate units.

        Returns
        -------
        float, or None if there are fewer than 2 strings.
        """
        xy = np.asarray(string_xy, dtype=float)
        if xy.ndim != 2 or xy.shape[0] < 2:
            return None
        n = xy.shape[0]
        k = int(max(1, min(int(num_neighbours), n - 1)))

        # Pairwise distances, excluding self (diagonal -> +inf so it is never a NN).
        diff = xy[:, None, :] - xy[None, :, :]  # (n, n, 2)
        dist = np.sqrt((diff ** 2).sum(axis=-1) + 1e-12)  # (n, n)
        np.fill_diagonal(dist, np.inf)

        # Off-diagonal distances per row -> (n, n-1).
        off = ~np.eye(n, dtype=bool)
        dist_off = dist[off].reshape(n, n - 1)

        # Scale-aware softmax temperature from the median k-th nearest distance.
        kth = np.sort(dist_off, axis=1)[:, k - 1]  # (n,)
        dist_scale = max(float(np.median(kth)), 1e-12)
        tau_mult = 0.5 if nn_tau is None else float(nn_tau)
        tau = max(tau_mult * dist_scale, 1e-12)

        # Softmax over -distance -> soft top-k emphasis on the nearest strings.
        z = -dist_off / tau
        z -= z.max(axis=1, keepdims=True)  # numerical stability
        soft = np.exp(z)  # (n, n-1)

        # Neighbour weights (per column j, excluding self). Already in [0, 1] - see
        # the docstring note on why this does not apply sigmoid() itself.
        if string_weights is not None:
            probs = np.asarray(string_weights, dtype=float).reshape(-1)
            probs_off = np.broadcast_to(probs[None, :], (n, n))[off].reshape(n, n - 1)
            own_probs = probs
        else:
            probs_off = np.ones((n, n - 1), dtype=float)
            own_probs = np.ones(n, dtype=float)

        w = soft * probs_off  # (n, n-1)
        w_sum = w.sum(axis=1)
        valid = w_sum > 1e-12
        d_per_string = np.zeros(n, dtype=float)
        d_per_string[valid] = (w[valid] * dist_off[valid]).sum(axis=1) / w_sum[valid]

        own_sum = own_probs[valid].sum()
        if own_sum <= 1e-12:
            return None
        metric = float((own_probs[valid] * d_per_string[valid]).sum() / own_sum)
        return metric

    @staticmethod
    def _mean_min_nn_distance(string_xy, string_weights=None, min_tau=None):
        """Weighted average, across strings, of each string's own (soft) nearest-
        neighbour distance.

        For each string i, its nearest-neighbour distance is computed as a softmin
        over distances to all other strings j (a smooth version of the per-string
        1-NN distance, avoiding a hard-argmin discontinuity):

            min_i  = -tau * log( sum_j exp(-dist_ij / tau) )     (j != i)
            metric = sum_i w_i * min_i / sum_i w_i

      

        Returns
        -------
        float, or None if there are fewer than 2 strings.
        """
        xy = np.asarray(string_xy, dtype=float)
        if xy.ndim != 2 or xy.shape[0] < 2:
            return None
        n = xy.shape[0]

        diff = xy[:, None, :] - xy[None, :, :]  # (n, n, 2)
        dist = np.sqrt((diff ** 2).sum(axis=-1) + 1e-12)  # (n, n)
        np.fill_diagonal(dist, np.inf)

        off = ~np.eye(n, dtype=bool)
        dist_off = dist[off].reshape(n, n - 1)  # (n, n-1)

        # Scale-aware temperature: 0.05 * median 1-NN (hard) distance -- deliberately
        # much sharper than _weighted_mean_nn_distance's 0.5x default (see docstring).
        nn_1 = dist_off.min(axis=1)  # (n,)
        dist_scale = max(float(np.median(nn_1)), 1e-12)
        tau_mult = 0.05 if min_tau is None else float(min_tau)
        tau = max(tau_mult * dist_scale, 1e-12)

        # Per-string softmin over its distances to all other strings.
        z = -dist_off / tau
        z_max = z.max(axis=1, keepdims=True)
        logsumexp = z_max.squeeze(1) + np.log(np.exp(z - z_max).sum(axis=1))
        min_per_string = -tau * logsumexp  # (n,)

        if string_weights is not None:
            probs = np.asarray(string_weights, dtype=float).reshape(-1)
        else:
            probs = np.ones(n, dtype=float)

        probs_sum = probs.sum()
        if probs_sum <= 1e-12:
            return None
        metric = float((probs * min_per_string).sum() / probs_sum)
        return metric

    @staticmethod
    def _tile_rov_safe_spaces_across_folds(origins_xy, angles_rad, string_indices, kwargs):
        """Repeat one fold's ROV safe-space corridors across every other fold.

       

        Parameters
        ----------
        origins_xy, angles_rad, string_indices : array-like
            The already-selected (e.g. active-only) global strings' corridor inputs,
            as built by the caller (same shapes/order as each other).
        kwargs : dict
            The plot's kwargs, used to read `fold_indices`, `n_folds`, `fold_angle`,
            `fold_offset`.

        Returns
        -------
        tuple(np.ndarray, np.ndarray, np.ndarray)
            Expanded `(origins_xy, angles_rad, string_indices)` covering all folds, or
            the inputs unchanged (as arrays) if fold info isn't available or there's
            only one fold.
        """
        origins_xy = np.asarray(origins_xy, dtype=float)
        angles_rad = np.asarray(angles_rad, dtype=float)
        string_indices = np.asarray(string_indices)

        fold_indices = kwargs.get('fold_indices', None)
        n_folds = kwargs.get('n_folds', None)
        if fold_indices is None or n_folds is None or origins_xy.shape[0] == 0:
            return origins_xy, angles_rad, string_indices
        n_folds = int(n_folds)
        if n_folds <= 1:
            return origins_xy, angles_rad, string_indices

        if torch.is_tensor(fold_indices):
            fold_indices_np = fold_indices.detach().cpu().numpy()
        else:
            fold_indices_np = np.asarray(fold_indices)
        if fold_indices_np.shape[0] < int(np.max(string_indices)) + 1:
            # fold_indices doesn't cover the given string indices - can't restrict.
            return origins_xy, angles_rad, string_indices

        # Keep only fold 0's strings among the ones the caller already selected.
        fold0_mask = fold_indices_np[string_indices] == 0
        if not np.any(fold0_mask):
            return origins_xy, angles_rad, string_indices

        fold0_origins = origins_xy[fold0_mask]
        fold0_angles = angles_rad[fold0_mask]
        fold0_indices = string_indices[fold0_mask]

        fold_angle = kwargs.get('fold_angle', None)
        fold_angle = (2.0 * np.pi / n_folds) if fold_angle is None else float(fold_angle)

        tiled_origins = []
        tiled_angles = []
        tiled_indices = []
        for k in range(n_folds):
            rot = k * fold_angle
            c, s = np.cos(rot), np.sin(rot)
    
            rot_mat = np.array([[c, -s], [s, c]])
            tiled_origins.append(fold0_origins @ rot_mat.T)
       
            tiled_angles.append(fold0_angles - rot)
            tiled_indices.append(fold0_indices)

        return (
            np.concatenate(tiled_origins, axis=0),
            np.concatenate(tiled_angles, axis=0),
            np.concatenate(tiled_indices, axis=0),
        )

    def _draw_rov_safe_space_union(
        self,
        ax,
        origins_xy,
        angles_rad,
        rov_penalty=None,
        *,
        alpha=0.18,
        line_alpha=0,
        linewidth=1.8,
        zorder=2,
        color='purple',
        label='Unioned ROV Safe Space',
        per_space_colors=False,
        string_indices=None,
    ):
        """Draw the unioned shape of multiple strings' ROV safe-space corridors.

        Parameters
        ----------
        origins_xy : array-like of shape (N, 2)
            String XY positions to anchor each safe-space corridor at.
        angles_rad : array-like of shape (N,)
            Orientation (radians) for each string's corridor, e.g. the
            least-blocked angle for that string.
        rov_penalty : ROVPenalty object or None
            Used to get corridor dimensions.
        per_space_colors : bool
            If True, fill each string's individual corridor in its own color
            (semi-transparent, so overlaps blend) instead of drawing a single
            merged union shape. No union outline is drawn in this mode. Colors are
            keyed on `string_indices` so they stay consistent across iterations.
        string_indices : array-like of shape (N,) or None
            Global string index for each corridor, used to pick a stable per-space
            color when `per_space_colors` is True. Falls back to positional index.

        Requires the optional `shapely` package. No-ops (with a message drawn
        on the axes) if it is not installed.
        """
        if rov_penalty is None or origins_xy is None or angles_rad is None:
            return

        # Per-space colored fills: draw each corridor individually, no union geometry.
        if per_space_colors:
            for pos, (origin_xy, angle_rad) in enumerate(zip(origins_xy, angles_rad)):
                verts = self._rov_safe_space_vertices_at_string(origin_xy, angle_rad, rov_penalty)
                if verts is None:
                    continue
                key = int(string_indices[pos]) if string_indices is not None else pos
                space_color = self._rov_space_color_for_index(key)
                verts_closed = np.vstack([verts, verts[0]])
                ax.fill(
                    verts_closed[:, 0],
                    verts_closed[:, 1],
                    color=space_color,
                    alpha=float(np.clip(alpha, 0.0, 1.0)),
                    zorder=zorder,
                )
                if line_alpha > 0:
                    ax.plot(
                        verts_closed[:, 0],
                        verts_closed[:, 1],
                        color=space_color,
                        linewidth=linewidth,
                        alpha=float(np.clip(line_alpha, 0.0, 1.0)),
                        zorder=zorder,
                    )
            return

        if not SHAPELY_AVAILABLE:
            ax.text(
                0.5, 0.02,
                "shapely not installed: cannot draw unioned ROV safe space",
                ha='center', va='bottom', transform=ax.transAxes,
                fontsize=8, color='red',
            )
            return

        polygons = []
        for origin_xy, angle_rad in zip(origins_xy, angles_rad):
            verts = self._rov_safe_space_vertices_at_string(origin_xy, angle_rad, rov_penalty)
            if verts is None:
                continue
            poly = ShapelyPolygon(verts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_empty:
                polygons.append(poly)

        if not polygons:
            return

        union_shape = unary_union(polygons)
        geoms = list(union_shape.geoms) if hasattr(union_shape, 'geoms') else [union_shape]

        first = True
        for geom in geoms:
            if geom.is_empty:
                continue
            exterior_coords = np.asarray(geom.exterior.coords)
            ax.fill(
                exterior_coords[:, 0],
                exterior_coords[:, 1],
                color=color,
                alpha=float(np.clip(alpha, 0.0, 1.0)),
                zorder=zorder,
                label=label if first else None,
            )
            ax.plot(
                exterior_coords[:, 0],
                exterior_coords[:, 1],
                color=color,
                linewidth=linewidth,
                alpha=float(np.clip(line_alpha, 0.0, 1.0)),
                zorder=zorder,
            )
            for interior in geom.interiors:
                interior_coords = np.asarray(interior.coords)
                ax.plot(
                    interior_coords[:, 0],
                    interior_coords[:, 1],
                    color=color,
                    linewidth=linewidth,
                    alpha=float(np.clip(line_alpha, 0.0, 1.0)),
                    zorder=zorder,
                )
            first = False

    def _safe_griddata_interpolation(self, points_xy, values, grid_points, resolution, method='linear', fill_value=None):
        """
        Safely perform griddata interpolation with proper error handling.
        
        Parameters:
        -----------
        points_xy : array-like
            2D array of point coordinates (N, 2)
        values : array-like
            Values at each point (N,)
        grid_points : array-like
            Grid points for interpolation (M, 2)
        resolution : int
            Grid resolution for reshaping
        method : str
            Interpolation method ('linear', 'nearest', 'cubic')
        fill_value : float or None
            Value to use for points outside the convex hull
            
        Returns:
        --------
        tuple : (success, grid_values, error_message)
            success : bool - whether interpolation succeeded
            grid_values : ndarray or None - interpolated values reshaped to (resolution, resolution)
            error_message : str or None - error message if failed
        """
        # Safely handle torch tensor inputs by cloning and detaching them
        points_xy = self._safe_tensor_convert(points_xy, allow_none=False)
        values = self._safe_tensor_convert(values, allow_none=False)  
        grid_points = self._safe_tensor_convert(grid_points, allow_none=False)
        
        # Convert tensors to numpy if needed (already cloned/detached/CPU by _safe_tensor_convert)
        if torch.is_tensor(points_xy):
            points_xy = points_xy.numpy()
        if torch.is_tensor(values):
            values = values.numpy()
        if torch.is_tensor(grid_points):
            grid_points = grid_points.numpy()
        
        # Handle finite values
        finite_mask = np.isfinite(values)
        num_finite = np.sum(finite_mask)
        
        if num_finite < 3:
            return False, None, f"Too few finite values ({num_finite}) for triangulation (need ≥3)"
        
        # Extract finite data
        finite_points = points_xy[finite_mask]
        finite_values = values[finite_mask]
        
        # Set fill value if not provided
        if fill_value is None:
            fill_value = np.min(finite_values)
        
        try:
            # Perform interpolation
            interpolated = griddata(
                finite_points, 
                finite_values, 
                grid_points,
                method=method, 
                fill_value=fill_value
            )
            
            # Reshape to grid
            grid_values = interpolated.reshape(resolution, resolution)
            
            return True, grid_values, None
            
        except Exception as e:
            return False, None, str(e)
    
    def visualize_progress(self, 
                          iteration: int = None, 
                          points: torch.Tensor=None,
                          points_3d: torch.Tensor=None,
                          loss_history: List[float]=None, 
                          string_indices: Optional[List[int]] = None, 
                          points_per_string_list: Optional[List[int]] = None, 
                          string_xy: Optional[torch.Tensor] = None,
                          slice_res: int = 50, 
                          multi_slice: bool = False, 
                          loss_type: str = 'rbf',
                          plot_types: Optional[List[str]] = None,
                          make_gif: bool = False, # New parameter for GIF creation
                          gif_plot_selection: Optional[List[str]] = None, # New: specific plots for GIF
                          gif_filename: str = "optimization_progress.gif", # New: GIF filename
                          gif_fps: int = 2, # New: GIF frames per second
                          save_individual_images: bool = True, # New: Save images to disk instead of memory
                          compile_gif_on_iteration: bool = False, # New: Whether to compile GIF on each iteration
                          gif_fixed_figsize: Optional[tuple] = None, # New: Fixed figure size for consistent GIFs
                          gif_fixed_rows: int = 4, # New: Fixed number of rows for consistent layout
                          gif_standardize_ticks: bool = True, # New: Whether to standardize tick formatting
                          geometry_type: Optional[str] = None, # ADDED geometry_type
                          **kwargs) -> None:
        """
        Visualize optimization progress with customizable plot selection and optional GIF generation.
        
        Parameters:
        -----------
        iteration : int
            Current iteration number.
        points_3d : torch.Tensor
            3D points to visualize (shape: n_points x 3).
        loss_history : list
            History of loss values.
        string_indices : list or None
            String index for each point.
        points_per_string_list : list or None
            Number of points on each string.
        string_xy : torch.Tensor or None
            XY positions of strings.
        slice_res : int
            Resolution for visualization slices.
        multi_slice : bool
            Whether to use multiple slices for visualization.
        loss_type : str
            Type of loss function used ('rbf', 'snr', 'surrogate', or 'llr').
        plot_types : list of str or None
            List of plot types to display. If None, displays default plots for the loss type.
            Available plot types:
            - 'loss': Loss history
            - 'snr_history': SNR history over iterations
            - '3d_points': 3D visualization of points
            - 'string_xy': XY positions of strings with points per string
            - 'z_distribution': Distribution of z values
            - 'xy_projection': XY projection of points colored by Z
            - 'signal_contour': Contour plot of signal function
            - 'background_contour': Contour plot of background function
            - 'parameter_1d': 1D parameter vs SNR plot
            - 'parameter_2d': 2D parameter space contour plot
            - 'string_distribution': String distribution bar plot
            - 'true_function': True function contour
            - 'interp_function': Interpolated function contour
            - 'error_function': Error function contour
            - 'surrogate_function': Surrogate function contour
            - 'string_weights_scatter': String weights scatter plot with variable alpha
            - 'llr_contour': Combined LLR contour plot based on per-string values
            - 'signal_llr_contour': Signal-only LLR contour plot
            - 'background_llr_contour': Background-only LLR contour plot
            - 'signal_llr_contour_points': Signal-only LLR contour plot based on per-point values
            - 'background_llr_contour_points': Background-only LLR contour plot based on per-point values
            - 'llr_histogram': LLR density histogram comparing signal and background distributions
            - 'llr_histogram_points': LLR density histogram comparing signal and background distributions per point
            - 'snr_contour': SNR contour plot based on per-string values
            - 'string_xy_local_string_repulsion_penalty': String XY scatter colored by per-string local string repulsion penalty
            - 'string_xy_cjb_penalty': Strings colored by StringConnectionPenalty and CJBs (squares) by
              CJBCapacityPenalty (gray when that loss is absent), with string-CJB connections.
            - 'cost_history': CostLoss total / cable / CJB / connection cost per visualized iteration.
            - 'string_history': Traced path of each string's XY position across every recorded
              iteration, from its start-of-optimization position (red) to its current/final
              position (green)
            - 'signal_light_yield_contour': Signal light yield contour plot based on per-string values
            - 'signal_light_yield_contour_points': Signal light yield contour plot based on per-point values
            - 'fisher_info_logdet': Log determinant of Fisher Information matrix contour plot
            - 'angular_resolution': Angular resolution from Fisher Information using Cramér-Rao bound
            - 'energy_resolution': Energy resolution history, aggregated per iteration from
              'energy_resolution_per_event' with resolution_stat (fallback: the
              energy_resolution_loss history). Units follow 'energy_resolution_units'
              ('log10', shown as sigma_E / E), else use_relative_energy. 'resolution_logy_energy'
              for a log y axis.
            - 'energy_resolution_hist': Histogram of the current 'energy_resolution_per_event',
              in the same units as 'energy_resolution', on log-spaced bins. Optional kwargs:
              'energy_resolution_hist_bins' (default 50), 'energy_resolution_hist_threshold'
              (draws a vertical line, e.g. at the analysis selection threshold).
            - 'pointsource_fom': Pointsource FoM history from unweighted loss dictionary
            - 'flux_variance_history': Combined variance/error of the signal flux parameters
              from `AnalysisLoss` over iterations, read from `uw_loss_dict['fisher_analysis_loss']`
              (the A-optimality value, i.e. sum of marginal 1-sigma errors). Optional kwargs:
              'flux_param_variance_history' ({param: [variance, ...]}) to overlay per-parameter
              curves from the loss's 'flux_param_variances'; 'flux_param_names' to label the
              combined curve; 'flux_variance_as_sigma' (default True) to plot sum-of-sigmas
              rather than its square.
            - 'flux_likelihood_scan': Asimov -2 Delta ln L parabola of one flux parameter from the
              analysis Fisher matrix ('analysis_fisher_matrix', 'analysis_param_names', centred on
              'analysis_param_values'). Solid: profiled over the other parameters (Schur complement,
              (Delta theta)^2 / (F^-1)_ii); dashed: the others fixed (F_ii (Delta theta)^2). Optional
              kwargs: 'likelihood_scan_param' (default: first of 'flux_param_names'; a list gives one
              panel per parameter, as does 'flux_likelihood_scan:<param>' in plot_types),
              'likelihood_scan_nsigma' (default 3), 'likelihood_scan_conditional' (default True).
            - 'angular_resolution_vs_zenith': Binned angular resolution vs zenith
            - 'angular_resolution_vs_energy': Binned angular resolution vs energy
            - 'energy_resolution_vs_energy': Binned energy resolution vs energy
            - 'effective_area_vs_energy': Binned (mean/median) effective area vs energy, from
              'effective_area_per_event' and event params (same source as
              'pointsource_fom_vs_energy'). Supports 'resolution_stat' ('mean' or 'median';
              'fom' is not applicable here), 'show_resolution_ci' /
              'resolution_ci_percentiles' / 'resolution_ci_level', 'energy_range',
              'n_energy_bins', and 'effective_area_logy' for a log-scale y-axis (independent
              of the other vs-plots' log-y toggles - see 'effective_area_logy' below).
            - 'loss_components': Individual loss components and total loss from loss dictionary.
              Pass 'moving_average_losses' (list of loss names) to draw those components'
              raw series faded with a moving average (window 'moving_average_window',
              default 10) overlaid at full opacity; 'Total Loss' sums the moving-average
              values for those losses (and raw values for the rest).
            - 'uw_loss_components': Individual unweighted loss components and total unweighted loss.
              Also supports 'moving_average_losses' / 'moving_average_window' as above.
            - 'alm_mu': ALM penalty parameters (mu) history for each constraint
            - 'alm_lambda': ALM Lagrange multipliers (lambda) history for each constraint
            - 'detector_efficiency_history': Mean detector efficiency over optimization iterations
              (from 'detector_efficiencies' in kwargs, as returned by EffectiveAreaLoss/FoMLoss)
            - 'effective_area_history': Mean effective area over optimization iterations
              (from 'effective_area_per_event' or 'effective_area_matrix' in kwargs, as returned
              by EffectiveAreaLoss/FoMLoss)
            - 'nn_distance_history': History of two distance series, computed from the current
              'string_xy' each iteration and plotted together: (1) the (weight-weighted) average
              per-string mean distance to its 5 nearest neighbours, and (2) the (weight-weighted)
              average, across strings, of each string's own (soft) nearest-neighbour distance --
          
        make_gif : bool
            Whether to generate and save a GIF of the progress.
        gif_plot_selection : list of str or None
            List of plot types to display in each GIF frame. If None, uses a default set.
            Uses the same plot type strings as 'plot_types'.
        gif_filename : str
            Filename for the generated GIF.
        gif_fps : int
            Frames per second for the generated GIF.
        save_individual_images : bool
            If True, save individual images to disk instead of storing frames in memory.
            This is more memory efficient and allows for better GIF management.
        compile_gif_on_iteration : bool
            If True, compile/update the GIF on each iteration. If False, only save images
            and require manual compilation via finalize_gif().
        gif_fixed_figsize : tuple or None
            Fixed figure size (width, height) for GIF frames to ensure consistent sizing.
            If None, defaults to (15, 12) for consistent 3x4 layout regardless of plot count.
        gif_fixed_rows : int
            Fixed number of rows for GIF layout to ensure consistent sizing.
            Defaults to 4 rows for a 3x4 grid layout.
        gif_standardize_ticks : bool
            Whether to standardize tick formatting across all plots for consistent sizing.
            Helps prevent layout shifts due to varying tick label lengths.
        geometry_type : str, optional
            The type of geometry being used.
        kwargs : dict
            Additional keyword arguments for specific loss types.
            For surrogate visualization:
            - surrogate_funcs: List of surrogate functions
            - surrogate_model: The surrogate model instance
            - compute_rbf_interpolant: Function to compute RBF interpolant
            For signal/background contour plots:
            - signal_funcs: List of signal functions (old format)
            - background_funcs: List of background functions (old format)
            - signal_surrogate_func: Surrogate function for signal (e.g., light_yield_surrogate method)
            - signal_event_params: Event parameters dict for signal surrogate function
            - background_surrogate_func: Surrogate function for background
            - background_event_params: Event parameters dict for background surrogate function
            - rov_penalty / rov_penalty_func: ROVPenalty object used by `string_xy_rov_penalty`
            - rov_draw_safe_space_on_violations: bool, optional. If True, the `string_xy_rov_penalty` plot will
                draw a per-string ROV safe-space corridor for strings with violation >= 1, oriented by
                `rov_least_blocked_angle_per_string` (both are expected to be present in kwargs from `ROVPenalty`).
            - rov_draw_safe_space_active_only: bool, optional. If True, further restricts
                `rov_draw_safe_space_on_violations` to only draw the per-string corridor for active strings
                (string_weights >= weight_threshold).
            - rov_draw_safe_space_union: bool, optional. If True, the `string_xy_rov_penalty` plot will draw
                the unioned shape of the best (least-blocked-angle) ROV safe spaces across all active strings
                (string_weights >= weight_threshold, or all strings if string_weights is not provided).
                Requires the optional `shapely` package.
            - rov_union_per_space_colors: bool, optional. If True, draws each string's individual ROV safe
                space in its own (semi-transparent, overlap-blending) color instead of one merged union shape.
                Colors are keyed on the global string index so they stay consistent across iterations. In this
                mode no union outline is drawn and shapely is not required.
            - rov_safe_space_one_fold_only: bool, optional. For N-fold symmetric geometries (e.g. `NFoldString`,
                which puts `fold_indices`/`n_folds`/`fold_angle` in the geometry dict), restricts the
                `rov_draw_safe_space_on_violations` / `rov_draw_safe_space_union` corridors to fold 0's strings
                only, then reuses that fold's corridors
            - show_cjbs: bool, default True. Draw CJBs (squares) and their connections in the ROV and
              local repulsion plots when 'cjb_xy' is present. 'string_xy_cjb_penalty' ignores it.
            - string_xy_show_cjbs: bool, default False. Also draw CJBs in the 'string_xy' plot
              (color 'cjb_color', default 'tab:red').
            - show_cjb_connections: bool, default True. String-CJB lines, alpha = assignment_weights;
              'cjb_connection_min_alpha' (default 0.01) hides weaker ones, 'cjb_connection_color' (default black).
            - zoom_range: float, optional. If provided, sets axis limits for 2D contour plots to [-zoom_range, zoom_range]
              instead of the default domain boundaries [-half_domain, half_domain]
            - plot_with_surrogate: bool, optional. If True and 'light_surrogate_func' and 'surrogate_event_params' 
              are provided, will generate full domain contour plot using the surrogate function for 'signal_light_yield_contour'
            - light_surrogate_func: callable, optional. Surrogate function to evaluate light yield across the full domain.
              Expected to accept 'opt_point' and 'event_params' keyword arguments and return light yield values.
            - surrogate_event_params: dict or list of dicts, optional. Event parameters to pass to the surrogate function.
              Can be a single dict containing 'position', 'zenith', 'azimuth', 'energy', etc., or a list of such dicts.
              If a list is provided, the light yield will be averaged over all events in the list.

            For resolution-vs-* plots ('angular_resolution_vs_zenith', 'angular_resolution_vs_energy', 'energy_resolution_vs_energy'):
            - resolution_per_event: array-like, per-event resolution values
            - resolution_params: list of dicts, each containing 'zenith' and/or 'energy'
                                    - resolution_stat: {'median', 'mean'}, optional. Defaults to 'median'.
                                            If 'median': the line is the median and `resolution_ci_percentiles` apply to residuals around the median.
                                            If 'mean': the line is the mean and the band is ±2σ per bin (ignores residual quantiles).
                                            (Backwards-compat alias: resolution_use_mean=True)
                                    - resolution_use_fom: bool, optional. If True, plots per-bin FOM = sqrt(sum(1/resolution^2)).
                                        Error bars are propagated as (1/(2*FOM))*sqrt(sum(1/resolution^4)).
                                    - resolution_fom_min_resolution: float, optional. Minimum allowed resolution used in FOM mode
                                        to avoid divide-by-zero (default: 1e-12).
                                    - show_resolution_ci: bool, optional. If True, draws a two-sided residual-quantile band around the median in each bin
                                    - resolution_ci_percentiles: tuple(float, float), optional. Percentiles for the residual band (default: (16, 84))
                                    - resolution_ci_level: float in (0, 1), optional. Alternative specification as a central containment level. Ignored if
                                        resolution_ci_percentiles is provided.
            - zenith_range / zenith_range_deg: tuple(min, max), optional. Restrict zenith range for binning.
            - energy_range: tuple(min, max), optional. Restrict energy range for binning.
                                    - Log-y toggles are independent per plot type - setting one never affects another:
                                        - resolution_logy_angular: 'angular_resolution_vs_zenith' and 'angular_resolution_vs_energy'
                                        - resolution_logy_energy: 'energy_resolution_vs_energy'
                                        - ps_fom_logy: 'pointsource_fom_vs_energy'
                                        - effective_area_logy: 'effective_area_vs_energy'
                                        There is no shared/generic 'resolution_logy' switch; each plot only reads its own key above.
            - n_zenith_bins / n_energy_bins: int, optional. Number of bins
        """
        # Backwards-compat: allow callers to pass `points_3d`.
        if points is None and points_3d is not None:
            points = points_3d

        # Safely handle torch tensor inputs by cloning and detaching them
        points = self._safe_tensor_convert(points)
        string_xy = self._safe_tensor_convert(string_xy)
        
        
        # Handle potential torch tensors in kwargs
        for key in ['test_points', 'string_weights', 'signal_funcs', 'background_funcs', 'string_spacing']:
            if key in kwargs:
                kwargs[key] = self._safe_tensor_convert(kwargs[key])
        
        
        # Clear previous output
        # clear_output(wait=True)

        # GIF Generation Logic
        if make_gif:
            # Initialize temporary directory for saving images if needed
            if save_individual_images and self.gif_temp_dir is None:
                self.gif_temp_dir = tempfile.mkdtemp(prefix="gif_frames_")
                print(f"Created temporary directory for GIF frames: {self.gif_temp_dir}")
            
            current_gif_plot_types = []
            if gif_plot_selection is not None:
                current_gif_plot_types = self._expand_likelihood_scans(
                    gif_plot_selection, kwargs.get('likelihood_scan_param', None))
            else:
                # Default plot types for GIF: Loss and 3D points if available
                if hasattr(self, 'PLOT_LOSS'):
                    current_gif_plot_types.append(self.PLOT_LOSS)
                if hasattr(self, 'PLOT_3D_POINTS'):
                    current_gif_plot_types.append(self.PLOT_3D_POINTS)
                # Add more defaults if desired, e.g., based on loss_type or available data

            if not current_gif_plot_types:
                print("No plot types selected for GIF frame, skipping GIF update for this iteration.")
            else:
                num_gif_plots = len(current_gif_plot_types)
                # Render GIF frames using the same layout defaults as the regular (non-GIF)
                # plotting path so the plot appears "as is".
                # Keep up to 3 plots per row; don't allocate empty 3rd column for 1-2 plots.
                num_gif_cols = 3 if num_gif_plots >= 3 else int(num_gif_plots)
                num_gif_cols = max(1, int(num_gif_cols))
                num_gif_rows = (num_gif_plots + num_gif_cols - 1) // num_gif_cols
                num_gif_rows = max(1, int(num_gif_rows))

                if gif_fixed_figsize is not None:
                    gif_fig_size = gif_fixed_figsize
                else:
                    gif_fig_size = (5 * num_gif_cols, 4.5 * num_gif_rows)

                fig_gif, axes_gif_array = plt.subplots(
                    num_gif_rows,
                    num_gif_cols,
                    figsize=gif_fig_size,
                    squeeze=False,
                )
                axes_gif_flat_for_loop = axes_gif_array.flatten()

                for i, plot_type_gif in enumerate(current_gif_plot_types):
                    ax_gif = axes_gif_flat_for_loop[i]
                    self._create_plot(
                        plot_type=plot_type_gif,
                        ax=ax_gif,
                        fig=fig_gif,
                        iteration=iteration,
                        points=points,
                        loss_history=loss_history,
                        string_indices=string_indices,
                        points_per_string_list=points_per_string_list,
                        string_xy=string_xy,
                        slice_res=slice_res,
                        multi_slice=multi_slice,
                        loss_type=loss_type,
                        geometry_type=geometry_type, # PASSING geometry_type
                        **kwargs
                    )
                
                for i in range(num_gif_plots, num_gif_rows * num_gif_cols):
                    axes_gif_flat_for_loop[i].axis('off')
                # Keep plots as-is for GIF frames (no extra tick/layout standardization).
                # Match the regular display path by using tight_layout.
                try:
                    fig_gif.tight_layout()
                except Exception:
                    pass
                for ax3d in fig_gif.axes:
                    if getattr(ax3d, 'name', '') == '3d':
                        shift_left = float(getattr(ax3d, '_plot3d_shift_left', 0.0))
                        if shift_left != 0.0:
                            pos = ax3d.get_position()
                            ax3d.set_position([pos.x0 - shift_left, pos.y0, pos.width, pos.height])
                
                if save_individual_images:
                    # Save individual image to disk
                    add_on = 0
                    if self.gif_temp_dir is not None:
                        # Ensure the temporary directory exists
                        if not os.path.exists(self.gif_temp_dir):
                            os.makedirs(self.gif_temp_dir)
                        # check if there are existing images
                        if os.listdir(self.gif_temp_dir):
                            existing_files = [f for f in os.listdir(self.gif_temp_dir) if f.startswith("frame_") and f.endswith(".png")]
                            if existing_files:
                                # Extract numbers from existing filenames and find the highest
                                numbers = []
                                for f in existing_files:
                                    try:
                                        num = int(f.split("_")[1].split(".")[0])
                                        numbers.append(num)
                                    except (ValueError, IndexError):
                                        continue
                                add_on = max(numbers) + 1 if numbers else 0
                            else:
                                add_on = 0
                    image_filename = f"frame_{iteration+add_on:04d}.png"
                    image_path = os.path.join(self.gif_temp_dir, image_filename)
                    # Save the frame exactly as rendered (no bbox tightening).
                    # Frame sizes may vary; we pad them during GIF compilation.
                    fig_gif.savefig(
                        image_path,
                        format='png',
                        dpi=100,
                        bbox_inches=None,
                        facecolor='white',
                        edgecolor='none',
                        pad_inches=0.1,
                    )
                    self.gif_image_paths.append(image_path)
                    print(f"Saved GIF frame {len(self.gif_image_paths)} to {image_path}")
                    
                    # Compile GIF if requested on each iteration
                    if compile_gif_on_iteration:
                        self._compile_gif_from_images(gif_filename, gif_fps)
                else:
                    # Original method: store frames in memory
                    img_buf = io.BytesIO()
                    fig_gif.savefig(
                        img_buf,
                        format='png',
                        dpi=100,
                        bbox_inches=None,
                        facecolor='white',
                        edgecolor='none',
                        pad_inches=0.1,
                    )
                    img_buf.seek(0)
                    self.gif_frames.append(imageio.v3.imread(img_buf))
                    img_buf.close()
                    
                    # Compile GIF from memory frames
                    if self.gif_frames and compile_gif_on_iteration:
                        try:
                            frames = self._pad_frames_to_max_size(self.gif_frames)
                            imageio.mimsave(gif_filename, frames, fps=gif_fps)
                            print(f"GIF '{gif_filename}' updated with {len(self.gif_frames)} frames (Iteration {iteration}).")
                        except Exception as e:
                            print(f"Error saving GIF: {e}")
                
                plt.close(fig_gif)
                        
            return
        
        # Set default plot types based on loss type if not specified
        clear_output(wait=True)
        if plot_types is None:
            if loss_type == 'rbf':
                plot_types = [
                    self.PLOT_UW_LOSS,
                    self.PLOT_LOSS,
                    self.PLOT_3D_POINTS,
                    self.PLOT_STRING_XY if string_xy is not None else self.PLOT_XY_PROJECTION
                ]
            elif loss_type == 'snr':
                plot_types = [
                    self.PLOT_LOSS,
                    self.PLOT_SNR_HISTORY,
                    self.PLOT_3D_POINTS,
                    self.PLOT_SIGNAL_CONTOUR,
                    self.PLOT_BACKGROUND_CONTOUR,
                    self.PLOT_PARAM_1D if 'optimize_params' in kwargs and len(kwargs['optimize_params']) == 1 else self.PLOT_PARAM_2D
                ]
            elif loss_type == 'surrogate':
                plot_types = [
                    self.PLOT_LOSS,
                    self.PLOT_3D_POINTS,
                    self.PLOT_STRING_XY if string_xy is not None else self.PLOT_XY_PROJECTION,
                    self.PLOT_SURROGATE_FUNCTION,
                    self.PLOT_INTERP_FUNCTION,
                    self.PLOT_ERROR_FUNCTION
                ]
            elif loss_type == 'llr':
                plot_types = [
                    self.PLOT_LOSS,
                    self.PLOT_LLR_HISTORY if kwargs.get('llr_history') is not None else self.PLOT_LOSS,
                    self.PLOT_3D_POINTS,
                    self.PLOT_STRING_XY if string_xy is not None else self.PLOT_XY_PROJECTION,
                    self.PLOT_LLR_CONTOUR,
                    self.PLOT_SIGNAL_LLR_CONTOUR,
                    self.PLOT_BACKGROUND_LLR_CONTOUR,
                    self.PLOT_LLR_HISTOGRAM
                ]
        
        plot_types = self._expand_likelihood_scans(plot_types, kwargs.get('likelihood_scan_param', None))

        # Create figure with proper layout based on number of plots
        num_plots = len(plot_types)
        # Keep up to 3 plots per row; don't allocate empty 3rd column for 1-2 plots.
        ncols = 3 if num_plots >= 3 else int(num_plots)
        ncols = max(1, int(ncols))
        num_rows = (num_plots + 2) // 3
        num_rows = max(1, int(num_rows))
        fig, axes = plt.subplots(num_rows, ncols, figsize=(5 * ncols, 4.5 * num_rows), squeeze=False) # MODIFIED
        axes_flat = axes.flatten()
        
        # Generate each requested plot
        for i, plot_type in enumerate(plot_types):
            ax = axes_flat[i]

            # Create the specified plot type
            self._create_plot(
                plot_type=plot_type,
                ax=ax,
                fig=fig,
                iteration=iteration,
                points=points,
                loss_history=loss_history,
                string_indices=string_indices,
                points_per_string_list=points_per_string_list,
                string_xy=string_xy,
                slice_res=slice_res,
                multi_slice=multi_slice,
                loss_type=loss_type,
                geometry_type=geometry_type, # PASSING geometry_type
                **kwargs
            )
        
        # Hide unused axes
        total_axes = num_rows * ncols
        for i in range(num_plots, total_axes):
            axes_flat[i].axis('off')
        
        # tight_layout can fail for some edge cases (e.g. pathological font sizes).
        # Visualization should not crash the evaluator, so make this best-effort.
        try:
            fig.tight_layout()
        except Exception as exc:
            print(f"Warning: fig.tight_layout() failed: {exc}")
        for ax3d in fig.axes:
            if getattr(ax3d, 'name', '') == '3d':
                shift_left = float(getattr(ax3d, '_plot3d_shift_left', 0.0))
                if shift_left != 0.0:
                    pos = ax3d.get_position()
                    ax3d.set_position([pos.x0 - shift_left, pos.y0, pos.width, pos.height])
        plt.show()

    def visualize_multi_progress(
        self,
        *,
        geom_vis_kwargs: Dict[str, Dict[str, Any]],
        plot_types: Optional[List[str]] = None,
        iteration: int = 0,
        slice_res: int = 50,
        multi_slice: bool = False,
        loss_type: str = 'rbf',
        make_gif: bool = False,
        ratio_baseline_geometry: Optional[str] = None,
        **shared_kwargs,
    ) -> None:
        """Visualize multiple geometries in a single call.

        Notes
        -----
        - History/performance plots (loss, SNR, LLR) are overlaid with one line per geometry.
        - Geometry plots (e.g. string_xy, string_xy_rov_penalty) are rendered as separate
          subplots per geometry, with the geometry name annotated in each subplot.
        - GIF generation is currently not supported in multi-geometry mode.
        """

        if make_gif:
            make_gif = False

        if not geom_vis_kwargs:
            print("Warning: visualize_multi_progress called with no geometries.")
            return

        # Determine plot_types if not provided.
        if plot_types is None:
            first_payload = next(iter(geom_vis_kwargs.values()))
            plot_types = first_payload.get('plot_types', None)
        if plot_types is None:
            plot_types = [self.PLOT_LOSS]
        scan_params = shared_kwargs.get('likelihood_scan_param',
                                        next(iter(geom_vis_kwargs.values())).get('likelihood_scan_param', None))
        plot_types = self._expand_likelihood_scans(plot_types, scan_params)

        # Clear output once for the whole multi-geometry rendering.
        clear_output(wait=True)

        overlay_plot_types = {
            self.PLOT_LOSS,
            self.PLOT_UW_LOSS,
            self.PLOT_SNR_HISTORY,
            self.PLOT_LLR_HISTORY,
            # Curve/metric plots (overlay is meaningful and does not require plotting XY geometry)
            self.PLOT_PARAM_1D,
            self.PLOT_ANGULAR_RESOLUTION,
            self.PLOT_ENERGY_RESOLUTION,
            self.PLOT_POINTSOURCE_FOM,
            self.PLOT_FLUX_VARIANCE_HISTORY,
            self.PLOT_FLUX_LIKELIHOOD_SCAN,
            self.PLOT_ANGULAR_RESOLUTION_VS_ZENITH,
            self.PLOT_ANGULAR_RESOLUTION_VS_ENERGY,
            self.PLOT_ENERGY_RESOLUTION_VS_ENERGY,
            self.PLOT_POINTSOURCE_FOM_VS_ENERGY,
            self.PLOT_EFFECTIVE_AREA_VS_ENERGY,
            self.PLOT_LOSS_COMPONENTS,
            self.PLOT_UW_LOSS_COMPONENTS,
            self.PLOT_ALM_MU,
            self.PLOT_ALM_LAMBDA,
        }
        # Everything not in overlay_plot_types is rendered as one subplot per geometry.

        geom_items = list(geom_vis_kwargs.items())
        n_geoms = len(geom_items)

        # Stable, consistent colors per geometry across overlay plots.
        geom_names = [str(name) for name, _ in geom_items]
        default_colors = plt.rcParams.get('axes.prop_cycle', None)
        if default_colors is not None:
            try:
                default_colors = list(default_colors.by_key().get('color', []))
            except Exception:
                default_colors = []
        if not default_colors:
            default_colors = [f"C{i}" for i in range(max(10, len(geom_names)))]
        geom_color = {name: default_colors[i % len(default_colors)] for i, name in enumerate(geom_names)}

        ratio_plot_types = {
            self.PLOT_ANGULAR_RESOLUTION_VS_ZENITH,
            self.PLOT_ANGULAR_RESOLUTION_VS_ENERGY,
            self.PLOT_ENERGY_RESOLUTION_VS_ENERGY,
            self.PLOT_POINTSOURCE_FOM_VS_ENERGY,
            self.PLOT_EFFECTIVE_AREA_VS_ENERGY,
        }

        if ratio_baseline_geometry is not None:
            requested_baseline = str(ratio_baseline_geometry)
            if requested_baseline not in geom_color:
                print(
                    "Warning: ratio_baseline_geometry='{}' not found in geometries: {}".format(
                        requested_baseline,
                        ", ".join(geom_names),
                    )
                )

        def _baseline_name() -> Optional[str]:
            if ratio_baseline_geometry is None:
                return None
            baseline = str(ratio_baseline_geometry)
            return baseline if baseline in geom_color else None

        for plot_type in plot_types:
            scan_param = None
            if isinstance(plot_type, str) and plot_type.startswith(self.PLOT_FLUX_LIKELIHOOD_SCAN + ':'):
                plot_type, scan_param = plot_type.split(':', 1)
            if plot_type in overlay_plot_types:
                baseline = _baseline_name() if plot_type in ratio_plot_types else None
                if baseline is not None and n_geoms >= 2:
                    fig, (ax, ax_ratio) = plt.subplots(
                        2,
                        1,
                        figsize=(6.5, 5.6),
                        sharex=True,
                        gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.05},
                    )
                else:
                    fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.5))
                    ax_ratio = None

                any_series = False
                any_fom_series = False

                # Y-log toggle for this plot_type only. Each vs-plot has its own dedicated
                # key (matching the single-geometry _create_plot path) so setting one never
                # affects another: resolution_logy_angular for the two angular plots,
                # resolution_logy_energy for energy resolution, ps_fom_logy for pointsource
                # FoM, effective_area_logy for effective area. There is no shared/generic key.
                _logy_key_by_plot_type = {
                    self.PLOT_ANGULAR_RESOLUTION_VS_ZENITH: 'resolution_logy_angular',
                    self.PLOT_ANGULAR_RESOLUTION_VS_ENERGY: 'resolution_logy_angular',
                    self.PLOT_ENERGY_RESOLUTION_VS_ENERGY: 'resolution_logy_energy',
                    self.PLOT_POINTSOURCE_FOM_VS_ENERGY: 'ps_fom_logy',
                    self.PLOT_EFFECTIVE_AREA_VS_ENERGY: 'effective_area_logy',
                }
                logy_key = _logy_key_by_plot_type.get(plot_type)
                if logy_key is not None:
                    overlay_resolution_logy = bool(shared_kwargs.get(logy_key, False))
                    if not overlay_resolution_logy:
                        overlay_resolution_logy = any(
                            bool(payload.get(logy_key, False)) for _, payload in geom_items
                        )
                else:
                    overlay_resolution_logy = False

                # Shared bin edges for the vs-energy plots below (angular/energy
                # resolution, pointsource FoM, effective area).
           
                _energy_binned_plot_types = {
                    self.PLOT_ANGULAR_RESOLUTION_VS_ENERGY,
                    self.PLOT_ENERGY_RESOLUTION_VS_ENERGY,
                    self.PLOT_POINTSOURCE_FOM_VS_ENERGY,
                    self.PLOT_EFFECTIVE_AREA_VS_ENERGY,
                }
                shared_bin_edges = None
                shared_bin_centers = None
                if plot_type in _energy_binned_plot_types:
                    n_bins_shared = int(shared_kwargs.get('n_energy_bins', 10))
                    all_energies = []
                    for _, geom_payload in geom_items:
                        merged_payload = dict(geom_payload)
                        merged_payload.update(shared_kwargs)
                        event_params = merged_payload.get('resolution_params', None)
                        if event_params is None:
                            event_params = merged_payload.get('effective_area_params', None)
                        if event_params is None:
                            event_params = merged_payload.get('signal_event_params', None)
                        if not event_params:
                            continue
                        for ep in event_params:
                            if isinstance(ep, dict) and 'energy' in ep:
                                raw_val = ep['energy']
                                try:
                                    all_energies.append(float(raw_val.detach().cpu().item()))
                                except Exception:
                                    try:
                                        all_energies.append(float(raw_val))
                                    except Exception:
                                        pass

                    all_energies = np.asarray(all_energies, dtype=float)
                    all_energies = all_energies[np.isfinite(all_energies) & (all_energies > 0)]

                    if all_energies.size > 0:
                        vmin, vmax = float(all_energies.min()), float(all_energies.max())
                        shared_energy_range = shared_kwargs.get('energy_range', None)
                        if shared_energy_range is not None and len(shared_energy_range) == 2:
                            try:
                                emin, emax = float(shared_energy_range[0]), float(shared_energy_range[1])
                                if emax < emin:
                                    emin, emax = emax, emin
                                vmin, vmax = max(vmin, emin), min(vmax, emax)
                            except Exception:
                                pass
                        if vmax > vmin:
                            shared_bin_edges = np.logspace(np.log10(vmin), np.log10(vmax), n_bins_shared + 1)
                            shared_bin_centers = np.sqrt(shared_bin_edges[:-1] * shared_bin_edges[1:])

                # Likelihood scan: one theta range for all geometries, wide enough for the loosest constraint.
                scan_meta = {}
                if plot_type == self.PLOT_FLUX_LIKELIHOOD_SCAN:
                    scan_meta['nsigma'] = float(shared_kwargs.get('likelihood_scan_nsigma', 3.0))
                    sigmas = []
                    for _, geom_payload in geom_items:
                        scan = self._likelihood_scan_inputs({**geom_payload, **shared_kwargs}, scan_param)
                        if scan is not None and np.isfinite(scan[4]) and scan[4] > 0:
                            sigmas.append(scan[4])
                    if sigmas:
                        scan_meta['halfwidth'] = scan_meta['nsigma'] * max(sigmas)

                # For ratio subplot: store y(x) per geometry.
                ratio_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
                energy_res_relative = False  # set when a geometry's energy resolution is sigma(log10 E)
                for geom_name, payload in geom_items:
                    payload = dict(payload)
                    payload.update(shared_kwargs)
                    geom_name_str = str(geom_name)

                    # Pull the relevant series.
                    if plot_type in (self.PLOT_LOSS, self.PLOT_UW_LOSS):
                        series = payload.get('loss_history', None)
                        if series is not None:
                            ax.plot(series, label=geom_name_str, color=geom_color.get(geom_name_str, None))
                            any_series = True
                        continue

                    if plot_type == self.PLOT_SNR_HISTORY:
                        series = payload.get('snr_history', None)
                        if series is not None:
                            ax.plot(series, label=geom_name_str, color=geom_color.get(geom_name_str, None))
                            any_series = True
                        continue

                    if plot_type == self.PLOT_LLR_HISTORY:
                        series = payload.get('llr_history', None)
                        if series is not None:
                            pts = payload.get('points', payload.get('points_3d', None))
                            try:
                                npts = len(pts) if pts is not None else None
                            except Exception:
                                npts = None
                            if npts:
                                series = np.array(series) / float(npts)
                            ax.plot(series, label=geom_name_str, color=geom_color.get(geom_name_str, None))
                            any_series = True
                        continue

                    if plot_type == self.PLOT_PARAM_1D:
                        optimize_params = payload.get('optimize_params', [])
                        param_values = payload.get('param_values', {})
                        all_snr = payload.get('all_snr', None)

                        if len(optimize_params) == 1 and all_snr is not None:
                            param_name = optimize_params[0]
                            if param_name in param_values:
                                try:
                                    param_vals = param_values[param_name].clone().detach().cpu().numpy()
                                except Exception:
                                    param_vals = np.array(param_values[param_name])
                                try:
                                    snr_vals = all_snr.clone().detach().cpu().numpy()
                                except Exception:
                                    snr_vals = np.array(all_snr)
                                sort_idx = np.argsort(param_vals)
                                ax.plot(
                                    param_vals[sort_idx],
                                    snr_vals[sort_idx],
                                    marker='o',
                                    linewidth=2,
                                    label=geom_name_str,
                                    color=geom_color.get(geom_name_str, None),
                                )
                                any_series = True
                        continue

                    if plot_type == self.PLOT_FLUX_LIKELIHOOD_SCAN:
                        scan = self._likelihood_scan_inputs(payload, scan_param)
                        if scan is not None and 'halfwidth' in scan_meta and np.isfinite(scan[4]) and scan[4] > 0:
                            name, theta_hat, has_value, sigma_cond, sigma_prof = scan
                            scan_meta.update(name=name, has_value=has_value)
                            x = np.linspace(theta_hat - scan_meta['halfwidth'], theta_hat + scan_meta['halfwidth'], 401)
                            x_plot = x if has_value else x - theta_hat
                            color = geom_color.get(geom_name_str, None)
                            ax.plot(x_plot, ((x - theta_hat) / sigma_prof) ** 2, color=color, linewidth=2,
                                    label=rf'{geom_name_str}  $\sigma$ = {sigma_prof:.3g}')
                            if payload.get('likelihood_scan_conditional', True) and np.isfinite(sigma_cond):
                                ax.plot(x_plot, ((x - theta_hat) / sigma_cond) ** 2, color=color, linestyle='--',
                                        linewidth=1.0, alpha=0.7)
                            any_series = True
                        continue

                    if plot_type in (self.PLOT_ANGULAR_RESOLUTION, self.PLOT_ENERGY_RESOLUTION, self.PLOT_POINTSOURCE_FOM, self.PLOT_FLUX_VARIANCE_HISTORY):
                        uw_loss_dict = payload.get('uw_loss_dict', None)
                        if isinstance(uw_loss_dict, dict):
                            if plot_type == self.PLOT_ANGULAR_RESOLUTION:
                                series = uw_loss_dict.get('angular_resolution_loss', None)
                            elif plot_type == self.PLOT_ENERGY_RESOLUTION:
                                series = uw_loss_dict.get('energy_resolution_loss', None)
                            elif plot_type == self.PLOT_FLUX_VARIANCE_HISTORY:
                                series = uw_loss_dict.get('fisher_analysis_loss', None)
                                if series is None:
                                    series = uw_loss_dict.get('analysis_loss', None)
                            else:
                                series = uw_loss_dict.get('pointsource_fom_loss', None)
                                if series is None:
                                    series = uw_loss_dict.get('effective_area_resolution_loss', None)
                                if series is None:
                                    series = uw_loss_dict.get('pointsource_fom', None)
                            if series is not None:
                                series = np.array(series)
                                if plot_type == self.PLOT_ANGULAR_RESOLUTION:
                                    series = series * 180.0
                                elif plot_type == self.PLOT_FLUX_VARIANCE_HISTORY and not bool(payload.get('flux_variance_as_sigma', True)):
                                    series = series ** 2
                                ax.plot(series, linewidth=2, label=geom_name_str, color=geom_color.get(geom_name_str, None))
                                any_series = True
                        continue

                    if plot_type == self.PLOT_ANGULAR_RESOLUTION_VS_ZENITH:
                        resolution_per_event = payload.get('angular_resolution_per_event', None)
                        resolution_params = payload.get('resolution_params', None)
                        n_bins = payload.get('n_zenith_bins', 10)
                        resolution_stat = payload.get('resolution_stat', None)
                        if resolution_stat is None and bool(payload.get('resolution_use_mean', False)):
                            resolution_stat = 'mean'
                        resolution_stat = str(resolution_stat).lower() if resolution_stat is not None else 'median'
                        if resolution_stat not in ('median', 'mean', 'fom'):
                            resolution_stat = 'median'
                        resolution_use_fom = bool(payload.get('resolution_use_fom', False)) or resolution_stat == 'fom'
                        if resolution_use_fom:
                            resolution_stat = 'fom'
                        resolution_fom_min_resolution = payload.get('resolution_fom_min_resolution', 1e-12)
                        show_resolution_ci = bool(payload.get('show_resolution_ci', False))
                        resolution_ci_percentiles = payload.get('resolution_ci_percentiles', None)
                        resolution_ci_level = payload.get('resolution_ci_level', None)
                        zenith_range = payload.get('zenith_range', None)
                        zenith_range_deg = payload.get('zenith_range_deg', None)
                        resolution_logy = bool(payload.get('resolution_logy_angular', False))
                        min_ang_res = payload.get('min_angular_resolution', None)
                        max_ang_res = payload.get('max_angular_resolution', None)

                        if resolution_per_event is not None and resolution_params is not None:
                            try:
                                res_values = resolution_per_event.clone().detach().cpu().numpy()
                            except Exception:
                                res_values = np.array(resolution_per_event)

                            zenith_values = []
                            for event_params in resolution_params:
                                if isinstance(event_params, dict) and 'zenith' in event_params:
                                    zenith = event_params['zenith']
                                    try:
                                        zenith_values.append(float(zenith.detach().cpu().item()))
                                    except Exception:
                                        try:
                                            zenith_values.append(float(zenith))
                                        except Exception:
                                            pass
                            zenith_values = np.array(zenith_values)

                            valid_mask = np.isfinite(res_values) & np.isfinite(zenith_values)
                            res_values = np.array(res_values)[valid_mask]
                            zenith_values = zenith_values[valid_mask]

                            if len(res_values) > 0 and len(zenith_values) > 0:
                                zenith_deg = np.rad2deg(zenith_values)
                                # Optional zenith range restriction.
                                zmin_deg, zmax_deg = 0.0, 180.0
                                if zenith_range_deg is not None and len(zenith_range_deg) == 2:
                                    try:
                                        zmin_deg, zmax_deg = float(zenith_range_deg[0]), float(zenith_range_deg[1])
                                    except Exception:
                                        zmin_deg, zmax_deg = 0.0, 180.0
                                elif zenith_range is not None and len(zenith_range) == 2:
                                    try:
                                        zmin_deg = float(np.rad2deg(float(zenith_range[0])))
                                        zmax_deg = float(np.rad2deg(float(zenith_range[1])))
                                    except Exception:
                                        zmin_deg, zmax_deg = 0.0, 180.0
                                if zmax_deg < zmin_deg:
                                    zmin_deg, zmax_deg = zmax_deg, zmin_deg

                                range_mask = (zenith_deg >= zmin_deg) & (zenith_deg <= zmax_deg)
                                zenith_deg = zenith_deg[range_mask]
                                res_values = np.array(res_values)[range_mask]

                                if resolution_logy:
                                    pos_mask = np.array(res_values) > 0
                                    zenith_deg = zenith_deg[pos_mask]
                                    res_values = np.array(res_values)[pos_mask]

                                bin_edges = np.linspace(zmin_deg, zmax_deg, int(n_bins) + 1)
                                bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

                                bin_medians = []
                                band_lower = []
                                band_upper = []
                                fom_errors = []
                                bin_counts = []
                                for i in range(int(n_bins)):
                                    mask = (zenith_deg >= bin_edges[i]) & (zenith_deg < bin_edges[i + 1])
                                    if mask.sum() > 0:
                                        vals = np.array(res_values[mask], dtype=float)
                                        if resolution_use_fom:
                                            center_val, fom_err = self._compute_fom_from_resolution(
                                                vals,
                                                min_resolution=resolution_fom_min_resolution,
                                            )
                                            bin_medians.append(center_val)
                                            fom_errors.append(fom_err)
                                            if np.isfinite(center_val) and np.isfinite(fom_err):
                                                band_lower.append(center_val - fom_err)
                                                band_upper.append(center_val + fom_err)
                                            else:
                                                band_lower.append(np.nan)
                                                band_upper.append(np.nan)
                                        elif resolution_stat == 'mean':
                                            center_val = float(np.nanmean(vals))
                                            spread_val = float(np.nanstd(vals))
                                            bin_medians.append(center_val)
                                            fom_errors.append(np.nan)
                                        else:
                                            center_val = float(np.nanmedian(vals))
                                            spread_val = np.nan
                                            bin_medians.append(center_val)
                                            fom_errors.append(np.nan)
                                        if (not resolution_use_fom) and show_resolution_ci:
                                            if resolution_stat == 'mean':
                                                lo = center_val - 2.0 * spread_val
                                                hi = center_val + 2.0 * spread_val
                                                if min_ang_res is not None:
                                                    lo = max(float(min_ang_res), lo)
                                                if max_ang_res is not None:
                                                    hi = min(float(max_ang_res), hi)
                                                band_lower.append(lo)
                                                band_upper.append(float(hi))
                                            else:
                                                q_lo = None
                                                q_hi = None
                                                if resolution_ci_percentiles is not None and len(resolution_ci_percentiles) == 2:
                                                    try:
                                                        q_lo = float(resolution_ci_percentiles[0])
                                                        q_hi = float(resolution_ci_percentiles[1])
                                                    except Exception:
                                                        q_lo, q_hi = None, None
                                                if q_lo is None or q_hi is None:
                                                    if resolution_ci_level is not None:
                                                        try:
                                                            lvl = float(resolution_ci_level)
                                                            lvl = float(np.clip(lvl, 0.0, 1.0))
                                                            alpha = 0.5 * (1.0 - lvl)
                                                            q_lo = 100.0 * alpha
                                                            q_hi = 100.0 * (1.0 - alpha)
                                                        except Exception:
                                                            q_lo, q_hi = 16.0, 84.0
                                                    else:
                                                        q_lo, q_hi = 16.0, 84.0
                                                if q_hi < q_lo:
                                                    q_lo, q_hi = q_hi, q_lo
                                                resid = vals - center_val
                                                band_lower.append(center_val + np.nanpercentile(resid, q_lo))
                                                band_upper.append(center_val + np.nanpercentile(resid, q_hi))
                                        else:
                                            if not resolution_use_fom:
                                                band_lower.append(np.nan)
                                                band_upper.append(np.nan)
                                        bin_counts.append(int(mask.sum()))
                                    else:
                                        bin_medians.append(np.nan)
                                        band_lower.append(np.nan)
                                        band_upper.append(np.nan)
                                        fom_errors.append(np.nan)
                                        bin_counts.append(0)

                                bin_medians = np.array(bin_medians)
                                band_lower = np.array(band_lower)
                                band_upper = np.array(band_upper)
                                fom_errors = np.array(fom_errors)
                                bin_counts = np.array(bin_counts)
                                if min_ang_res is not None or max_ang_res is not None:
                                    lo_lim = -np.inf
                                    hi_lim = np.inf
                                    try:
                                        if min_ang_res is not None:
                                            lo_lim = float(min_ang_res)
                                    except Exception:
                                        lo_lim = -np.inf
                                    try:
                                        if max_ang_res is not None:
                                            hi_lim = float(max_ang_res)
                                    except Exception:
                                        hi_lim = np.inf
                                    if np.isfinite(lo_lim) and np.isfinite(hi_lim) and hi_lim < lo_lim:
                                        lo_lim, hi_lim = hi_lim, lo_lim

                                    bin_medians = np.clip(bin_medians, lo_lim, hi_lim)
                                    if show_resolution_ci or resolution_use_fom:
                                        band_lower = np.clip(band_lower, lo_lim, hi_lim)
                                        band_upper = np.clip(band_upper, lo_lim, hi_lim)
                                        band_lower = np.minimum(band_lower, band_upper)
                                valid_bins = np.isfinite(bin_medians)
                                if np.any(valid_bins):
                                    xvals = np.array(bin_centers)[valid_bins]
                                    yvals = np.array(bin_medians)[valid_bins]
                                    ratio_cache[geom_name_str] = (xvals, yvals)
                                    if resolution_use_fom:
                                        any_fom_series = True
                                        valid_err = valid_bins & np.isfinite(fom_errors)
                                        if np.any(valid_err):
                                            ax.errorbar(
                                                bin_centers[valid_err],
                                                bin_medians[valid_err],
                                                yerr=fom_errors[valid_err],
                                                fmt='o-',
                                                linewidth=2,
                                                markersize=6,
                                                capsize=3,
                                                label=geom_name_str,
                                                color=geom_color.get(geom_name_str, None),
                                            )
                                        else:
                                            line = ax.plot(
                                                bin_centers[valid_bins],
                                                bin_medians[valid_bins],
                                                'o-',
                                                linewidth=2,
                                                markersize=6,
                                                label=geom_name_str,
                                                color=geom_color.get(geom_name_str, None),
                                            )[0]
                                    else:
                                        line = ax.plot(
                                            bin_centers[valid_bins],
                                            bin_medians[valid_bins],
                                            'o-',
                                            linewidth=2,
                                            markersize=6,
                                            label=geom_name_str,
                                            color=geom_color.get(geom_name_str, None),
                                        )[0]

                                    if (not resolution_use_fom) and show_resolution_ci:
                                        valid_band = valid_bins & np.isfinite(band_lower) & np.isfinite(band_upper)
                                        if np.any(valid_band):
                                            ax.plot(
                                                bin_centers[valid_band],
                                                band_lower[valid_band],
                                                linestyle='--',
                                                linewidth=1.5,
                                                color=line.get_color(),
                                                alpha=0.8,
                                                zorder=1,
                                            )
                                            ax.plot(
                                                bin_centers[valid_band],
                                                band_upper[valid_band],
                                                linestyle='--',
                                                linewidth=1.5,
                                                color=line.get_color(),
                                                alpha=0.8,
                                                zorder=1,
                                            )

                                    if resolution_logy:
                                        ax.set_yscale('log')

                                any_series = True
                        continue

                    if plot_type == self.PLOT_ANGULAR_RESOLUTION_VS_ENERGY:
                        resolution_per_event = payload.get('angular_resolution_per_event', None)
                        resolution_params = payload.get('resolution_params', None)
                        n_bins = payload.get('n_energy_bins', 10)
                        resolution_stat = payload.get('resolution_stat', None)
                        if resolution_stat is None and bool(payload.get('resolution_use_mean', False)):
                            resolution_stat = 'mean'
                        resolution_stat = str(resolution_stat).lower() if resolution_stat is not None else 'median'
                        if resolution_stat not in ('median', 'mean', 'fom'):
                            resolution_stat = 'median'
                        resolution_use_fom = bool(payload.get('resolution_use_fom', False)) or resolution_stat == 'fom'
                        if resolution_use_fom:
                            resolution_stat = 'fom'
                        resolution_fom_min_resolution = payload.get('resolution_fom_min_resolution', 1e-12)
                        show_resolution_ci = bool(payload.get('show_resolution_ci', False))
                        resolution_ci_percentiles = payload.get('resolution_ci_percentiles', None)
                        resolution_ci_level = payload.get('resolution_ci_level', None)
                        energy_range = payload.get('energy_range', None)
                        resolution_logy = bool(payload.get('resolution_logy_angular', False))
                        min_ang_res = payload.get('min_angular_resolution', None)
                        max_ang_res = payload.get('max_angular_resolution', None)

                        if resolution_per_event is not None and resolution_params is not None:
                            try:
                                res_values = resolution_per_event.clone().detach().cpu().numpy().flatten()
                            except Exception:
                                res_values = np.array(resolution_per_event).flatten()

                            energy_values = []
                            for event_params in resolution_params:
                                if isinstance(event_params, dict) and 'energy' in event_params:
                                    energy = event_params['energy']
                                    try:
                                        energy_values.append(float(energy.detach().cpu().item()))
                                    except Exception:
                                        try:
                                            energy_values.append(float(energy))
                                        except Exception:
                                            pass
                            energy_values = np.array(energy_values)

                            valid_mask = np.isfinite(res_values) & np.isfinite(energy_values) & (energy_values > 0)
                            res_values = res_values[valid_mask]
                            energy_values = energy_values[valid_mask]

                            if energy_range is not None and len(energy_range) == 2:
                                try:
                                    emin, emax = float(energy_range[0]), float(energy_range[1])
                                    if emax < emin:
                                        emin, emax = emax, emin
                                    range_mask = (energy_values >= emin) & (energy_values <= emax)
                                    res_values = res_values[range_mask]
                                    energy_values = energy_values[range_mask]
                                except Exception:
                                    pass

                            if resolution_logy:
                                pos_mask = np.array(res_values) > 0
                                res_values = np.array(res_values)[pos_mask]
                                energy_values = np.array(energy_values)[pos_mask]

                            if len(res_values) > 0 and len(energy_values) > 0:
                                if shared_bin_edges is not None:
                                    bin_edges = shared_bin_edges
                                    bin_centers = shared_bin_centers
                                else:
                                    log_energy_min = np.log10(energy_values.min())
                                    log_energy_max = np.log10(energy_values.max())
                                    bin_edges = np.logspace(log_energy_min, log_energy_max, int(n_bins) + 1)
                                    bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
                                n_bins_effective = len(bin_edges) - 1

                                bin_medians = []
                                band_lower = []
                                band_upper = []
                                fom_errors = []
                                bin_counts = []
                                for i in range(n_bins_effective):
                                    mask = (energy_values >= bin_edges[i]) & (energy_values < bin_edges[i + 1])
                                    if mask.sum() > 0:
                                        vals = np.array(res_values[mask], dtype=float)
                                        if resolution_use_fom:
                                            center_val, fom_err = self._compute_fom_from_resolution(
                                                vals,
                                                min_resolution=resolution_fom_min_resolution,
                                            )
                                            bin_medians.append(center_val)
                                            fom_errors.append(fom_err)
                                            if np.isfinite(center_val) and np.isfinite(fom_err):
                                                band_lower.append(center_val - fom_err)
                                                band_upper.append(center_val + fom_err)
                                            else:
                                                band_lower.append(np.nan)
                                                band_upper.append(np.nan)
                                        elif resolution_stat == 'mean':
                                            center_val = float(np.nanmean(vals))
                                            spread_val = float(np.nanstd(vals))
                                            bin_medians.append(center_val)
                                            fom_errors.append(np.nan)
                                        else:
                                            center_val = float(np.nanmedian(vals))
                                            spread_val = np.nan
                                            bin_medians.append(center_val)
                                            fom_errors.append(np.nan)
                                        if (not resolution_use_fom) and show_resolution_ci:
                                            if resolution_stat == 'mean':
                                                lo = center_val - 2.0 * spread_val
                                                hi = center_val + 2.0 * spread_val
                                                if min_ang_res is not None:
                                                    lo = float(max(lo, min_ang_res))
                                                if max_ang_res is not None:    
                                                    hi = float(min(hi, max_ang_res))
                                                band_lower.append(lo)
                                                band_upper.append(float(hi))
                                            else:
                                                q_lo = None
                                                q_hi = None
                                                if resolution_ci_percentiles is not None and len(resolution_ci_percentiles) == 2:
                                                    try:
                                                        q_lo = float(resolution_ci_percentiles[0])
                                                        q_hi = float(resolution_ci_percentiles[1])
                                                    except Exception:
                                                        q_lo, q_hi = None, None
                                                if q_lo is None or q_hi is None:
                                                    if resolution_ci_level is not None:
                                                        try:
                                                            lvl = float(resolution_ci_level)
                                                            lvl = float(np.clip(lvl, 0.0, 1.0))
                                                            alpha = 0.5 * (1.0 - lvl)
                                                            q_lo = 100.0 * alpha
                                                            q_hi = 100.0 * (1.0 - alpha)
                                                        except Exception:
                                                            q_lo, q_hi = 16.0, 84.0
                                                    else:
                                                        q_lo, q_hi = 16.0, 84.0
                                                if q_hi < q_lo:
                                                    q_lo, q_hi = q_hi, q_lo
                                                resid = vals - center_val
                                                band_lower.append(center_val + np.nanpercentile(resid, q_lo))
                                                band_upper.append(center_val + np.nanpercentile(resid, q_hi))
                                        else:
                                            if not resolution_use_fom:
                                                band_lower.append(np.nan)
                                                band_upper.append(np.nan)
                                        bin_counts.append(int(mask.sum()))
                                    else:
                                        bin_medians.append(np.nan)
                                        band_lower.append(np.nan)
                                        band_upper.append(np.nan)
                                        fom_errors.append(np.nan)
                                        bin_counts.append(0)

                                bin_medians = np.array(bin_medians)
                                band_lower = np.array(band_lower)
                                band_upper = np.array(band_upper)
                                fom_errors = np.array(fom_errors)
                                bin_counts = np.array(bin_counts)
                                if min_ang_res is not None or max_ang_res is not None:
                                    lo_lim = -np.inf
                                    hi_lim = np.inf
                                    try:
                                        if min_ang_res is not None:
                                            lo_lim = float(min_ang_res)
                                    except Exception:
                                        lo_lim = -np.inf
                                    try:
                                        if max_ang_res is not None:
                                            hi_lim = float(max_ang_res)
                                    except Exception:
                                        hi_lim = np.inf
                                    if np.isfinite(lo_lim) and np.isfinite(hi_lim) and hi_lim < lo_lim:
                                        lo_lim, hi_lim = hi_lim, lo_lim

                                    bin_medians = np.clip(bin_medians, lo_lim, hi_lim)
                                    if show_resolution_ci or resolution_use_fom:
                                        band_lower = np.clip(band_lower, lo_lim, hi_lim)
                                        band_upper = np.clip(band_upper, lo_lim, hi_lim)
                                        band_lower = np.minimum(band_lower, band_upper)
                                x_plot = np.log10(bin_centers)
                                valid_bins = np.isfinite(bin_medians)
                                if np.any(valid_bins):
                                    ratio_cache[geom_name_str] = (
                                        np.array(x_plot)[valid_bins],
                                        np.array(bin_medians)[valid_bins],
                                    )
                                    if resolution_use_fom:
                                        any_fom_series = True
                                        valid_err = valid_bins & np.isfinite(fom_errors)
                                        if np.any(valid_err):
                                            ax.errorbar(
                                                x_plot[valid_err],
                                                bin_medians[valid_err],
                                                yerr=fom_errors[valid_err],
                                                fmt='o-',
                                                linewidth=2,
                                                markersize=6,
                                                capsize=3,
                                                label=geom_name_str,
                                                color=geom_color.get(geom_name_str, None),
                                            )
                                        else:
                                            line = ax.plot(
                                                x_plot[valid_bins],
                                                bin_medians[valid_bins],
                                                'o-',
                                                linewidth=2,
                                                markersize=6,
                                                label=geom_name_str,
                                                color=geom_color.get(geom_name_str, None),
                                            )[0]
                                    else:
                                        line = ax.plot(
                                            x_plot[valid_bins],
                                            bin_medians[valid_bins],
                                            'o-',
                                            linewidth=2,
                                            markersize=6,
                                            label=geom_name_str,
                                            color=geom_color.get(geom_name_str, None),
                                        )[0]

                                    if (not resolution_use_fom) and show_resolution_ci:
                                        valid_band = valid_bins & np.isfinite(band_lower) & np.isfinite(band_upper)
                                        if np.any(valid_band):
                                            ax.plot(
                                                x_plot[valid_band],
                                                band_lower[valid_band],
                                                linestyle='--',
                                                linewidth=1.5,
                                                color=line.get_color(),
                                                alpha=0.8,
                                                zorder=1,
                                            )
                                            ax.plot(
                                                x_plot[valid_band],
                                                band_upper[valid_band],
                                                linestyle='--',
                                                linewidth=1.5,
                                                color=line.get_color(),
                                                alpha=0.8,
                                                zorder=1,
                                            )

                                    if resolution_logy:
                                        ax.set_yscale('log')

                                any_series = True
                        continue

                    if plot_type == self.PLOT_ENERGY_RESOLUTION_VS_ENERGY:
                        resolution_per_event = payload.get('energy_resolution_per_event', None)
                        resolution_params = payload.get('resolution_params', None)
                        n_bins = payload.get('n_energy_bins', 10)
                        use_relative_energy = payload.get('use_relative_energy', False)
                        resolution_stat = payload.get('resolution_stat', None)
                        if resolution_stat is None and bool(payload.get('resolution_use_mean', False)):
                            resolution_stat = 'mean'
                        resolution_stat = str(resolution_stat).lower() if resolution_stat is not None else 'median'
                        if resolution_stat not in ('median', 'mean', 'fom'):
                            resolution_stat = 'median'
                        resolution_use_fom = bool(payload.get('resolution_use_fom', False)) or resolution_stat == 'fom'
                        if resolution_use_fom:
                            resolution_stat = 'fom'
                        resolution_fom_min_resolution = payload.get('resolution_fom_min_resolution', 1e-12)
                        show_resolution_ci = bool(payload.get('show_resolution_ci', False))
                        resolution_ci_percentiles = payload.get('resolution_ci_percentiles', None)
                        resolution_ci_level = payload.get('resolution_ci_level', None)
                        energy_range = payload.get('energy_range', None)
                        resolution_logy = bool(payload.get('resolution_logy_energy', False))

                        if resolution_per_event is not None and resolution_params is not None:
                            try:
                                res_values = resolution_per_event.clone().detach().cpu().numpy().flatten()
                            except Exception:
                                res_values = np.array(resolution_per_event).flatten()
                            if payload.get('energy_resolution_units', None) == 'log10':
                                # sigma of log10 E (AnalysisLoss), shown as the relative resolution sigma_E / E
                                res_values = res_values * np.log(10.0)
                                energy_res_relative = True

                            energy_values = []
                            for event_params in resolution_params:
                                if isinstance(event_params, dict) and 'energy' in event_params:
                                    energy = event_params['energy']
                                    try:
                                        energy_values.append(float(energy.detach().cpu().item()))
                                    except Exception:
                                        try:
                                            energy_values.append(float(energy))
                                        except Exception:
                                            pass

                            energy_values = np.array(energy_values)
                            valid_mask = np.isfinite(res_values) & np.isfinite(energy_values) & (energy_values > 0)
                            res_values = res_values[valid_mask]
                            energy_values = energy_values[valid_mask]

                            if energy_range is not None and len(energy_range) == 2:
                                try:
                                    emin, emax = float(energy_range[0]), float(energy_range[1])
                                    if emax < emin:
                                        emin, emax = emax, emin
                                    range_mask = (energy_values >= emin) & (energy_values <= emax)
                                    res_values = res_values[range_mask]
                                    energy_values = energy_values[range_mask]
                                except Exception:
                                    pass

                            if resolution_logy:
                                pos_mask = np.array(res_values) > 0
                                res_values = np.array(res_values)[pos_mask]
                                energy_values = np.array(energy_values)[pos_mask]

                            if len(res_values) > 0 and len(energy_values) > 0:
                                if shared_bin_edges is not None:
                                    bin_edges = shared_bin_edges
                                    bin_centers = shared_bin_centers
                                else:
                                    log_energy_min = np.log10(energy_values.min())
                                    log_energy_max = np.log10(energy_values.max())
                                    bin_edges = np.logspace(log_energy_min, log_energy_max, int(n_bins) + 1)
                                    bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
                                n_bins_effective = len(bin_edges) - 1

                                bin_medians = []
                                band_lower = []
                                band_upper = []
                                fom_errors = []
                                bin_counts = []
                                for i in range(n_bins_effective):
                                    mask = (energy_values >= bin_edges[i]) & (energy_values < bin_edges[i + 1])
                                    if mask.sum() > 0:
                                        vals = np.array(res_values[mask], dtype=float)
                                        if resolution_use_fom:
                                            center_val, fom_err = self._compute_fom_from_resolution(
                                                vals,
                                                min_resolution=resolution_fom_min_resolution,
                                            )
                                            bin_medians.append(center_val)
                                            fom_errors.append(fom_err)
                                            if np.isfinite(center_val) and np.isfinite(fom_err):
                                                band_lower.append(center_val - fom_err)
                                                band_upper.append(center_val + fom_err)
                                            else:
                                                band_lower.append(np.nan)
                                                band_upper.append(np.nan)
                                        elif resolution_stat == 'mean':
                                            center_val = float(np.nanmean(vals))
                                            spread_val = float(np.nanstd(vals))
                                            bin_medians.append(center_val)
                                            fom_errors.append(np.nan)
                                        else:
                                            center_val = float(np.nanmedian(vals))
                                            spread_val = np.nan
                                            bin_medians.append(center_val)
                                            fom_errors.append(np.nan)
                                        if (not resolution_use_fom) and show_resolution_ci:
                                            if resolution_stat == 'mean':
                                                band_lower.append(center_val - 2.0 * spread_val)
                                                band_upper.append(center_val + 2.0 * spread_val)
                                            else:
                                                q_lo = None
                                                q_hi = None
                                                if resolution_ci_percentiles is not None and len(resolution_ci_percentiles) == 2:
                                                    try:
                                                        q_lo = float(resolution_ci_percentiles[0])
                                                        q_hi = float(resolution_ci_percentiles[1])
                                                    except Exception:
                                                        q_lo, q_hi = None, None
                                                if q_lo is None or q_hi is None:
                                                    if resolution_ci_level is not None:
                                                        try:
                                                            lvl = float(resolution_ci_level)
                                                            lvl = float(np.clip(lvl, 0.0, 1.0))
                                                            alpha = 0.5 * (1.0 - lvl)
                                                            q_lo = 100.0 * alpha
                                                            q_hi = 100.0 * (1.0 - alpha)
                                                        except Exception:
                                                            q_lo, q_hi = 16.0, 84.0
                                                    else:
                                                        q_lo, q_hi = 16.0, 84.0
                                                if q_hi < q_lo:
                                                    q_lo, q_hi = q_hi, q_lo
                                                resid = vals - center_val
                                                band_lower.append(center_val + np.nanpercentile(resid, q_lo))
                                                band_upper.append(center_val + np.nanpercentile(resid, q_hi))
                                        else:
                                            if not resolution_use_fom:
                                                band_lower.append(np.nan)
                                                band_upper.append(np.nan)
                                        bin_counts.append(int(mask.sum()))
                                    else:
                                        bin_medians.append(np.nan)
                                        band_lower.append(np.nan)
                                        band_upper.append(np.nan)
                                        fom_errors.append(np.nan)
                                        bin_counts.append(0)

                                bin_medians = np.array(bin_medians)
                                band_lower = np.array(band_lower)
                                band_upper = np.array(band_upper)
                                fom_errors = np.array(fom_errors)
                                bin_counts = np.array(bin_counts)

                                valid_bins = np.isfinite(bin_medians)
                                if resolution_logy:
                                    valid_bins = valid_bins & (np.array(bin_medians) > 0)
                                if np.any(valid_bins):
                                    ratio_cache[geom_name_str] = (
                                        np.array(bin_centers)[valid_bins],
                                        np.array(bin_medians)[valid_bins],
                                    )
                                    if resolution_use_fom:
                                        any_fom_series = True
                                        valid_err = valid_bins & np.isfinite(fom_errors)
                                        if np.any(valid_err):
                                            ax.errorbar(
                                                bin_centers[valid_err],
                                                bin_medians[valid_err],
                                                yerr=fom_errors[valid_err],
                                                fmt='o-',
                                                linewidth=2,
                                                markersize=6,
                                                capsize=3,
                                                label=geom_name_str,
                                                color=geom_color.get(geom_name_str, None),
                                            )
                                        else:
                                            line = ax.plot(
                                                bin_centers[valid_bins],
                                                bin_medians[valid_bins],
                                                'o-',
                                                linewidth=2,
                                                markersize=6,
                                                label=geom_name_str,
                                                color=geom_color.get(geom_name_str, None),
                                            )[0]
                                    else:
                                        line = ax.plot(
                                            bin_centers[valid_bins],
                                            bin_medians[valid_bins],
                                            'o-',
                                            linewidth=2,
                                            markersize=6,
                                            label=geom_name_str,
                                            color=geom_color.get(geom_name_str, None),
                                        )[0]

                                    if (not resolution_use_fom) and show_resolution_ci:
                                        valid_band = valid_bins & np.isfinite(band_lower) & np.isfinite(band_upper)
                                        if np.any(valid_band):
                                            ax.plot(
                                                bin_centers[valid_band],
                                                band_lower[valid_band],
                                                linestyle='--',
                                                linewidth=1.5,
                                                color=line.get_color(),
                                                alpha=0.8,
                                                zorder=1,
                                            )
                                            ax.plot(
                                                bin_centers[valid_band],
                                                band_upper[valid_band],
                                                linestyle='--',
                                                linewidth=1.5,
                                                color=line.get_color(),
                                                alpha=0.8,
                                                zorder=1,
                                            )

                                any_series = True
                        continue

                    if plot_type == self.PLOT_POINTSOURCE_FOM_VS_ENERGY:
                        resolution_per_event = payload.get('angular_resolution_per_event', None)
                        effective_area_per_event = payload.get('effective_area_per_event', None)
                        event_params = payload.get('resolution_params', None)
                        if event_params is None:
                            event_params = payload.get('effective_area_params', None)
                        if event_params is None:
                            event_params = payload.get('signal_event_params', None)
                        n_bins = payload.get('n_energy_bins', 10)
                        energy_range = payload.get('energy_range', None)
                        fom_min_resolution = payload.get('resolution_fom_min_resolution', 1e-12)
                        resolution_logy = bool(payload.get('ps_fom_logy', False))

                        if (
                            resolution_per_event is not None
                            and effective_area_per_event is not None
                            and event_params is not None
                        ):
                            try:
                                res_values = resolution_per_event.clone().detach().cpu().numpy().flatten()
                            except Exception:
                                res_values = np.array(resolution_per_event).flatten()

                            try:
                                aeff_values = effective_area_per_event.clone().detach().cpu().numpy().flatten()
                            except Exception:
                                aeff_values = np.array(effective_area_per_event).flatten()

                            energy_values = []
                            for ep in event_params:
                                if isinstance(ep, dict) and 'energy' in ep:
                                    energy = ep['energy']
                                    try:
                                        energy_values.append(float(energy.detach().cpu().item()))
                                    except Exception:
                                        try:
                                            energy_values.append(float(energy))
                                        except Exception:
                                            pass
                            energy_values = np.array(energy_values)

                            n = min(len(res_values), len(aeff_values), len(energy_values))
                            if n > 0:
                                res_values = res_values[:n]
                                aeff_values = aeff_values[:n]
                                energy_values = energy_values[:n]

                            valid_mask = (
                                np.isfinite(res_values)
                                & np.isfinite(aeff_values)
                                & np.isfinite(energy_values)
                                & (energy_values > 0)
                            )
                            res_values = res_values[valid_mask]
                            aeff_values = aeff_values[valid_mask]
                            energy_values = energy_values[valid_mask]

                            if energy_range is not None and len(energy_range) == 2:
                                try:
                                    emin, emax = float(energy_range[0]), float(energy_range[1])
                                    if emax < emin:
                                        emin, emax = emax, emin
                                    range_mask = (energy_values >= emin) & (energy_values <= emax)
                                    res_values = res_values[range_mask]
                                    aeff_values = aeff_values[range_mask]
                                    energy_values = energy_values[range_mask]
                                except Exception:
                                    pass

                            if len(res_values) > 0 and len(aeff_values) > 0 and len(energy_values) > 0:
                                if shared_bin_edges is not None:
                                    bin_edges = shared_bin_edges
                                    bin_centers = shared_bin_centers
                                else:
                                    log_energy_min = np.log10(energy_values.min())
                                    log_energy_max = np.log10(energy_values.max())
                                    bin_edges = np.logspace(log_energy_min, log_energy_max, int(n_bins) + 1)
                                    bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
                                n_bins_effective = len(bin_edges) - 1

                                bin_fom = []
                                bin_fom_err = []
                                for i in range(n_bins_effective):
                                    mask = (energy_values >= bin_edges[i]) & (energy_values < bin_edges[i + 1])
                                    if mask.sum() > 0:
                                        fval, ferr = self._compute_pointsource_fom_from_resolution_and_aeff(
                                            res_values[mask],
                                            aeff_values[mask],
                                            min_resolution=fom_min_resolution,
                                        )
                                        bin_fom.append(fval)
                                        bin_fom_err.append(ferr)
                                    else:
                                        bin_fom.append(np.nan)
                                        bin_fom_err.append(np.nan)

                                bin_fom = np.array(bin_fom)
                                bin_fom_err = np.array(bin_fom_err)
                                x_plot = np.log10(bin_centers)
                                valid_bins = np.isfinite(bin_fom)
                                if resolution_logy:
                                    valid_bins = valid_bins & (bin_fom > 0)
                                if np.any(valid_bins):
                                    ratio_cache[geom_name_str] = (
                                        np.array(x_plot)[valid_bins],
                                        np.array(bin_fom)[valid_bins],
                                    )
                                    any_fom_series = True

                                    valid_err = valid_bins & np.isfinite(bin_fom_err)
                                    if np.any(valid_err):
                                        ax.errorbar(
                                            x_plot[valid_err],
                                            bin_fom[valid_err],
                                            yerr=bin_fom_err[valid_err],
                                            fmt='o-',
                                            linewidth=2,
                                            markersize=6,
                                            capsize=3,
                                            label=geom_name_str,
                                            color=geom_color.get(geom_name_str, None),
                                        )
                                    else:
                                        ax.plot(
                                            x_plot[valid_bins],
                                            bin_fom[valid_bins],
                                            'o-',
                                            linewidth=2,
                                            markersize=6,
                                            label=geom_name_str,
                                            color=geom_color.get(geom_name_str, None),
                                        )
                                    any_series = True
                        continue

                    if plot_type == self.PLOT_EFFECTIVE_AREA_VS_ENERGY:
                        effective_area_per_event = payload.get('effective_area_per_event', None)
                        event_params = payload.get('resolution_params', None)
                        if event_params is None:
                            event_params = payload.get('effective_area_params', None)
                        if event_params is None:
                            event_params = payload.get('signal_event_params', None)
                        n_bins = payload.get('n_energy_bins', 10)
                        energy_range = payload.get('energy_range', None)
                        resolution_stat = payload.get('resolution_stat', None)
                        if resolution_stat is None and bool(payload.get('resolution_use_mean', False)):
                            resolution_stat = 'mean'
                        resolution_stat = str(resolution_stat).lower() if resolution_stat is not None else 'median'
                        if resolution_stat not in ('median', 'mean'):
                            resolution_stat = 'median'
                        resolution_logy = bool(payload.get('effective_area_logy', False))

                        if effective_area_per_event is not None and event_params is not None:
                            try:
                                aeff_values = effective_area_per_event.clone().detach().cpu().numpy().flatten()
                            except Exception:
                                aeff_values = np.array(effective_area_per_event).flatten()

                            energy_values = []
                            for ep in event_params:
                                if isinstance(ep, dict) and 'energy' in ep:
                                    energy = ep['energy']
                                    try:
                                        energy_values.append(float(energy.detach().cpu().item()))
                                    except Exception:
                                        try:
                                            energy_values.append(float(energy))
                                        except Exception:
                                            pass
                            energy_values = np.array(energy_values)

                            n = min(len(aeff_values), len(energy_values))
                            if n > 0:
                                aeff_values = aeff_values[:n]
                                energy_values = energy_values[:n]

                            valid_mask = np.isfinite(aeff_values) & np.isfinite(energy_values) & (energy_values > 0)
                            aeff_values = aeff_values[valid_mask]
                            energy_values = energy_values[valid_mask]

                            if energy_range is not None and len(energy_range) == 2:
                                try:
                                    emin, emax = float(energy_range[0]), float(energy_range[1])
                                    if emax < emin:
                                        emin, emax = emax, emin
                                    range_mask = (energy_values >= emin) & (energy_values <= emax)
                                    aeff_values = aeff_values[range_mask]
                                    energy_values = energy_values[range_mask]
                                except Exception:
                                    pass

                            if resolution_logy:
                                pos_mask = aeff_values > 0
                                aeff_values = aeff_values[pos_mask]
                                energy_values = energy_values[pos_mask]

                            if len(aeff_values) > 0 and len(energy_values) > 0:
                                if shared_bin_edges is not None:
                                    bin_edges = shared_bin_edges
                                    bin_centers = shared_bin_centers
                                else:
                                    log_energy_min = np.log10(energy_values.min())
                                    log_energy_max = np.log10(energy_values.max())
                                    bin_edges = np.logspace(log_energy_min, log_energy_max, int(n_bins) + 1)
                                    bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
                                n_bins_effective = len(bin_edges) - 1

                                bin_medians = []
                                for i in range(n_bins_effective):
                                    mask = (energy_values >= bin_edges[i]) & (energy_values < bin_edges[i + 1])
                                    if mask.sum() > 0:
                                        vals = np.array(aeff_values[mask], dtype=float)
                                        if resolution_stat == 'mean':
                                            bin_medians.append(float(np.nanmean(vals)))
                                        else:
                                            bin_medians.append(float(np.nanmedian(vals)))
                                    else:
                                        bin_medians.append(np.nan)

                                bin_medians = np.array(bin_medians)
                                x_plot = np.log10(bin_centers)
                                valid_bins = np.isfinite(bin_medians)
                                if resolution_logy:
                                    valid_bins = valid_bins & (bin_medians > 0)
                                if np.any(valid_bins):
                                    ratio_cache[geom_name_str] = (
                                        np.array(x_plot)[valid_bins],
                                        np.array(bin_medians)[valid_bins],
                                    )
                                    any_series = True

                                    ax.plot(
                                        x_plot[valid_bins],
                                        bin_medians[valid_bins],
                                        'o-',
                                        linewidth=2,
                                        markersize=6,
                                        label=geom_name_str,
                                        color=geom_color.get(geom_name_str, None),
                                    )
                        continue

                # Add ratio subplot if requested for resolution-vs-* plots.
                if ax_ratio is not None and baseline is not None:
                    base_xy = ratio_cache.get(str(baseline), None)
                    if base_xy is None:
                        ax_ratio.axis('off')
                    else:
                        base_x, base_y = base_xy
                        base_x = np.array(base_x, dtype=float)
                        base_y = np.array(base_y, dtype=float)
                        valid_base = np.isfinite(base_x) & np.isfinite(base_y)
                        base_x = base_x[valid_base]
                        base_y = base_y[valid_base]
                        if len(base_x) < 2:
                            ax_ratio.axis('off')
                        else:
                            sort_idx = np.argsort(base_x)
                            bx = base_x[sort_idx]
                            by = base_y[sort_idx]

                            for name, (xvals, yvals) in ratio_cache.items():
                                if name == str(baseline):
                                    continue
                                xs = np.array(xvals, dtype=float)
                                ys = np.array(yvals, dtype=float)
                                valid = np.isfinite(xs) & np.isfinite(ys)
                                xs = xs[valid]
                                ys = ys[valid]
                                if len(xs) < 2:
                                    continue
                                in_range = (xs >= float(np.nanmin(bx))) & (xs <= float(np.nanmax(bx)))
                                xs = xs[in_range]
                                ys = ys[in_range]
                                if len(xs) < 2:
                                    continue
                                by_interp = np.interp(xs, bx, by)
                                denom = np.where(np.abs(by_interp) > 0, by_interp, np.nan)
                                ratio = ys / denom

                                ax_ratio.plot(
                                    xs,
                                    ratio,
                                    'o-',
                                    linewidth=1.6,
                                    markersize=4,
                                    color=geom_color.get(name, None),
                                )

                            ax_ratio.axhline(1.0, color='0.3', linewidth=1.0, linestyle='--', alpha=0.8)
                            ax_ratio.set_ylabel('ratio', fontsize=9)
                            ax_ratio.tick_params(axis='both', labelsize=8)

                if not any_series:
                    ax.text(
                        0.5,
                        0.5,
                        f"{plot_type}: no data available",
                        ha='center',
                        va='center',
                        transform=ax.transAxes,
                    )

                # Titles/labels similar to _create_plot.
                if plot_type == self.PLOT_LOSS:
                    ax.set_title(f"Loss (Iteration {iteration})")
                    ax.set_xlabel("Iteration")
                    ax.set_ylabel("Loss")
                    if loss_type == 'rbf' and any_series:
                        ax.set_yscale('log')
                elif plot_type == self.PLOT_UW_LOSS:
                    ax.set_title(f"(unweighted) Loss (Iteration {iteration})")
                    ax.set_xlabel("Iteration")
                    ax.set_ylabel("Loss")
                    if loss_type == 'rbf' and any_series:
                        ax.set_yscale('log')
                elif plot_type == self.PLOT_SNR_HISTORY:
                    ax.set_title("Total Signal-to-Noise Ratio")
                    ax.set_xlabel("Iteration")
                    ax.set_ylabel("SNR")
                elif plot_type == self.PLOT_LLR_HISTORY:
                    ax.set_title("Mean Log-Likelihood Ratio")
                    ax.set_xlabel("Iteration")
                    ax.set_ylabel("LLR")
                elif plot_type == self.PLOT_PARAM_1D:
                    ax.set_title("SNR vs Parameter")
                    ax.set_xlabel("Parameter")
                    ax.set_ylabel("SNR")
                elif plot_type == self.PLOT_ANGULAR_RESOLUTION:
                    ax.set_title('Angular Resolution History')
                    ax.set_xlabel('Iteration')
                    ax.set_ylabel('Angular Resolution (degrees)')
                    ax.grid(True, alpha=0.3)
                elif plot_type == self.PLOT_ENERGY_RESOLUTION:
                    ax.set_title('Energy Resolution History')
                    ax.set_xlabel('Iteration')
                    ax.set_ylabel('Energy Resolution [GeV]')
                    ax.grid(True, alpha=0.3)
                elif plot_type == self.PLOT_POINTSOURCE_FOM:
                    ax.set_title('Pointsource FoM History')
                    ax.set_xlabel('Iteration')
                    ax.set_ylabel('Pointsource FoM')
                    ax.grid(True, alpha=0.3)
                    if payload.get('ps_fom_logy', False):
                        ax.set_yscale('log')
                elif plot_type == self.PLOT_FLUX_LIKELIHOOD_SCAN:
                    if 'name' in scan_meta:
                        self._likelihood_scan_axes(ax, scan_meta['name'], scan_meta['has_value'], scan_meta['nsigma'])
                        ax.plot([], [], color='gray', linestyle='--', label='others fixed')
                    else:
                        ax.text(0.5, 0.5, "Likelihood scan not available\n(needs 'analysis_fisher_matrix')",
                                ha='center', va='center', transform=ax.transAxes)
                elif plot_type == self.PLOT_FLUX_VARIANCE_HISTORY:
                    ax.set_title('Flux Parameter Variance History')
                    ax.set_xlabel('Iteration')
                    ax.set_ylabel(r'Combined flux error  $\sum_p \sigma_p$')
                    ax.grid(True, alpha=0.3)
                elif plot_type == self.PLOT_ANGULAR_RESOLUTION_VS_ZENITH:
                    ax.set_title('Angular FOM vs Zenith' if any_fom_series else 'Angular Resolution vs Zenith')
                    ax.set_xlabel('Zenith Angle (degrees)')
                    ax.set_ylabel('FOM (rad$^{-1}$)' if any_fom_series else 'Angular Resolution (radians)')
                    ax.grid(True, alpha=0.3)
                    if overlay_resolution_logy:
                        ax.set_yscale('log')
                    if not any_fom_series:
                        try:
                            ax2 = ax.twinx()
                            ax2.set_ylabel('Angular Resolution (degrees)')
                            ax2.set_yscale(ax.get_yscale())
                            y0, y1 = ax.get_ylim()
                            ax2.set_ylim(np.rad2deg(y0), np.rad2deg(y1))
                            ax2.tick_params(axis='y')
                        except Exception:
                            pass
                elif plot_type == self.PLOT_ANGULAR_RESOLUTION_VS_ENERGY:
                    ax.set_title('Angular FOM vs log$_{10}$(Energy)' if any_fom_series else 'Angular Resolution vs log$_{10}$(Energy)')
                    ax.set_xlabel('log$_{10}$(Energy / GeV)')
                    ax.set_ylabel('FOM (rad$^{-1}$)' if any_fom_series else 'Angular Resolution (radians)')
                    ax.grid(True, alpha=0.3)
                    if overlay_resolution_logy:
                        ax.set_yscale('log')
                    if not any_fom_series:
                        try:
                            ax2 = ax.twinx()
                            ax2.set_ylabel('Angular Resolution (degrees)')
                            ax2.set_yscale(ax.get_yscale())
                            y0, y1 = ax.get_ylim()
                            ax2.set_ylim(np.rad2deg(y0), np.rad2deg(y1))
                            ax2.tick_params(axis='y')
                        except Exception:
                            pass
                elif plot_type == self.PLOT_ENERGY_RESOLUTION_VS_ENERGY:
                    ax.set_title('Energy FOM vs Energy' if any_fom_series else 'Energy Resolution vs Energy')
                    ax.set_xlabel('Energy (GeV)')
                    if any_fom_series:
                        ax.set_ylabel('FOM (resolution$^{-1}$)')
                    else:
                        ax.set_ylabel(r'$\sigma_E / E$' if energy_res_relative else 'Energy Resolution (GeV)')
                    ax.grid(True, alpha=0.3, which='both')
                    ax.set_xscale('log')
                    if overlay_resolution_logy:
                        ax.set_yscale('log')
                elif plot_type == self.PLOT_POINTSOURCE_FOM_VS_ENERGY:
                    ax.set_title('Pointsource FoM vs log$_{10}$(Energy)')
                    ax.set_xlabel('log$_{10}$(Energy / GeV)')
                    ax.set_ylabel('Pointsource FoM')
                    ax.grid(True, alpha=0.3)
                    if overlay_resolution_logy:
                        ax.set_yscale('log')
                elif plot_type == self.PLOT_EFFECTIVE_AREA_VS_ENERGY:
                    ax.set_title('Effective Area vs log$_{10}$(Energy)')
                    ax.set_xlabel('log$_{10}$(Energy / GeV)')
                    ax.set_ylabel('Effective Area (m$^2$)')
                    ax.grid(True, alpha=0.3)
                    if overlay_resolution_logy:
                        ax.set_yscale('log')
                elif plot_type == self.PLOT_LOSS_COMPONENTS:
                    ax.set_title('Loss Components')
                    ax.set_xlabel('Iteration')
                    ax.set_ylabel('Loss Value')
                    ax.grid(True, alpha=0.3)
                elif plot_type == self.PLOT_UW_LOSS_COMPONENTS:
                    ax.set_title('Unweighted Loss Components')
                    ax.set_xlabel('Iteration')
                    ax.set_ylabel('Loss Value')
                    ax.grid(True, alpha=0.3)
                elif plot_type == self.PLOT_ALM_MU:
                    ax.set_title('ALM Penalty Parameters (μ) History')
                    ax.set_xlabel('Iteration')
                    ax.set_ylabel('μ (Penalty Parameter)')
                    ax.grid(True, alpha=0.3)
                    if any_series:
                        ax.set_yscale('log')
                elif plot_type == self.PLOT_ALM_LAMBDA:
                    ax.set_title('ALM Lagrange Multipliers (λ) History')
                    ax.set_xlabel('Iteration')
                    ax.set_ylabel('λ (Lagrange Multiplier)')
                    ax.grid(True, alpha=0.3)

                # In ratio mode we use a shared-x two-row layout; the x-label should live
                # on the bottom axis (ratio subplot) to avoid being hidden/overlapping.
                if ax_ratio is not None:
                    try:
                        if bool(getattr(ax_ratio, 'axison', True)):
                            xlabel = ax.get_xlabel()
                            if isinstance(xlabel, str) and xlabel.strip():
                                ax_ratio.set_xlabel(xlabel)
                                ax.set_xlabel('')
                    except Exception:
                        pass

                if any_series:
                    ax.legend(fontsize=8)

                try:
                    fig.tight_layout()
                except Exception:
                    pass
                for ax3d in fig.axes:
                    if getattr(ax3d, 'name', '') == '3d':
                        shift_left = float(getattr(ax3d, '_plot3d_shift_left', 0.0))
                        if shift_left != 0.0:
                            pos = ax3d.get_position()
                            ax3d.set_position([pos.x0 - shift_left, pos.y0, pos.width, pos.height])
                plt.show()
                continue

            # Everything else: one subplot per geometry.
            # Keep up to 3 geometries per row; don't allocate empty 3rd column for 1-2 geometries.
            ncols = 3 if n_geoms >= 3 else int(n_geoms)
            ncols = max(1, int(ncols))
            nrows = (n_geoms + ncols - 1) // ncols


            # Everything else: one subplot per geometry.
            # Keep up to 3 geometries per row; don't allocate empty 3rd column for 1-2 geometries.
            ncols = 3 if n_geoms >= 3 else int(n_geoms)
            ncols = max(1, int(ncols))
            nrows = (n_geoms + ncols - 1) // ncols
            nrows = max(1, int(nrows))
            fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows), squeeze=False)
            axes_flat = axes.flatten()

            for idx, (geom_name, payload) in enumerate(geom_items):
                ax = axes_flat[idx]
                payload = dict(payload)
                payload.update(shared_kwargs)

                per_iter = payload.get('iteration', iteration)
                per_slice_res = payload.get('slice_res', slice_res)
                per_multi_slice = payload.get('multi_slice', multi_slice)
                per_loss_type = payload.get('loss_type', loss_type)

                points = payload.get('points', payload.get('points_3d', None))
                loss_history = payload.get('loss_history', None)
                string_indices = payload.get('string_indices', None)
                points_per_string_list = payload.get('points_per_string_list', None)
                string_xy = payload.get('string_xy', None)

                # Avoid passing base args twice via **payload.
                base_keys = {
                    'iteration',
                    'points',
                    'points_3d',
                    'loss_history',
                    'string_indices',
                    'points_per_string_list',
                    'string_xy',
                    'slice_res',
                    'multi_slice',
                    'loss_type',
                    'plot_types',
                    'make_gif',
                }
                extra = {k: v for k, v in payload.items() if k not in base_keys}

                self._create_plot(
                    plot_type=plot_type,
                    ax=ax,
                    fig=fig,
                    iteration=per_iter,
                    points=points,
                    loss_history=loss_history,
                    string_indices=string_indices,
                    points_per_string_list=points_per_string_list,
                    string_xy=string_xy,
                    slice_res=per_slice_res,
                    multi_slice=per_multi_slice,
                    loss_type=per_loss_type,
                    **extra,
                )

                # Some plot types (3D) swap axes; grab the most recently created axis.
                ax_label = ax
                if plot_type == self.PLOT_3D_POINTS and len(fig.axes) > 0:
                    ax_label = fig.axes[-1]

                # Always annotate geometry name on per-geometry subplots.
                try:
                    ax_label.text(
                        0.02,
                        0.98,
                        str(geom_name),
                        transform=ax_label.transAxes,
                        ha='left',
                        va='top',
                        fontsize=9,
                        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.7, edgecolor='none'),
                    )
                except Exception:
                    pass

            # Hide unused axes (if any)
            for j in range(n_geoms, nrows * ncols):
                try:
                    axes_flat[j].axis('off')
                except Exception:
                    pass

            try:
                fig.tight_layout()
            except Exception:
                pass
            for ax3d in fig.axes:
                if getattr(ax3d, 'name', '') == '3d':
                    shift_left = float(getattr(ax3d, '_plot3d_shift_left', 0.0))
                    if shift_left != 0.0:
                        pos = ax3d.get_position()
                        ax3d.set_position([pos.x0 - shift_left, pos.y0, pos.width, pos.height])
            plt.show()
    
    def _create_plot(self, 
                   plot_type: str, 
                   ax: plt.Axes, 
                   fig: plt.Figure, 
                   iteration: int, 
                   points: torch.Tensor = None,
                   points_3d: torch.Tensor = None,
                   loss_history: List[float] = None, 
                   string_indices: Optional[List[int]] = None, 
                   points_per_string_list: Optional[List[int]] = None, 
                   string_xy: Optional[torch.Tensor] = None,
                   slice_res: int = 50, 
                   multi_slice: bool = False, 
                   loss_type: str = 'rbf',
                   **kwargs) -> None:
        """
        Create a specific type of plot on the given axes.
        
        Parameters:
        -----------
        plot_type : str
            Type of plot to create.
        ax : plt.Axes
            Matplotlib axes to draw on.
        fig : plt.Figure
            Matplotlib figure containing the axes.
        iteration : int
            Current iteration number.
        points_3d : torch.Tensor
            3D points to visualize.
        loss_history : list
            History of loss values.
        string_indices : list or None
            String index for each point.
        points_per_string_list : list or None
            Number of points on each string.
        string_xy : torch.Tensor or None
            XY positions of strings.
        slice_res : int
            Resolution for visualization slices.
        multi_slice : bool
            Whether to use multiple slices for visualization.
        loss_type : str
            Type of loss function used.
        kwargs : dict
            Additional keyword arguments for specific plot types.
        """
        # Backwards-compat: allow callers to pass `points_3d`.
        if points is None and points_3d is not None:
            points = points_3d

        # Safely handle torch tensor inputs by cloning and detaching them
        points = self._safe_tensor_convert(points)
        string_xy = self._safe_tensor_convert(string_xy)
        string_indices = self._safe_tensor_convert(string_indices)
        points_per_string_list = self._safe_tensor_convert(points_per_string_list)

        # Normalize common index/count containers to CPU-native types for plotting.
        if torch.is_tensor(string_indices):
            string_indices = string_indices.detach().cpu().long().tolist()
        elif isinstance(string_indices, np.ndarray):
            string_indices = string_indices.astype(np.int64).tolist()

        if torch.is_tensor(points_per_string_list):
            points_per_string_list = points_per_string_list.detach().cpu().numpy()
        elif points_per_string_list is not None and not isinstance(points_per_string_list, np.ndarray):
            points_per_string_list = np.asarray(points_per_string_list)

        if points_per_string_list is not None:
            points_per_string_list = np.asarray(points_per_string_list).reshape(-1)
            if points_per_string_list.dtype.kind not in ('i', 'u'):
                points_per_string_list = np.rint(points_per_string_list).astype(np.int64)
            else:
                points_per_string_list = points_per_string_list.astype(np.int64, copy=False)
            points_per_string_list = np.clip(points_per_string_list, 0, None)

        if kwargs.get('string_weights') is not None:    
            kwargs['string_weights'] = torch.sigmoid(kwargs['string_weights'].clone())
        # Handle potential torch tensors in common kwargs
        tensor_kwargs = ['string_weights', 'signal_funcs', 'background_funcs', 'test_points', 
                        'llr_per_string', 'signal_llr_per_string', 'background_llr_per_string',
                        'signal_yield_per_string', 'snr_per_string', 'fisher_info_per_string',
                        'local_string_repulsion_penalty_per_string',
                        'local_string_repulsion_penalty_per_cjb',
                        'cjb_rov_penalty_per_string', 'cjb_rov_least_blocked_angle_per_string']
        for key in tensor_kwargs:
            if key in kwargs and kwargs.get(key) is not None:
                kwargs[key] = self._safe_tensor_convert(kwargs[key])
        
        # Convert points to numpy for plotting
        points_xyz = points.clone().detach().cpu().numpy()
        geometry_type = kwargs.get('geometry_type', None) # Get geometry_type from kwargs
        
        # Extract zoom_range parameter for contour plots
        zoom_range = kwargs.get('zoom_range', None)

        # If any string lies outside the nominal domain, expand the plotted half-domain
        # just enough to include it (with a small margin) rather than silently clipping
        # strings out of view. Only kicks in when no explicit zoom_range was requested -
        # an explicit zoom_range is a deliberate user choice and is left untouched.
        # String point sizes are shrunk proportionally (via string_size_scale) so plots
        # stay visually consistent with the un-expanded domain when nothing is out of bounds.
        string_size_scale = 1.0
        effective_half_domain = self.half_domain
        if zoom_range is None and string_xy is not None:
            string_xy_np = string_xy.detach().cpu().numpy() if torch.is_tensor(string_xy) else np.asarray(string_xy)
            cjb_xy_for_domain = self._get_cjb_plot_data(kwargs)[0] if self._cjbs_shown(plot_type, kwargs) else None
            if cjb_xy_for_domain is not None:
                string_xy_np = np.concatenate([string_xy_np.reshape(-1, 2), cjb_xy_for_domain], axis=0)
            if string_xy_np.size > 0:
                max_abs_coord = float(np.max(np.abs(string_xy_np)))
                if np.isfinite(max_abs_coord) and max_abs_coord > self.half_domain:
                    effective_half_domain = max_abs_coord * 1.05  # small margin so edge strings aren't flush with the border
                    string_size_scale = self.half_domain / effective_half_domain

        # Helper function to set axis limits based on zoom_range or default (possibly expanded) domain
        def set_axis_limits(ax_obj):
            if zoom_range is not None:
                ax_obj.set_xlim(-zoom_range, zoom_range)
                ax_obj.set_ylim(-zoom_range, zoom_range)
            else:
                ax_obj.set_xlim(-effective_half_domain, effective_half_domain)
                ax_obj.set_ylim(-effective_half_domain, effective_half_domain)
        
        # Create the requested plot type
        if plot_type == self.PLOT_LOSS:
            # Loss history plot
            ax.plot(loss_history)
            ax.set_title(f"Loss (Iteration {iteration})")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Loss")
            if loss_type == 'rbf' or np.all(np.array(loss_history) > 0):    
                ax.set_yscale('log')
        
        elif plot_type == self.PLOT_UW_LOSS:
            ax.plot(loss_history)
            ax.set_title(f"(unweighted) Loss (Iteration {iteration})")
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Loss")
            if loss_type == 'rbf':
                ax.set_yscale('log')
            
        elif plot_type == self.PLOT_SNR_HISTORY:
            # SNR history plot
            snr_history = kwargs.get('snr_history', None)
            if snr_history is not None:
                ax.plot(snr_history)
                ax.set_title(f"Total Signal-to-Noise Ratio")
                ax.set_xlabel("Iteration")
                ax.set_ylabel("SNR")
            else:
                ax.text(0.5, 0.5, "SNR history not available", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_LLR_HISTORY:
            # LLR history plot
            llr_history = kwargs.get('llr_history', None)
            if llr_history is not None:
                llr_history = np.array(llr_history)/len(points)
                ax.plot(llr_history)
                ax.set_title(f"Mean Log-Likelihood Ratio")
                ax.set_xlabel("Iteration")
                ax.set_ylabel("LLR")
            else:
                ax.text(0.5, 0.5, "LLR history not available", 
                      ha='center', va='center', transform=ax.transAxes)
                
        elif plot_type == self.PLOT_3D_POINTS:
            # 3D visualization of points
            fig.delaxes(ax)  # Remove the current axis
            ax = fig.add_subplot(ax.get_subplotspec(), projection='3d')
            # Store desired shift and apply it after tight_layout so it is not reset.
            ax._plot3d_shift_left = float(kwargs.get('plot_3d_shift_left', 0.03))
            
            # Get string weights for alpha transparency
            string_weights = kwargs.get('string_weights', None)
            
            if string_indices is not None:
                # print("string_indices:", string_indices)
                # Color by string index for string-based methods
                unique_strings = np.unique(string_indices)
                string_colors = plt.cm.rainbow(np.linspace(0, 1, unique_strings.size))
                # Map each point to its string's color
                colors = np.array([string_colors[idx] for idx in unique_strings])
                
                # Calculate alpha values based on string weights
                if string_weights is not None:
                    
                    # Convert string weights to point-wise alpha values
                    alpha_values = np.array([string_weights[idx] for idx in unique_strings])
                    # Apply sigmoid to convert to [0,1] range if not already
                    # alpha_values = 1 / (1 + np.exp(-alpha_values)) if np.any(alpha_values < 0) or np.any(alpha_values > 1) else alpha_values
                    # alpha_values = torch.nn.functional.softplus(torch.tensor(alpha_values)).detach().cpu().numpy()  # Apply softplus for smoothness
                    # Ensure minimum visibility
                    alpha_values = np.clip(alpha_values, 0.05, 1.0)
                else:
                    alpha_values = 0.8

                # Size markers by both global density and per-string population.
                # Dense scenes get smaller points; larger strings get slightly larger markers.
                n_total_points = max(1, int(len(points_xyz)))
                n_strings = max(1, int(len(points_per_string_list)))
                base_size = 1800.0 / (n_total_points ** 0.55)
                base_size *= (80.0 / (n_strings + 10.0)) ** 0.25
                base_size = float(np.clip(base_size, 3.0, 24.0))

                string_counts = np.asarray(points_per_string_list, dtype=np.float64)
                mean_count = max(1.0, float(np.mean(np.clip(string_counts, 1.0, None))))
                per_string_scale = np.sqrt(np.clip(string_counts, 1.0, None) / mean_count)
                per_string_sizes = np.clip(base_size * (0.75 + 0.45 * per_string_scale), 2.0, 32.0)
                    
                full_colors = []
                full_alphas = []
                full_sizes = []
                # print("Points per string list:", points_per_string_list)
                for string_num, num_points in enumerate(points_per_string_list):
                    count_i = int(num_points)
                    full_colors.extend([colors[string_num]] * count_i)
                    full_sizes.extend([float(per_string_sizes[string_num])] * count_i)
                    if string_weights is not None:
                        full_alphas.extend([alpha_values[string_num]] * count_i)
                    
                marker_sizes = full_sizes if len(full_sizes) == n_total_points else base_size
                
                ax.scatter(points_xyz[:, 0], points_xyz[:, 1], points_xyz[:, 2], 
                          c=full_colors, s=marker_sizes, alpha=full_alphas if string_weights is not None else 0.8)
                
                if string_xy is not None:
                    # Draw vertical lines for strings with alpha based on string weights
                    xy_np = string_xy.clone().detach().cpu().numpy()
                    for i, (x, y) in enumerate(xy_np):
                        line_alpha = string_weights[i] if string_weights is not None else 0.3
                        # Apply sigmoid if needed
                        if string_weights is not None:
                            line_alpha = np.clip(line_alpha, 0.1, 1.0)  # Ensure minimum visibility
                            # line_alpha = 1 / (1 + np.exp(-line_alpha)) if line_alpha < 0 or line_alpha > 1 else line_alpha
                            # line_alpha = max(0.1, line_alpha)  # Minimum visibility
                        ax.plot([x, x], [y, y], [-self.half_domain, self.half_domain], 
                               color=string_colors[i], alpha=line_alpha, linestyle='--')
            else:
                # Color by z-coordinate for non-string methods
                n_total_points = max(1, int(len(points_xyz)))
                marker_size = float(np.clip(1800.0 / (n_total_points ** 0.55), 3.0, 24.0))
                ax.scatter(points_xyz[:, 0], points_xyz[:, 1], points_xyz[:, 2], 
                          c=points_xyz[:, 2], cmap='rainbow', s=marker_size, alpha=0.8)
            
            title_line1 = f"Optimized Points: {len(points_xyz)} total"
            if geometry_type:
                title_line2 = f"Geometry: {geometry_type}"
                ax.set_title(f"{title_line1}\n{title_line2}")
            else:
                ax.set_title(title_line1)

            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            ax.set_xlim(-self.half_domain, self.half_domain)
            ax.set_ylim(-self.half_domain, self.half_domain)
            ax.set_zlim(-self.half_domain, self.half_domain)
            # Adjust box aspect ratio
            # ax.set_box_aspect(None, zoom=0.85)
            
            # # For 3D plots in the 3rd column, reduce spacing by allowing overlap with adjacent plots
            # if ax.get_subplotspec().get_position(fig).x0 > 0.6:  # If in 3rd column
            #     # Instead of manually setting position, use figure-level layout adjustments
                
            #     # Ensure this 3D plot is drawn on top of any overlapped content
            #     ax.set_zorder(10)  # Higher zorder means it's drawn on top
                
            #     # Make the background of this plot transparent to see overlapped content
            #     ax.patch.set_alpha(0.0)
                
            #     # Adjust the right side padding of the figure to allow the plot to extend
            #     # This effectively allows the 3D plot to use more horizontal space
            #     right_padding = 0.05  # Reduced right padding
                
            #     # Apply tight layout with custom padding
            #     # The small right padding allows 3D plots to extend further left
            #     fig.subplots_adjust(right=1-right_padding, wspace=0.1)
                
            #     # For the specific 3D plot, we can adjust its own margins
            #     for spine in ax.spines.values():
            #         spine.set_linewidth(0.5)  # Thinner borders
                
            #     # Move axis labels closer to the plot
            #     ax.tick_params(pad=2)
            
        elif plot_type == self.PLOT_STRING_XY:
            # String positions in XY plane
            if string_xy is not None:
                xy_np = string_xy.clone().detach().cpu().numpy()
                string_weights = kwargs.get('string_weights', None)
                weight_threshold = kwargs.get('weight_threshold', 0.7)
                max_radius = kwargs.get('max_radius', None)
                draw_radius = kwargs.get('draw_radius', False)
                draw_weighted_cylinder = kwargs.get('draw_weighted_cylinder', False)
                
                # Create colormap based on number of points per string
                if points_per_string_list is not None:
                    cmap = plt.cm.viridis
                    norm = Normalize(vmin=min(points_per_string_list), 
                                    vmax=max(points_per_string_list))
                    points_per_string_arr = np.asarray(points_per_string_list)
                    active_mask = points_per_string_arr > 0
                    xy_active = xy_np[active_mask]
                    points_active = points_per_string_arr[active_mask]
                    
                    # Calculate alpha values based on string weights
                    if string_weights is not None:
                        # Apply sigmoid to convert to [0,1] range if not already
                        # print("String weights:", string_weights)
                        string_weight_vals = np.array([string_weights[idx] for idx in string_indices])
                        # if np.any(alpha_vals < 0) or np.any(alpha_vals > 1):
                        #     alpha_vals = 1 / (1 + np.exp(-alpha_vals))
                        # alpha_vals = torch.nn.functional.softplus(torch.tensor(alpha_vals)).detach().cpu().numpy()  # Apply softplus for smoothness
                        # Ensure minimum visibility and filter active strings
                        alpha_vals = np.clip(string_weight_vals[active_mask], 0.05, 1.0)
                        # Handle NaN values if they exist
                        if np.any(np.isnan(alpha_vals)):
                            alpha_vals = np.nan_to_num(alpha_vals, nan=0.5)
                        # print("Alpha values:", alpha_vals)
                        # active_mask = np.array(points_per_string_list) > 0
                        # alpha_vals = alpha_vals[active_mask] if len(alpha_vals) == len(points_per_string_list) else [0.8] * sum(active_mask)
                        weight_mask = string_weight_vals[active_mask] >= weight_threshold
                        # weight_mask = np.array([True]*len(alpha_vals))
                    else:
                        alpha_vals = np.full(len(xy_active), 0.8, dtype=float)
                        weight_mask = np.ones(len(xy_active), dtype=bool)
                    
                    
                    
                    # Plot strings with size proportional to number of points and alpha based on weights
                    if np.any(weight_mask):    
                        xy_weighted = xy_active[weight_mask]
                        points_weighted = points_active[weight_mask]
                        sc = ax.scatter(
                            xy_weighted[:, 0],
                            xy_weighted[:, 1],
                            s=min([40, 30 * 200 / max(1, len(xy_weighted))]) * string_size_scale,
                            c=points_weighted,
                            cmap=cmap,
                            alpha=alpha_vals[weight_mask],
                            norm=norm
                        )
                    
                        # Add a colorbar to show the mapping from color to number of points
                        cbar = fig.colorbar(sc, ax=ax)
                        cbar.set_label('Number of points on string')
                else:
                    # Basic scatter plot with alpha based on string weights
                    if string_weights is not None:
                        alpha_vals = np.array([string_weights[idx] for idx in string_indices])
                        # if np.any(alpha_vals < 0) or np.any(alpha_vals > 1):
                        #     alpha_vals = 1 / (1 + np.exp(-alpha_vals))
                        # alpha_vals = torch.nn.functional.softplus(torch.tensor(alpha_vals)).detach().cpu().numpy()
                        alpha_vals = np.clip(alpha_vals, 0.05, 1.0)
                        weight_mask = np.array([string_weights[idx] >= weight_threshold for idx in string_indices])
                    else:
                        alpha_vals = np.full(len(xy_np), 0.8, dtype=float)
                        weight_mask = np.array([True]*len(xy_np))

                    if np.any(weight_mask):
                        ax.scatter(xy_np[:, 0][weight_mask], xy_np[:, 1][weight_mask], s=min([40,30*200/len(xy_np[weight_mask])]) * string_size_scale, alpha=alpha_vals[weight_mask])

                # Opt-in CJBs (`string_xy_show_cjbs=True`), in a fixed color since the
                # string colormap here encodes points per string.
                if self._cjbs_shown(plot_type, kwargs):
                    cjb_xy_np, cjb_probs_np = self._get_cjb_plot_data(kwargs)
                    if cjb_xy_np is not None:
                        self._draw_cjbs(ax, kwargs, xy_np, cjb_xy_np, cjb_probs_np,
                                        min([40, 30 * 200 / len(xy_np)]) * string_size_scale,
                                        color=kwargs.get('cjb_color', 'tab:red'))

                set_axis_limits(ax)
                ax.set_title('String Positions in XY Plane')
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                
                # Draw radius circle around origin if requested
                if draw_radius and max_radius is not None:
                    circle = plt.Circle((0, 0), max_radius, color='blue', fill=False,
                                       linewidth=5, linestyle='--', alpha=0.2)
                    ax.add_patch(circle)
                    # ax.legend()

                # Draw the N-fold slice (wedge) boundaries, if this is an
                # N-fold symmetric geometry.
                self._draw_slice_lines(ax, xy_np, **kwargs)

                # Draw weighted bounding cylinder overlay if requested.
                if draw_weighted_cylinder:
                    cyl_center = kwargs.get('weighted_bounding_cylinder_center', kwargs.get('bounding_cylinder_center', None))
                    cyl_radius = kwargs.get('weighted_bounding_cylinder_radius', kwargs.get('bounding_cylinder_radius', None))
                    # print("Cylinder center:", cyl_center)
                    # print("Cylinder radius:", cyl_radius)

                    if cyl_center is not None and cyl_radius is not None:
                        if torch.is_tensor(cyl_center):
                            cyl_center_np = cyl_center.detach().cpu().numpy().reshape(-1)
                        else:
                            cyl_center_np = np.asarray(cyl_center).reshape(-1)

                        if torch.is_tensor(cyl_radius):
                            cyl_radius_val = float(cyl_radius.detach().cpu().reshape(-1)[0].item())
                        else:
                            cyl_radius_arr = np.asarray(cyl_radius).reshape(-1)
                            cyl_radius_val = float(cyl_radius_arr[0])

                        if cyl_center_np.shape[0] >= 2 and np.isfinite(cyl_radius_val) and cyl_radius_val > 0:
                            weighted_circle = plt.Circle(
                                (float(cyl_center_np[0]), float(cyl_center_np[1])),
                                cyl_radius_val,
                                color='orange',
                                fill=False,
                                linewidth=2,
                                linestyle='-',
                                alpha=0.9,
                            )
                            ax.add_patch(weighted_circle)
                            ax.scatter(
                                [float(cyl_center_np[0])],
                                [float(cyl_center_np[1])],
                                c='orange',
                                s=30,
                                marker='x',
                                linewidths=1.5,
                                alpha=0.9,
                            )
                
            else:
                ax.text(0.5, 0.5, "String XY data not available", 
                      ha='center', va='center', transform=ax.transAxes)
                
        elif plot_type == self.PLOT_STRING_XY_ROV_PENALTY:
            # String positions in XY plane colored by ROV penalty per string
            if string_xy is not None:
                xy_np = string_xy.clone().detach().cpu().numpy()
                rov_penalty_per_string = kwargs.get('rov_penalty_per_string', None)
                rov_least_blocked_angle_per_string = kwargs.get('rov_least_blocked_angle_per_string', None)
                string_weights = kwargs.get('string_weights', None)
                draw_rov_safe_space_on_violations = bool(kwargs.get('rov_draw_safe_space_on_violations', False))
                draw_rov_safe_space_active_only = bool(kwargs.get('rov_draw_safe_space_active_only', False))
                draw_rov_safe_space_union = bool(kwargs.get('rov_draw_safe_space_union', False))
                rov_union_per_space_colors = bool(kwargs.get('rov_union_per_space_colors', False))
                rov_safe_space_one_fold_only = bool(kwargs.get('rov_safe_space_one_fold_only', False))
                weight_threshold = kwargs.get('weight_threshold', 0.7)
                if rov_penalty_per_string is not None:
                    # Convert ROV penalty per string to numpy
                    if torch.is_tensor(rov_penalty_per_string):
                        rov_penalty_np = rov_penalty_per_string.clone().detach().cpu().numpy()
                    else:
                        rov_penalty_np = np.array(rov_penalty_per_string)
                    # Optional CJBs (treated like strings by ROVPenalty). The loss
                    # normalises per-object values by the TOTAL count (strings + CJBs),
                    # so undo that normalisation with the same total here.
                    cjb_xy_np, cjb_probs_np = self._get_cjb_plot_data(kwargs)
                    n_total = len(xy_np) + (0 if cjb_xy_np is None else cjb_xy_np.shape[0])
                    rov_penalty_np = np.asarray(rov_penalty_np, dtype=float) * n_total
                    if not self._cjbs_shown(plot_type, kwargs):
                        cjb_xy_np, cjb_probs_np = None, None  # hidden, but still counted in n_total above
                    n_cjbs = 0 if cjb_xy_np is None else cjb_xy_np.shape[0]

                    cjb_rov_penalty_np = None
                    cjb_rov_angles_np = None
                    cjb_active_mask = None
                    if n_cjbs > 0:
                        cjb_active_mask = cjb_probs_np >= weight_threshold
                        cjb_rov_penalty_np = self._to_numpy_or_none(kwargs.get('cjb_rov_penalty_per_string', None))
                        if cjb_rov_penalty_np is not None:
                            cjb_rov_penalty_np = cjb_rov_penalty_np.reshape(-1).astype(float)
                            if cjb_rov_penalty_np.shape[0] != n_cjbs:
                                cjb_rov_penalty_np = None
                            else:
                                cjb_rov_penalty_np = cjb_rov_penalty_np * n_total
                        cjb_rov_angles_np = self._to_numpy_or_none(kwargs.get('cjb_rov_least_blocked_angle_per_string', None))
                        if cjb_rov_angles_np is not None:
                            cjb_rov_angles_np = cjb_rov_angles_np.reshape(-1).astype(float)
                            if cjb_rov_angles_np.shape[0] != n_cjbs:
                                cjb_rov_angles_np = None

                    # Active-string mask (weight >= threshold), matching the
                    # convention used by the other string_xy plots.
                    active_mask = None
                    if string_weights is not None:
                        string_weights_np = np.array(
                            [string_weights[idx] for idx in range(len(xy_np))]
                        )
                        active_mask = string_weights_np >= weight_threshold

                    # Optionally draw the per-string ROV safe-space corridor for
                    # strings with a (displayed) violation >= 1, oriented by the
                    # least-blocked angle. When `rov_draw_safe_space_active_only`
                    # is set, this is further restricted to active strings only.
                    rov_angles_np = None
                    if rov_least_blocked_angle_per_string is not None:
                        if torch.is_tensor(rov_least_blocked_angle_per_string):
                            rov_angles_np = rov_least_blocked_angle_per_string.detach().cpu().numpy()
                        else:
                            rov_angles_np = np.array(rov_least_blocked_angle_per_string)
                        if rov_angles_np.shape[0] != xy_np.shape[0]:
                            rov_angles_np = None

                    rov_penalty_func = kwargs.get('rov_penalty_func', None) or kwargs.get('rov_penalty', None)

                    if draw_rov_safe_space_on_violations:
                        if rov_penalty_func is not None and rov_angles_np is not None:
                            violation_mask = rov_penalty_np >= weight_threshold
                            if draw_rov_safe_space_active_only and active_mask is not None:
                                violation_mask = violation_mask & active_mask
                            viol_idx = np.where(violation_mask)[0]
                            viol_origins, viol_angles, viol_idx_expanded = xy_np[viol_idx], rov_angles_np[viol_idx], viol_idx
                            if rov_safe_space_one_fold_only:
                                viol_origins, viol_angles, viol_idx_expanded = self._tile_rov_safe_spaces_across_folds(
                                    viol_origins, viol_angles, viol_idx_expanded, kwargs,
                                )
                            for origin_xy, angle_rad in zip(viol_origins, viol_angles):
                                self._draw_rov_safe_space_at_string(
                                    ax,
                                    origin_xy=origin_xy,
                                    angle_rad=angle_rad,
                                    rov_penalty=rov_penalty_func,
                                    zorder=1,
                                )

                        # CJB corridors: same violation rule. CJBs are not part of
                        # the string fold structure, so they are never fold-tiled.
                        if (rov_penalty_func is not None and cjb_rov_penalty_np is not None
                                and cjb_rov_angles_np is not None):
                            cjb_viol_mask = cjb_rov_penalty_np >= weight_threshold
                            if draw_rov_safe_space_active_only:
                                cjb_viol_mask = cjb_viol_mask & cjb_active_mask
                            for origin_xy, angle_rad in zip(cjb_xy_np[cjb_viol_mask], cjb_rov_angles_np[cjb_viol_mask]):
                                self._draw_rov_safe_space_at_string(
                                    ax,
                                    origin_xy=origin_xy,
                                    angle_rad=angle_rad,
                                    rov_penalty=rov_penalty_func,
                                    zorder=1,
                                )

                    # Optionally draw the unioned shape of all (active) strings'
                    # (and CJBs') best (least-blocked-angle) ROV safe spaces.
                    if draw_rov_safe_space_union:
                        if rov_penalty_func is not None and rov_angles_np is not None:
                            union_idx_mask = active_mask if active_mask is not None else np.ones(len(xy_np), dtype=bool)
                            union_idx = np.where(union_idx_mask)[0]
                            union_origins, union_angles, union_idx_expanded = xy_np[union_idx], rov_angles_np[union_idx], union_idx
                            if rov_safe_space_one_fold_only and union_idx.size > 0:
                                union_origins, union_angles, union_idx_expanded = self._tile_rov_safe_spaces_across_folds(
                                    union_origins, union_angles, union_idx_expanded, kwargs,
                                )
                            if cjb_rov_angles_np is not None and np.any(cjb_active_mask):
                                cjb_union_idx = np.where(cjb_active_mask)[0]
                                union_origins = np.concatenate(
                                    [np.asarray(union_origins, dtype=float).reshape(-1, 2), cjb_xy_np[cjb_union_idx]], axis=0)
                                union_angles = np.concatenate(
                                    [np.asarray(union_angles, dtype=float).reshape(-1), cjb_rov_angles_np[cjb_union_idx]], axis=0)
                                union_idx_expanded = np.concatenate(
                                    [np.asarray(union_idx_expanded, dtype=np.int64).reshape(-1),
                                     cjb_union_idx.astype(np.int64) + self._CJB_COLOR_INDEX_OFFSET], axis=0)
                            if len(union_origins) > 0:
                                self._draw_rov_safe_space_union(
                                    ax,
                                    origins_xy=union_origins,
                                    angles_rad=union_angles,
                                    rov_penalty=rov_penalty_func,
                                    zorder=1,
                                    per_space_colors=rov_union_per_space_colors,
                                    string_indices=union_idx_expanded,
                                )

                    # Use string weights for alpha transparency (no threshold filtering)
                    if string_weights is not None:
                        alpha_vals = np.array([string_weights[idx] for idx in string_indices])
                        # Clip to ensure minimum visibility and maximum opacity
                        alpha_vals = np.clip(alpha_vals, 0.05, 1.0)
                    else:
                        alpha_vals = 0.8
                    
                    # Create colormap for ROV penalty
                    cmap = plt.cm.RdYlGn_r  # Red for high penalty, green for low penalty
                    
                    # Normalize penalties for colormap (shared by strings and CJBs)
                    all_rov_vals = rov_penalty_np
                    if cjb_rov_penalty_np is not None:
                        all_rov_vals = np.concatenate([rov_penalty_np, cjb_rov_penalty_np])
                    vmin = np.min(all_rov_vals)
                    vmax = max(np.max(all_rov_vals), 1.0)
                    norm = Normalize(vmin=vmin, vmax=vmax)

                    # Plot strings colored by ROV penalty with alpha based on weights
                    string_marker_size = min([30, 50 * 200 / len(xy_np)]) * string_size_scale
                    sc = ax.scatter(
                        xy_np[:, 0],
                        xy_np[:, 1],
                        s=string_marker_size,
                        c=rov_penalty_np,
                        cmap=cmap,
                        norm=norm,
                        alpha=alpha_vals if isinstance(alpha_vals, np.ndarray) else alpha_vals,
                        edgecolors='black',
                        linewidths=0.1
                    )

                    if n_cjbs > 0:
                        self._draw_cjbs(ax, kwargs, xy_np, cjb_xy_np, cjb_probs_np, string_marker_size,
                                        values=cjb_rov_penalty_np, cmap=cmap, norm=norm)

                    # Add colorbar
                    cbar = fig.colorbar(sc, ax=ax)
                    cbar.set_label('ROV Penalty')

                    rov_penalty = kwargs.get('rov_penalty_func', None) or kwargs.get('rov_penalty', None)
                    if rov_penalty is not None:
                        self._draw_rov_safe_space(ax, rov_penalty, zoom_range=zoom_range, half_domain=effective_half_domain)

                    set_axis_limits(ax)
                    ax.set_title('ROV Penalty per String / CJB' if n_cjbs > 0 else 'ROV Penalty per String')
                    ax.set_xlabel('X')
                    ax.set_ylabel('Y')
                    self._draw_slice_lines(ax, xy_np, **kwargs)
                else:
                    ax.text(0.5, 0.5, "ROV penalty per string data not available", 
                          ha='center', va='center', transform=ax.transAxes)
            else:
                ax.text(0.5, 0.5, "String XY data not available", 
                      ha='center', va='center', transform=ax.transAxes)

        elif plot_type == self.PLOT_STRING_XY_LOCAL_STRING_REPULSION:
            # String positions in XY plane colored by local string repulsion per string
            if string_xy is not None:
                xy_np = string_xy.clone().detach().cpu().numpy()
                local_repulsion_per_string = kwargs.get('local_string_repulsion_penalty_per_string', None)
                string_weights = kwargs.get('string_weights', None)

                if local_repulsion_per_string is not None:
                    if torch.is_tensor(local_repulsion_per_string):
                        local_repulsion_np = local_repulsion_per_string.clone().detach().cpu().numpy()
                    else:
                        local_repulsion_np = np.array(local_repulsion_per_string)

                    if local_repulsion_np.shape[0] != xy_np.shape[0]:
                        ax.text(0.5, 0.5, "Repulsion/string count mismatch", 
                              ha='center', va='center', transform=ax.transAxes)
                    else:
                        if string_weights is not None:
                            alpha_vals = np.array([string_weights[idx] for idx in string_indices])
                            alpha_vals = np.clip(alpha_vals, 0.05, 1.0)
                        else:
                            alpha_vals = 0.8

                        # Optional CJBs (squares), colored by their own per-CJB repulsion.
                        cjb_xy_np, cjb_probs_np = (self._get_cjb_plot_data(kwargs)
                                                   if self._cjbs_shown(plot_type, kwargs) else (None, None))
                        n_cjbs = 0 if cjb_xy_np is None else cjb_xy_np.shape[0]
                        cjb_repulsion_np = None
                        if n_cjbs > 0:
                            cjb_repulsion_np = self._to_numpy_or_none(
                                kwargs.get('local_string_repulsion_penalty_per_cjb', None))
                            if cjb_repulsion_np is not None:
                                cjb_repulsion_np = cjb_repulsion_np.reshape(-1).astype(float)
                                if cjb_repulsion_np.shape[0] != n_cjbs:
                                    cjb_repulsion_np = None

                        cmap = plt.cm.RdYlGn_r  # Red for high penalty, green for low penalty
                        all_rep_vals = local_repulsion_np
                        if cjb_repulsion_np is not None:
                            all_rep_vals = np.concatenate([np.asarray(local_repulsion_np, dtype=float), cjb_repulsion_np])
                        vmin = 0
                        vmax = max(np.max(all_rep_vals), 1.0) if np.max(all_rep_vals) > 0 else 1.0
                        norm = Normalize(vmin=vmin, vmax=vmax)

                        string_marker_size = min([30, 50 * 200 / len(xy_np)]) * string_size_scale
                        sc = ax.scatter(
                            xy_np[:, 0],
                            xy_np[:, 1],
                            s=string_marker_size,
                            c=local_repulsion_np,
                            cmap=cmap,
                            norm=norm,
                            alpha=alpha_vals if isinstance(alpha_vals, np.ndarray) else alpha_vals,
                            edgecolors='black',
                            linewidths=0.1
                        )

                        if n_cjbs > 0:
                            self._draw_cjbs(ax, kwargs, xy_np, cjb_xy_np, cjb_probs_np, string_marker_size,
                                            values=cjb_repulsion_np, cmap=cmap, norm=norm)

                        cbar = fig.colorbar(sc, ax=ax)
                        cbar.set_label('Local String Repulsion Penalty')

                        set_axis_limits(ax)
                        ax.set_title('Local String Repulsion per String / CJB' if n_cjbs > 0
                                     else 'Local String Repulsion per String')
                        ax.set_xlabel('X')
                        ax.set_ylabel('Y')
                        self._draw_slice_lines(ax, xy_np, **kwargs)
                else:
                    ax.text(0.5, 0.5, "Local string repulsion per string data not available",
                          ha='center', va='center', transform=ax.transAxes)
            else:
                ax.text(0.5, 0.5, "String XY data not available",
                      ha='center', va='center', transform=ax.transAxes)

        elif plot_type == self.PLOT_STRING_XY_CJB_PENALTY:
            # Strings colored by StringConnectionPenalty, CJBs by CJBCapacityPenalty (gray if
            # that loss was not used). Always shows CJBs, regardless of `show_cjbs`.
            if string_xy is not None:
                xy_np = self._to_numpy_or_none(string_xy).reshape(-1, 2).astype(float)
                cjb_xy_np, cjb_probs_np = self._get_cjb_plot_data(kwargs)
                n_cjbs = 0 if cjb_xy_np is None else cjb_xy_np.shape[0]

                def _per_entity(key, n):
                    vals = self._to_numpy_or_none(kwargs.get(key, None))
                    if vals is None or n == 0 or vals.size != n:
                        return None
                    return vals.reshape(-1).astype(float)

                string_pen_np = _per_entity('string_connection_penalty_per_string', len(xy_np))
                cjb_pen_np = _per_entity('cjb_capacity_penalty_per_cjb', n_cjbs)

                string_probs_np = _per_entity('string_weights', len(xy_np))  # already sigmoided above
                alpha_vals = np.clip(string_probs_np, 0.05, 1.0) if string_probs_np is not None else 0.8

                cmap = plt.cm.RdYlGn_r  # Red for high penalty, green for low penalty
                # One colour scale shared by strings and CJBs.
                pen_parts = [p for p in (string_pen_np, cjb_pen_np) if p is not None]
                norm = None
                if pen_parts:
                    norm = Normalize(vmin=0.0, vmax=max(float(np.max(np.concatenate(pen_parts))), 1.0))
                string_marker_size = min([30, 50 * 200 / len(xy_np)]) * string_size_scale
                if string_pen_np is not None:
                    ax.scatter(xy_np[:, 0], xy_np[:, 1], s=string_marker_size, c=string_pen_np,
                               cmap=cmap, norm=norm, alpha=alpha_vals, edgecolors='black', linewidths=0.1)
                else:
                    ax.scatter(xy_np[:, 0], xy_np[:, 1], s=string_marker_size, c='lightgray', alpha=alpha_vals,
                               edgecolors='black', linewidths=0.1)

                if n_cjbs > 0:
                    self._draw_cjbs(ax, kwargs, xy_np, cjb_xy_np, cjb_probs_np, string_marker_size,
                                    values=cjb_pen_np, cmap=cmap, norm=norm)

                if norm is not None:
                    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax).set_label('Connection Penalty')

                if string_pen_np is None and cjb_pen_np is None:
                    ax.text(0.5, 0.02, "No StringConnectionPenalty / CJBCapacityPenalty outputs",
                            ha='center', va='bottom', transform=ax.transAxes, fontsize=8)

                set_axis_limits(ax)
                ax.set_title('String Connection / CJB Capacity Penalty')
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                self._draw_slice_lines(ax, xy_np, **kwargs)
            else:
                ax.text(0.5, 0.5, "String XY data not available",
                      ha='center', va='center', transform=ax.transAxes)

        elif plot_type == self.PLOT_STRING_HISTORY:
            # Traced path of each string's XY position across every recorded iteration,
            # from its starting position (red) to its current/final position (green).
            # Snapshots are cached on self so the caller never has to pass the starting
            # geometry or intermediate positions themselves - just keep requesting this
            # plot type (e.g. via vis_freq during optimizer.optimize()) and each unique
            # iteration's string_xy/string_weights are appended automatically.
            string_weights = kwargs.get('string_weights', None)
            if string_xy is not None and (iteration is None or iteration != self._last_recorded_iteration_string_history):
                xy_snapshot = string_xy.clone().detach().cpu().numpy() if torch.is_tensor(string_xy) else np.array(string_xy)
                self._string_xy_history.append(xy_snapshot)
                if string_weights is not None:
                    w_snapshot = string_weights.clone().detach().cpu().numpy() if torch.is_tensor(string_weights) else np.array(string_weights)
                else:
                    w_snapshot = None
                self._string_weights_history.append(w_snapshot)
                self._string_history_iterations.append(iteration)
                self._last_recorded_iteration_string_history = iteration

            if len(self._string_xy_history) >= 2:
                self._draw_string_history(
                    ax,
                    string_xy_history=self._string_xy_history,
                    string_weights_history=self._string_weights_history,
                    weight_threshold=kwargs.get('weight_threshold', 0.7),
                    # `kwargs['string_weights']` was already sigmoid-applied above (see the
                    # top of _create_plot), and each snapshot cached here came from that same
                    # already-sigmoided kwarg, so do not sigmoid it again by default.
                    apply_sigmoid=kwargs.get('string_history_apply_sigmoid', False),
                    match_strings=kwargs.get('string_history_match_strings', None),
                    min_segment_length=kwargs.get('string_history_min_segment_length', 1e-3),
                    zoom_range=zoom_range,
                    color_start=kwargs.get('string_history_color_start', 'red'),
                    color_end=kwargs.get('string_history_color_end', 'green'),
                    line_kwargs=kwargs.get('string_history_line_kwargs', None),
                    title=kwargs.get('string_history_title', 'String Position History'),
                )
            else:
                ax.text(0.5, 0.5, "String history not available yet\n(Need at least 2 recorded iterations;\nrequires 'string_xy' in kwargs)",
                      ha='center', va='center', transform=ax.transAxes)

        elif plot_type == self.PLOT_Z_DIST:
            # Z value distribution histogram
            z_values = points_xyz[:, 2]
            ax.hist(z_values, bins=20, color='skyblue', edgecolor='black')
            ax.set_xlabel('Z Position')
            ax.set_ylabel('Count')
            ax.set_title('Z-Value Distribution')
            # Set z limits to match domain for consistency
            ax.set_xlim(-self.half_domain, self.half_domain)
            
        elif plot_type == self.PLOT_XY_PROJECTION:
            # XY projection with points colored by Z
            string_weights = kwargs.get('string_weights', None)
            
            # Calculate alpha values based on string weights
            if string_weights is not None and string_indices is not None:
                alpha_values = np.array([string_weights[idx] for idx in string_indices])
                # Apply sigmoid to convert to [0,1] range if not already
                # if np.any(alpha_values < 0) or np.any(alpha_values > 1):
                    # alpha_values = 1 / (1 + np.exp(-alpha_values))
                # alpha_values = torch.nn.functional.softplus(torch.tensor(alpha_values)).detach().cpu().numpy()  # Apply softplus for smoothness
                # Ensure minimum visibility
                alpha_values = np.clip(alpha_values, 0.05, 1.0)
            else:
                alpha_values = 0.8
            
            sc = ax.scatter(points_xyz[:, 0], points_xyz[:, 1], 
                         c=points_xyz[:, 2], cmap='rainbow', alpha=alpha_values, s=40)
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_title('XY Projection (colored by Z)')
            set_axis_limits(ax)
            fig.colorbar(sc, ax=ax, label='Z Position')
            
        elif plot_type == self.PLOT_SIGNAL_CONTOUR:
            # Signal function contour plot
            signal_funcs = kwargs.get('signal_funcs', [])
            signal_surrogate_func = kwargs.get('signal_surrogate_func', None)
            signal_event_params = kwargs.get('resolution_params', None)
            if signal_event_params is None:    
                signal_event_params = kwargs.get('signal_event_params', None)
            if kwargs.get("plot_geom_contour_only", False):
                x_lim_min = min(points_xyz[:, 0])
                x_lim_max = max(points_xyz[:, 0])
                y_lim_min = min(points_xyz[:, 1])
                y_lim_max = max(points_xyz[:, 1])
                z_lim_min = min(points_xyz[:, 2])
                z_lim_max = max(points_xyz[:, 2])
            else:
                x_lim_min, x_lim_max = -self.half_domain, self.half_domain
                y_lim_min, y_lim_max = -self.half_domain, self.half_domain
                z_lim_min, z_lim_max = -self.half_domain, self.half_domain
            
            # Check if we have either the old format or new surrogate format
            if signal_funcs or (signal_surrogate_func is not None and signal_event_params is not None):
                # Create a 2D grid in the XY plane at Z=0 for visualization
                resolution = slice_res
                x_grid = torch.linspace(x_lim_min, x_lim_max, resolution, device=self.device)
                y_grid = torch.linspace(y_lim_min, y_lim_max, resolution, device=self.device)
                X, Y = torch.meshgrid(x_grid, y_grid, indexing='ij')
                
                grid_z = 0.0  # Z-slice at z=0
                if multi_slice:
                    # Create multiple slices if multi_slice is True
                    z_slices = np.linspace(z_lim_min, z_lim_max, resolution)
                    grid_points = []
                    for z in z_slices:
                        grid_points.append(torch.stack([X.flatten(), Y.flatten(), 
                                                       torch.ones_like(X.flatten()) * z], dim=1))
                else:
                    grid_points = torch.stack([X.flatten(), Y.flatten(), 
                                            torch.ones_like(X.flatten()) * grid_z], dim=1)
                
                signal_values = np.zeros((resolution, resolution))
                
                # Handle new surrogate function format
                if signal_surrogate_func is not None and signal_event_params is not None:
                    # Check if signal_event_params is a list of events or a single event
                    if isinstance(signal_event_params, list):
                        event_params_list = signal_event_params
                    else:
                        event_params_list = [signal_event_params]
                    
                    if not multi_slice:
                        # Evaluate surrogate function at all grid points at once for each event
                        event_values = []
                        for event_params in event_params_list:
                            values = signal_surrogate_func(opt_point=grid_points, event_params=event_params).reshape(resolution, resolution).clone().detach().cpu().numpy()
                            event_values.append(values)
                        # Average over all events
                        signal_values = np.mean(event_values, axis=0)
                    else:
                        # Multi-slice evaluation - evaluate entire 3D grid at once for each event
                        all_grid_points = torch.cat(grid_points, dim=0)
                        event_values = []
                        for event_params in event_params_list:
                            all_values = signal_surrogate_func(opt_point=all_grid_points, event_params=event_params)
                            # Reshape to (num_z_slices, resolution, resolution) and average over z dimension
                            event_value = all_values.reshape(len(z_slices), resolution, resolution).mean(dim=0).clone().detach().cpu().numpy()
                            event_values.append(event_value)
                        # Average over all events
                        signal_values = np.mean(event_values, axis=0)
                
                # Handle old signal functions format (backward compatibility)
                elif signal_funcs:
                    vis_all_signals = kwargs.get('vis_all_signals', False)
                    
                    if not multi_slice:
                        if not vis_all_signals:
                            signal_func = signal_funcs[np.random.randint(0, len(signal_funcs))]
                            signal_values = signal_func(grid_points).reshape(resolution, resolution).clone().detach().cpu().numpy()
                        else:
                            for i in range(len(signal_funcs)):
                                signal_values += signal_funcs[i](grid_points).reshape(resolution, resolution).detach().cpu().numpy()
                            signal_values /= len(signal_funcs)
                    else:
                        if not vis_all_signals:
                            signal_func = signal_funcs[np.random.randint(0, len(signal_funcs))]
                            for i in range(len(z_slices)):
                                signal_values += signal_func(grid_points[i]).reshape(resolution, resolution).clone().detach().cpu().numpy()
                            signal_values /= len(z_slices)
                        else:
                            for signal_func in signal_funcs:
                                for i in range(len(z_slices)):
                                    signal_values += signal_func(grid_points[i]).reshape(resolution, resolution).clone().detach().cpu().numpy()
                            signal_values /= len(signal_funcs) * len(z_slices)
                
                # Apply log transformation if requested
                use_log_charge = kwargs.get('use_log_charge', False)
                if use_log_charge:
                    # Replace zeros or very small values with minimum value to avoid log(0)
                    min_val = np.min(signal_values[signal_values > 0]) if np.any(signal_values > 0) else 0.1
                    signal_values = np.where(signal_values <= 0, min_val, signal_values)
                    signal_values = np.log10(signal_values)
                
                # Plot signal function
                c1 = ax.contourf(X.clone().detach().cpu().numpy(), Y.clone().detach().cpu().numpy(), signal_values, cmap='viridis', levels=20)
                colorbar_label = 'Log10(Signal)' if use_log_charge else 'Signal'
                fig.colorbar(c1, ax=ax, label=colorbar_label)
                
                # Show points near the slice with alpha based on string weights
                string_weights = kwargs.get('string_weights', None)
                if string_weights is not None and string_indices is not None:
                    # print("Test!")
                    alpha_values = np.array([string_weights[idx] for idx in range(len(string_weights))])
                    # Apply sigmoid to convert to [0,1] range if not already
                    # if np.any(alpha_values < 0) or np.any(alpha_values > 1):
                        # alpha_values = 1 / (1 + np.exp(-alpha_values))
                        
                    # alpha_values = torch.nn.functional.softplus(torch.tensor(alpha_values)).detach().cpu().numpy()  # Apply softplus for smoothness
                    # Ensure minimum visibility
                    alpha_values = np.clip(alpha_values, 0.05, 1.0)
                else:
                    alpha_values = 0.8
                # print("Alpha values:", alpha_values)
                # alpha_values = [alpha_values[i] if alpha_values[i] > 0.7 else 0.1 for i in range(len(alpha_values))]
                
                ax.scatter(string_xy[:, 0], string_xy[:, 1], c='red', s=min([40,30*200/len(string_indices)]) * string_size_scale, alpha=alpha_values, edgecolor='white')
                
                # Set appropriate title based on input type
                if signal_surrogate_func is not None:
                    ax.set_title("Signal Surrogate Function")
                else:
                    vis_all_signals = kwargs.get('vis_all_signals', False)
                    if not vis_all_signals:
                        ax.set_title("Sample Signal Function")
                    else:   
                        ax.set_title("Combined Signal Function")
                        
                ax.set_xlabel("X")
                ax.set_ylabel("Y")
                # Set consistent domain boundaries
                set_axis_limits(ax)
            else:
                ax.text(0.5, 0.5, "Signal function data not available\n(Pass 'signal_funcs' or 'signal_surrogate_func' + 'signal_event_params')", 
                      ha='center', va='center', transform=ax.transAxes)
                
        elif plot_type == self.PLOT_BACKGROUND_CONTOUR:
            # Background function contour plot
            background_funcs = kwargs.get('background_funcs', [])
            background_surrogate_func = kwargs.get('background_surrogate_func', None)
            background_event_params = kwargs.get('background_event_params', None)
            
            # Create a 2D grid in the XY plane at Z=0 for visualization
            resolution = slice_res
            x_grid = torch.linspace(-self.half_domain, self.half_domain, resolution, device=self.device)
            y_grid = torch.linspace(-self.half_domain, self.half_domain, resolution, device=self.device)
            X, Y = torch.meshgrid(x_grid, y_grid, indexing='ij')
            
            grid_z = 0.0  # Z-slice at z=0
            if multi_slice:
                # Create multiple slices if multi_slice is True
                z_slices = np.linspace(-self.half_domain, self.half_domain, resolution)
                grid_points = []
                for z in z_slices:
                    grid_points.append(torch.stack([X.flatten(), Y.flatten(), 
                                                    torch.ones_like(X.flatten()) * z], dim=1))
            else:
                grid_points = torch.stack([X.flatten(), Y.flatten(), 
                                            torch.ones_like(X.flatten()) * grid_z], dim=1)
                
            # Compute combined background
            bkg_values = np.zeros((resolution, resolution))
            no_background = kwargs.get('no_background', False)
            
            if not no_background:
                # Handle new surrogate function format
                if background_surrogate_func is not None and background_event_params is not None:
                    # Check if background_event_params is a list of events or a single event
                    if isinstance(background_event_params, list):
                        event_params_list = background_event_params
                    else:
                        event_params_list = [background_event_params]
                    
                    if not multi_slice:
                        # Evaluate surrogate function at all grid points at once for each event
                        event_values = []
                        for event_params in event_params_list:
                            values = background_surrogate_func(opt_point=grid_points, event_params=event_params).reshape(resolution, resolution).clone().detach().cpu().numpy() * kwargs.get('background_scale', 1.0)
                            event_values.append(values)
                        # Average over all events
                        bkg_values = np.mean(event_values, axis=0)
                    else:
                        # Multi-slice evaluation - evaluate entire 3D grid at once for each event
                        all_grid_points = torch.cat(grid_points, dim=0)
                        event_values = []
                        for event_params in event_params_list:
                            all_values = background_surrogate_func(opt_point=all_grid_points, event_params=event_params)
                            # Reshape to (num_z_slices, resolution, resolution) and average over z dimension
                            event_value = all_values.reshape(len(z_slices), resolution, resolution).mean(dim=0).clone().detach().cpu().numpy() * kwargs.get('background_scale', 1.0)
                            event_values.append(event_value)
                        # Average over all events
                        bkg_values = np.mean(event_values, axis=0)
                
                # Handle old background functions format (backward compatibility)
                elif background_funcs:
                    for background_func in background_funcs:
                        if not multi_slice:
                            bkg_values += background_func(grid_points).reshape(resolution, resolution).clone().detach().cpu().numpy()*kwargs.get('background_scale', 1.0)
                        else:
                            temp_bkg_values = np.zeros((resolution, resolution))
                            for i in range(len(z_slices)):
                                temp_bkg_values += background_func(grid_points[i]).reshape(resolution, resolution).clone().detach().cpu().numpy()*kwargs.get('background_scale', 1.0)
                            bkg_values += temp_bkg_values/len(z_slices)
            else:
                # For no_background=True case, fill with constant value matching the SNR loss
                bkg_values.fill(kwargs.get('background_scale', 1.0))  # Matching the constant value in SNR loss
            
            # Plot background (either combined functions or constant)
            if background_surrogate_func is not None:
                plot_title = "Background Surrogate Function"
            elif no_background:
                plot_title = "No Background"
            else:
                plot_title = "Combined Background"
                
            c2 = ax.contourf(X.clone().detach().cpu().numpy(), Y.clone().detach().cpu().numpy(), bkg_values, 
                            cmap='plasma', levels=20)
            fig.colorbar(c2, ax=ax)
            
            # Show points with alpha based on string weights
            string_weights = kwargs.get('string_weights', None)
            if string_weights is not None and string_indices is not None:
                alpha_values = np.array([string_weights[idx] for idx in range(len(string_weights))])
                # Apply sigmoid to convert to [0,1] range if not already
                # if np.any(alpha_values < 0) or np.any(alpha_values > 1):
                    # alpha_values = 1 / (1 + np.exp(-alpha_values))
                # alpha_values = torch.nn.functional.softplus(torch.tensor(alpha_values)).detach().cpu().numpy()  # Apply softplus for smoothness
                # Ensure minimum visibility
                alpha_values = np.clip(alpha_values, 0.05, 1.0)
            else:
                alpha_values = 0.8
            
            # alpha_values = [alpha_values[i] if alpha_values[i] > 0.7 else 0.1 for i in range(len(alpha_values))]
                
            ax.scatter(string_xy[:, 0], string_xy[:, 1], c='red', s=min([40,30*200/len(string_indices)]) * string_size_scale, alpha=alpha_values, edgecolor='black')
            
            ax.set_title(plot_title)
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            # Set consistent domain boundaries
            set_axis_limits(ax)
        elif plot_type == self.PLOT_PARAM_1D:
            # 1D parameter vs SNR plot
            optimize_params = kwargs.get('optimize_params', [])
            param_values = kwargs.get('param_values', {})
            all_snr = kwargs.get('all_snr', None)
            
            if len(optimize_params) == 1 and all_snr is not None:
                param_name = optimize_params[0]
                if param_name in param_values:
                    param_vals = param_values[param_name].clone().detach().cpu().numpy()
                    snr_vals = all_snr.clone().detach().cpu().numpy()
                    
                    # Sort by parameter value
                    sort_idx = np.argsort(param_vals)
                    sorted_param_vals = param_vals[sort_idx]
                    sorted_snr_vals = snr_vals[sort_idx]
                    
                    ax.plot(sorted_param_vals, sorted_snr_vals, 'o-')
                    ax.set_title(f"SNR vs {param_name}")
                    ax.set_xlabel(param_name)
                    ax.set_ylabel("SNR")
                else:
                    ax.text(0.5, 0.5, f"Parameter {param_name} not in parameter values", 
                          ha='center', va='center', transform=ax.transAxes)
            else:
                ax.text(0.5, 0.5, "1D parameter plot not available", 
                      ha='center', va='center', transform=ax.transAxes)
                
        elif plot_type == self.PLOT_PARAM_2D:
            # 2D parameter space contour plot
            optimize_params = kwargs.get('optimize_params', [])
            param_values = kwargs.get('param_values', {})
            all_snr = kwargs.get('all_snr', None)
            
            if len(optimize_params) == 2 and all_snr is not None:
                param1, param2 = optimize_params
                
                if param1 in param_values and param2 in param_values:
                    # Get parameter values
                    param1_vals = param_values[param1].clone().detach().cpu().numpy()
                    param2_vals = param_values[param2].clone().detach().cpu().numpy()
                    snr_vals = all_snr.clone().detach().cpu().numpy();
                    
                    # Create a grid of unique parameter values
                    param1_unique = np.unique(param1_vals)
                    param2_unique = np.unique(param2_vals)
                    
                    # Reshape data for contour plot
                    P1, P2 = np.meshgrid(param1_unique, param2_unique)
                    SNR_grid = snr_vals
                    
                    # Create the contour plot
                    c3 = ax.contourf(P1, P2, SNR_grid, cmap='viridis', levels=20)
                    fig.colorbar(c3, ax=ax)
                    ax.set_title(f"SNR: {param1} vs {param2}")
                    ax.set_xlabel(param1)
                    ax.set_ylabel(param2)
                    
                    # Add contour lines
                    ax.contour(P1, P2, SNR_grid, colors='k', alpha=0.3)
                else:
                    ax.text(0.5, 0.5, f"Parameters {param1} and {param2} not in parameter values", 
                          ha='center', va='center', transform=ax.transAxes)
            else:
                ax.text(0.5, 0.5, "2D parameter plot not available", 
                      ha='center', va='center', transform=ax.transAxes)
                
        elif plot_type == self.PLOT_STRING_DIST:
            # String distribution bar plot
            string_logits = kwargs.get('string_logits', None)
            
            if string_logits is not None:
                # Get probabilities from logits
            
                probs = torch.nn.functional.softmax(string_logits, dim=0).detach().cpu().numpy()
                
                # Generate colors
                unique_strings = len(probs)
                string_colors = plt.cm.rainbow(np.linspace(0, 1, unique_strings))
                
                # Plot string probabilities
                ax.bar(range(len(probs)), probs, color=string_colors)
                ax.set_title("String Distribution")
                ax.set_xlabel("String Index")
                ax.set_ylabel("Probability")
                # Set y-axis limit from 0 to slightly above max probability for consistency
                ax.set_ylim(0, 1)
            else:
                ax.text(0.5, 0.5, "String distribution data not available", 
                      ha='center', va='center', transform=ax.transAxes)
                
        elif plot_type == self.PLOT_SURROGATE_FUNCTION:
            surrogate_funcs_input = kwargs.get('surrogate_funcs', [])
            vis_all_surrogates = kwargs.get('vis_all_surrogates', False)
            surrogate_model = kwargs.get('surrogate_model', None)

            # Ensure surrogate_funcs_list is a list
            if not isinstance(surrogate_funcs_input, list):
                surrogate_funcs_list = [surrogate_funcs_input] if surrogate_funcs_input else []
            else:
                surrogate_funcs_list = surrogate_funcs_input

            if not surrogate_funcs_list and not surrogate_model:
                ax.text(0.5, 0.5, "Surrogate data not available", ha='center', va='center', transform=ax.transAxes)
                return

            resolution = slice_res
            x_grid_np = np.linspace(-self.half_domain, self.half_domain, resolution)
            y_grid_np = np.linspace(-self.half_domain, self.half_domain, resolution)
            X_np, Y_np = np.meshgrid(x_grid_np, y_grid_np)
            
            final_values_for_contour = np.zeros((resolution, resolution))
            
            # Helper for evaluation
            def _eval_sfunc(sfunc_obj, points_to_eval):
                if callable(sfunc_obj):
                    return sfunc_obj(points_to_eval).reshape(resolution, resolution).clone().detach().cpu().numpy()
                # Check for __call__ if not directly callable (e.g. for some class instances)
                elif hasattr(sfunc_obj, '__call__'):
                    return sfunc_obj.__call__(points_to_eval).reshape(resolution, resolution).clone().detach().cpu().numpy()
                raise TypeError("Surrogate function object is not callable and has no __call__ method.")

            if multi_slice:
                # Use a modest number of slices for performance, e.g., 5. This could be a parameter.
                z_slices_for_multi = np.linspace(-self.half_domain, self.half_domain, 5) 
                accumulated_slice_values = np.zeros((resolution, resolution))
                num_successful_slices = 0

                for z_val in z_slices_for_multi:
                    grid_points_current_slice = torch.tensor(
                        np.column_stack([X_np.flatten(), Y_np.flatten(), np.ones(X_np.size) * z_val]),
                        device=self.device, dtype=torch.float32
                    )
                    
                    current_slice_sum_val = np.zeros((resolution, resolution))
                    num_funcs_evaluated_on_slice = 0
                    
                    if vis_all_surrogates and surrogate_funcs_list:
                        for s_func_item in surrogate_funcs_list:
                            try:
                                current_slice_sum_val += _eval_sfunc(s_func_item, grid_points_current_slice)
                                num_funcs_evaluated_on_slice += 1
                            except Exception as e:
                                print(f"Warning (multi-slice, all_surrogates): Evaluation failed for a surrogate function on slice z={z_val}: {e}")
                    elif surrogate_funcs_list: # Not vis_all_surrogates, but list is available. Pick one.
                        # Using the first function as the sample. Could be random.
                        s_func_to_use = surrogate_funcs_list[0] 
                        try:
                            current_slice_sum_val = _eval_sfunc(s_func_to_use, grid_points_current_slice)
                            num_funcs_evaluated_on_slice = 1
                        except Exception as e:
                            print(f"Warning (multi-slice, sample_surrogate): Evaluation failed for the sampled surrogate function on slice z={z_val}: {e}")
                            # Fallback to surrogate_model if the sampled function fails for this slice
                            if surrogate_model:
                                print(f"Info (multi-slice, sample_surrogate): Attempting fallback to surrogate_model for slice z={z_val}.")
                                try:
                                    model_s_func = surrogate_model(1, test_points=None)
                                    current_slice_sum_val = _eval_sfunc(model_s_func, grid_points_current_slice)
                                    num_funcs_evaluated_on_slice = 1 # Mark as one successful (fallback) evaluation
                                except Exception as e_model:
                                    print(f"Warning (multi-slice, sample_surrogate): Fallback to surrogate_model also failed for slice z={z_val}: {e_model}")
                    elif surrogate_model: # No surrogate_funcs_list, but surrogate_model is available
                        print(f"Info (multi-slice, model_only): Using surrogate_model for slice z={z_val}.")
                        try:
                            model_s_func = surrogate_model(1, test_points=None)
                            current_slice_sum_val = _eval_sfunc(model_s_func, grid_points_current_slice)
                            num_funcs_evaluated_on_slice = 1
                        except Exception as e_model:
                             print(f"Warning (multi-slice, model_only): surrogate_model evaluation failed for slice z={z_val}: {e_model}")
                    
                    if num_funcs_evaluated_on_slice > 0:
                        accumulated_slice_values += (current_slice_sum_val / num_funcs_evaluated_on_slice)
                        num_successful_slices += 1
                
                if num_successful_slices > 0:
                    final_values_for_contour = accumulated_slice_values / num_successful_slices
                else:
                    ax.text(0.5, 0.5, "Multi-slice surrogate evaluation failed for all slices.", ha='center', va='center', transform=ax.transAxes)
                    return # Cannot plot if all slices failed
            
            else: # Single slice (z=0)
                middle_z = 0.0
                grid_points_single_slice = torch.tensor(
                    np.column_stack([X_np.flatten(), Y_np.flatten(), np.ones(X_np.size) * middle_z]),
                    device=self.device, dtype=torch.float32
                )
                
                single_slice_sum_val = np.zeros((resolution, resolution))
                num_funcs_evaluated_on_single_slice = 0

                if vis_all_surrogates and surrogate_funcs_list:
                    for s_func_item in surrogate_funcs_list:
                        try:
                            single_slice_sum_val += _eval_sfunc(s_func_item, grid_points_single_slice)
                            num_funcs_evaluated_on_single_slice += 1
                        except Exception as e:
                            print(f"Warning (single-slice, all_surrogates): Evaluation failed for a surrogate function: {e}")
                elif surrogate_funcs_list: # Not vis_all_surrogates, but list is available. Pick one.
                    s_func_to_use = surrogate_funcs_list[0] # Using the first function as the sample
                    try:
                        single_slice_sum_val = _eval_sfunc(s_func_to_use, grid_points_single_slice)
                        num_funcs_evaluated_on_single_slice = 1
                    except Exception as e:
                        print(f"Warning (single-slice, sample_surrogate): Evaluation failed for the sampled surrogate function: {e}")
                        if surrogate_model: # Fallback for the single chosen function
                            print(f"Info (single-slice, sample_surrogate): Attempting fallback to surrogate_model.")
                            try:
                                model_s_func = surrogate_model(1, test_points=None)
                                single_slice_sum_val = _eval_sfunc(model_s_func, grid_points_single_slice)
                                num_funcs_evaluated_on_single_slice = 1 # Reset count for successful fallback
                            except Exception as e_model:
                                print(f"Warning (single-slice, sample_surrogate): Fallback to surrogate_model also failed: {e_model}")
                elif surrogate_model: # No surrogate_funcs_list, but surrogate_model is available
                    print(f"Info (single-slice, model_only): Using surrogate_model.")
                    try:
                        model_s_func = surrogate_model(1, test_points=None)
                        single_slice_sum_val = _eval_sfunc(model_s_func, grid_points_single_slice)
                        num_funcs_evaluated_on_single_slice = 1
                    except Exception as e_model:
                        print(f"Warning (single-slice, model_only): surrogate_model evaluation failed: {e_model}")

                if num_funcs_evaluated_on_single_slice > 0:
                    final_values_for_contour = single_slice_sum_val / num_funcs_evaluated_on_single_slice
                else:
                    ax.text(0.5, 0.5, "Single-slice surrogate evaluation failed.", ha='center', va='center', transform=ax.transAxes)
                    return # Cannot plot if evaluation failed

            # Plotting (common for both multi and single slice results)
            c1 = ax.contourf(X_np, Y_np, final_values_for_contour, cmap='viridis', levels=20)
            fig.colorbar(c1, ax=ax)
            
            points_np = points.clone().detach().cpu().numpy()
            title_str = "Surrogate Function"
            
            # Get string weights for alpha transparency
            string_weights = kwargs.get('string_weights', None)
            string_indices_from_kwargs = kwargs.get('string_indices', None)
            
            if multi_slice:
                title_str += " (Multi-Slice Avg)"
                # For multi-slice, show all points projected to XY plane
                if string_weights is not None and string_indices_from_kwargs is not None:
                    alpha_values = np.array([string_weights[idx] for idx in string_indices_from_kwargs])
                    # Apply sigmoid to convert to [0,1] range if not already
                    # if np.any(alpha_values < 0) or np.any(alpha_values > 1):
                        # alpha_values = 1 / (1 + np.exp(-alpha_values))
                    # alpha_values = torch.nn.functional.softplus(torch.tensor(alpha_values)).detach().cpu().numpy()  # Apply softplus for smoothness
                    # Ensure minimum visibility
                    alpha_values = np.clip(alpha_values, 0.05, 1.0)
                else:
                    alpha_values = 0.8
                ax.scatter(points_np[:, 0], points_np[:, 1], c='r', s=min([40,30*200/len(string_indices)]) * string_size_scale, alpha=alpha_values, edgecolor='black')
            else:
                title_str += " (Z=0)"
                # For single-slice, show points near the z=0 slice
                xy_points_z0 = points_np[np.abs(points_np[:, 2] - 0.0) < 0.2] # Check points close to z=0
                if len(xy_points_z0) > 0:
                    if string_weights is not None and string_indices is not None:
                        # Filter alpha values for points near z=0
                        z0_mask = np.abs(points_np[:, 2] - 0.0) < 0.2
                        alpha_values = np.array([string_weights[string_indices[i]] for i in range(len(string_indices)) if z0_mask[i]])
                        # if np.any(alpha_values < 0) or np.any(alpha_values > 1):
                            # alpha_values = 1 / (1 + np.exp(-alpha_values))
                        # alpha_values = torch.nn.functional.softplus(torch.tensor(alpha_values)).detach().cpu().numpy()
                        alpha_values = np.clip(alpha_values, 0.05, 1.0)
                    else:
                        alpha_values = 0.8
                    ax.scatter(xy_points_z0[:, 0], xy_points_z0[:, 1], c='r', s=min([40,30*200/len(string_indices)]) * string_size_scale, alpha=alpha_values, edgecolor='black')
                else: # If no points are near z=0, show all points projected
                    if string_weights is not None and string_indices is not None:
                        alpha_values = np.array([string_weights[idx] for idx in string_indices])
                        # if np.any(alpha_values < 0) or np.any(alpha_values > 1):
                        #     alpha_values = 1 / (1 + np.exp(-alpha_values))
                        # alpha_values = torch.nn.functional.softplus(torch.tensor(alpha_values)).detach().cpu().numpy()  # Apply softplus for smoothness
                        alpha_values = np.clip(alpha_values, 0.05, 1.0)
                    else:
                        alpha_values = 0.8
                    ax.scatter(points_np[:, 0], points_np[:, 1], c='r', s=min([40,30*200/len(string_indices)]) * string_size_scale, alpha=alpha_values, edgecolor='black')

            # Add detail to title based on what was visualized
            if vis_all_surrogates and len(surrogate_funcs_list) > 1:
                title_str += " (Avg All Provided)"
            elif not vis_all_surrogates and surrogate_funcs_list: # A sample from the list was used
                 title_str += " (Sample)"
            elif surrogate_model and not surrogate_funcs_list : # Model was the primary source
                 title_str += " (Model Generated)"
            # Consider if a fallback to model was used when a list was provided
            # This title logic might need further refinement if very specific sourcing is required.

            ax.set_title(title_str)
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            # Set consistent domain boundaries
            set_axis_limits(ax)
            
        elif plot_type in [self.PLOT_TRUE_FUNCTION, self.PLOT_INTERP_FUNCTION, self.PLOT_ERROR_FUNCTION]:
            # Retrieve necessary parameters from kwargs
            surrogate_model = kwargs.get('surrogate_model', None)
            surrogate_funcs = kwargs.get('surrogate_funcs', []) # Ensure it's a list
            if not isinstance(surrogate_funcs, list): # Handle if a single func is passed
                surrogate_funcs = [surrogate_funcs] if surrogate_funcs else []

            compute_rbf_interpolant = kwargs.get('compute_rbf_interpolant', None)
            test_points = kwargs.get('test_points', None)
            epsilon = kwargs.get('epsilon', 30.0)
            num_funcs_viz = kwargs.get('num_funcs_viz', 10) # Number of functions to average if multiple are available

            # Create visualization grid (common for all slices)
            resolution = slice_res
            x_grid_np = np.linspace(-self.half_domain, self.half_domain, resolution)
            y_grid_np = np.linspace(-self.half_domain, self.half_domain, resolution)
            X_np, Y_np = np.meshgrid(x_grid_np, y_grid_np)

            # Accumulators for the final values to be plotted
            # These will store averages (either over funcs for single slice, or over funcs-then-slices for multi-slice)
            accumulated_true_values = np.zeros((resolution, resolution))
            accumulated_interp_values = np.zeros((resolution, resolution))
            
            # Counter for slices (multi-slice) or sets of functions (single-slice) successfully processed
            processed_items_count = 0

            if multi_slice:
                z_slices_for_multi = np.linspace(-self.half_domain, self.half_domain, resolution)  # e.g., 5 Z-slices

                for z_val in z_slices_for_multi:
                    grid_points_current_slice = torch.tensor(
                        np.column_stack([X_np.flatten(), Y_np.flatten(), np.ones(X_np.size) * z_val]),
                        device=self.device, dtype=torch.float32
                    )

                    # Accumulators for the current slice (averaging over num_funcs_viz)
                    current_slice_true_sum = np.zeros((resolution, resolution))
                    current_slice_interp_sum = np.zeros((resolution, resolution))
                    num_funcs_evaluated_on_this_slice = 0

                    # Determine the list of true function callables for this slice
                    list_of_true_func_callables = []
                    if isinstance(surrogate_funcs, list) and len(surrogate_funcs) > 0:
                        indices = np.random.choice(len(surrogate_funcs), min(num_funcs_viz, len(surrogate_funcs)), replace=False)
                        list_of_true_func_callables = [surrogate_funcs[i] for i in indices]
                    elif surrogate_model:
                        list_of_true_func_callables = [surrogate_model(1, test_points=None) for _ in range(num_funcs_viz)]
                    elif kwargs.get('make_test_funcs'):
                        make_test_funcs = kwargs.get('make_test_funcs')
                        if test_points is not None: # make_test_funcs often requires test_points
                            for _ in range(num_funcs_viz):
                                true_func_from_test, _, _, _ = make_test_funcs(1, test_points=test_points)
                                list_of_true_func_callables.append(true_func_from_test)
                    
                    for true_func_callable in list_of_true_func_callables:
                        try:
                            grid_true_single_func = true_func_callable(grid_points_current_slice).reshape(resolution, resolution).clone().detach().cpu().numpy()
                            current_slice_true_sum += grid_true_single_func

                            if plot_type != self.PLOT_TRUE_FUNCTION and compute_rbf_interpolant:
                                f_values_at_data = true_func_callable(points)
                                # Compute RBF interpolant weights and kernel matrix
                                w, K = compute_rbf_interpolant(
                                    points, f_values_at_data, grid_points_current_slice
                                )
                                # Calculate interpolated values by multiplying the kernel matrix with weights
                                grid_interp_single_func = (K @ w).reshape(resolution, resolution).detach().cpu().numpy()
                                current_slice_interp_sum += grid_interp_single_func
                            
                            num_funcs_evaluated_on_this_slice += 1
                        except Exception as e:
                            print(f"Warning (multi-slice func plot): Eval failed for a func on slice z={z_val:.2f}: {e}")

                    if num_funcs_evaluated_on_this_slice > 0:
                        accumulated_true_values += (current_slice_true_sum / num_funcs_evaluated_on_this_slice)
                        if plot_type != self.PLOT_TRUE_FUNCTION and compute_rbf_interpolant:
                            accumulated_interp_values += (current_slice_interp_sum / num_funcs_evaluated_on_this_slice)
                        processed_items_count += 1
                
                if processed_items_count > 0:
                    # Average over the successfully processed slices
                    final_true_values = accumulated_true_values / processed_items_count
                    if plot_type != self.PLOT_TRUE_FUNCTION and compute_rbf_interpolant:
                        final_interp_values = accumulated_interp_values / processed_items_count
                    else:
                        final_interp_values = None # Ensure it's defined
                else:
                    ax.text(0.5, 0.5, "Multi-slice function evaluation failed for all slices.", ha='center', va='center', transform=ax.transAxes)
                    return
            
            else: # Single slice (z=0.0)
                middle_z = 0.0
                grid_points_single_slice = torch.tensor(
                    np.column_stack([X_np.flatten(), Y_np.flatten(), np.ones(X_np.size) * middle_z]),
                    device=self.device, dtype=torch.float32
                )

                # Determine list of functions to evaluate for this single slice/set
                list_of_true_func_callables = []
                if isinstance(surrogate_funcs, list) and len(surrogate_funcs) > 0:
                    indices = np.random.choice(len(surrogate_funcs), min(num_funcs_viz, len(surrogate_funcs)), replace=False)
                    list_of_true_func_callables = [surrogate_funcs[i] for i in indices]
                elif surrogate_model:
                    list_of_true_func_callables = [surrogate_model(1, test_points=None) for _ in range(num_funcs_viz)]
                elif kwargs.get('make_test_funcs'):
                    make_test_funcs = kwargs.get('make_test_funcs')
                    if test_points is not None:
                        for _ in range(num_funcs_viz):
                            true_func_from_test, _, _, _ = make_test_funcs(1, test_points=test_points)
                            list_of_true_func_callables.append(true_func_from_test)

                if not list_of_true_func_callables:
                    ax.text(0.5, 0.5, "Function visualization data not available (no functions to process).", 
                            ha='center', va='center', transform=ax.transAxes)
                    return

                num_funcs_evaluated_on_single_set = 0
                for true_func_callable in list_of_true_func_callables:
                    try:
                        grid_true_single_func = true_func_callable(grid_points_single_slice).reshape(resolution, resolution).clone().detach().cpu().numpy()
                        accumulated_true_values += grid_true_single_func # Summing directly

                        if plot_type != self.PLOT_TRUE_FUNCTION and compute_rbf_interpolant:
                            f_values_at_data = true_func_callable(points)
                            # Compute RBF interpolant weights and kernel matrix
                            w, K = compute_rbf_interpolant(
                                points, f_values_at_data, grid_points_single_slice
                            )
                            # Calculate interpolated values by multiplying the kernel matrix with weights
                            grid_interp_single_func = (K @ w).reshape(resolution, resolution).detach().cpu().numpy()
                            accumulated_interp_values += grid_interp_single_func # Summing directly
                        
                        num_funcs_evaluated_on_single_set += 1
                    except Exception as e:
                        print(f"Warning (single-slice func plot): Evaluation failed for a function: {e}")
                
                if num_funcs_evaluated_on_single_set > 0:
                    final_true_values = accumulated_true_values / num_funcs_evaluated_on_single_set
                    if plot_type != self.PLOT_TRUE_FUNCTION and compute_rbf_interpolant:
                        final_interp_values = accumulated_interp_values / num_funcs_evaluated_on_single_set
                    else:
                        final_interp_values = None # Ensure it's defined
                    processed_items_count = 1 # Indicate data is ready
                else:
                    ax.text(0.5, 0.5, "Single-slice function evaluation failed for all functions.", ha='center', va='center', transform=ax.transAxes)
                    return

            # Plotting logic, common for both multi-slice and single-slice if processed_items_count > 0
            if processed_items_count == 0: # Should have been caught, but as a safeguard
                 ax.text(0.5, 0.5, "No data to plot after processing.", ha='center', va='center', transform=ax.transAxes)
                 return

            points_np = points.clone().detach().cpu().numpy()
            title_prefix = ""
            title_suffix = ""

            if plot_type == self.PLOT_TRUE_FUNCTION:
                title_prefix = "True Function"
                c_map = 'viridis'
                values_to_plot = final_true_values
            elif plot_type == self.PLOT_INTERP_FUNCTION:
                title_prefix = "Interpolated Function"
                c_map = 'viridis'
                if compute_rbf_interpolant and final_interp_values is not None:
                    values_to_plot = final_interp_values
                else:
                    ax.text(0.5, 0.5, "Interpolation data not available.", ha='center', va='center', transform=ax.transAxes)
                    return
            elif plot_type == self.PLOT_ERROR_FUNCTION:
                title_prefix = "Error Function"
                c_map = 'coolwarm'
                if compute_rbf_interpolant and final_interp_values is not None:
                    values_to_plot = final_true_values - final_interp_values
                else:
                    ax.text(0.5, 0.5, "Error data not available (no interpolation).", ha='center', va='center', transform=ax.transAxes)
                    return
            
            title_suffix = " (Multi-Slice Avg)" if multi_slice else f" (Z={0.0})"
            ax.set_title(f"{title_prefix}{title_suffix}")

            c1 = ax.contourf(X_np, Y_np, values_to_plot, cmap=c_map, levels=20)
            fig.colorbar(c1, ax=ax)

            # Calculate alpha values based on string weights
            string_weights = kwargs.get('string_weights', None)
            if string_weights is not None and string_indices is not None:
                alpha_values = np.array([string_weights[idx] for idx in string_indices])
                # Apply sigmoid to convert to [0,1] range if not already
                # if np.any(alpha_values < 0) or np.any(alpha_values > 1):
                #     alpha_values = 1 / (1 + np.exp(-alpha_values))
                # alpha_values = torch.nn.functional.softplus(torch.tensor(alpha_values)).detach().cpu().numpy()  # Apply softplus for smoothness
                # Ensure minimum visibility
                alpha_values = np.clip(alpha_values, 0.05, 1.0)
            else:
                alpha_values = 0.8

            if multi_slice:
                ax.scatter(points_np[:, 0], points_np[:, 1], c='r', s=min([40,30*200/len(string_indices)]) * string_size_scale, alpha=alpha_values, edgecolor='black')
            else: # Single slice (Z=0.0)
                xy_points_z0 = points_np[np.abs(points_np[:, 2] - 0.0) < 0.2] # Points near Z=0
                if len(xy_points_z0) > 0:
                    # Get alpha values for points near Z=0
                    z0_indices = np.where(np.abs(points_np[:, 2] - 0.0) < 0.2)[0]
                    if isinstance(alpha_values, np.ndarray):
                        z0_alpha_values = alpha_values[z0_indices]
                    else:
                        z0_alpha_values = alpha_values
                    ax.scatter(xy_points_z0[:, 0], xy_points_z0[:, 1], c='r', s=min([40,30*200/len(string_indices)]) * string_size_scale, alpha=z0_alpha_values, edgecolor='black')
                else: # If no points near Z=0, show all points projected
                    ax.scatter(points_np[:, 0], points_np[:, 1], c='r', s=min([40,30*200/len(string_indices)]) * string_size_scale, alpha=alpha_values, edgecolor='black')
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            set_axis_limits(ax)
        
        elif plot_type == self.PLOT_STRING_WEIGHTS_SCATTER:
            # String weights scatter plot with variable alpha
            if string_xy is not None:
                string_weights = kwargs.get('string_weights', None)
                weight_threshold = kwargs.get('weight_threshold', 0.7)
                
                if string_weights is not None:
                    # Convert tensors to numpy arrays
                    xy_np = string_xy.clone().detach().cpu().numpy()
                    weights_np = string_weights
                    # Create alpha values: 1 if weight > 0.7, else 0.5
                    # alphas = [1 if weights_np[i] > 0.7 else 0.6 for i in range(len(weights_np))]
                    alphas = [1 for i in range(len(weights_np))]  # For now, set all alphas to 1 for visibility
                    # edge_colors=['k' if weights_np[i] > 0.7 else 'none' for i in range(len(weights_np))]
                    # Create scatter plot with explicit normalization
                    
                    norm = Normalize(vmin=0, vmax=1)
                    scatter = ax.scatter(
                        xy_np[:, 0], 
                        xy_np[:, 1], 
                        c=weights_np,
                        cmap='Greens',
                        alpha=alphas,
                        edgecolors=None,
                        s=min([40,30*200/len(weights_np)]) * string_size_scale,
                        norm=norm
                        )
                    
                    # Add colorbar (that is consistently scaled from 0 to 1 for all iterations)
                  
                    cbar = fig.colorbar(scatter, ax=ax)
                    cbar.set_label('String Weight')
                    
                    # Set labels and title
                    ax.set_xlabel('X Coordinate')
                    ax.set_ylabel('Y Coordinate')
                    ax.set_title(f'Active strings = {len(weights_np[weights_np > 0.7])}, Total strings = {len(weights_np)}')
                    set_axis_limits(ax)
                    self._draw_slice_lines(ax, xy_np, **kwargs)

                    # Add ROV safe space visualization if ROV penalty is available
                    # rov_penalty = kwargs.get('rov_penalty', None)
                    # if rov_penalty is not None:
                    #     self._draw_rov_safe_space(ax, rov_penalty, zoom_range=zoom_range)
                else:
                    ax.text(0.5, 0.5, "String weights data not available", 
                          ha='center', va='center', transform=ax.transAxes)
            else:
                ax.text(0.5, 0.5, "String XY data not available", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_LLR_CONTOUR:
            # Combined LLR contour plot based on per-string values
            llr_per_string = kwargs.get('llr_per_string', None)
            
            if llr_per_string is not None and string_xy is not None:
                # Convert to numpy arrays if they're tensors
                if hasattr(llr_per_string, 'detach'):
                    llr_values_np = llr_per_string.clone().detach().cpu().numpy()
                else:
                    llr_values_np = np.array(llr_per_string)
                    
                if hasattr(string_xy, 'detach'):
                    string_positions_np = string_xy.clone().detach().cpu().numpy()
                else:
                    string_positions_np = np.array(string_xy)
                
                # Create a grid for interpolation in XY plane
                resolution = slice_res
                x_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                y_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                X_np, Y_np = np.meshgrid(x_grid, y_grid)
                
                # Use string XY positions and their corresponding LLR values
                string_x = string_positions_np[:, 0]
                string_y = string_positions_np[:, 1]
                
                # Create grid points for interpolation
                grid_points = np.column_stack([X_np.flatten(), Y_np.flatten()])
                
                # Interpolate LLR values from string positions to grid
                # Use the minimum value in the data as fill_value to preserve negative values
                fill_val = np.min(llr_values_np) if len(llr_values_np) > 0 else np.nan
                llr_grid = griddata(
                    np.column_stack([string_x, string_y]), 
                    llr_values_np, 
                    grid_points,
                    method='linear', 
                    fill_value=fill_val
                ).reshape(resolution, resolution)
                
                # Create the contour plot
                c1 = ax.contourf(X_np, Y_np, llr_grid, cmap='RdYlBu_r', levels=20)
                cbar = fig.colorbar(c1, ax=ax)
                cbar.set_label('Log-Likelihood Ratio')
                
                # Overlay string positions with their LLR values as color
                string_weights = kwargs.get('string_weights', None)
                if string_weights is not None and string_indices is not None:
                    alpha_values = np.array([string_weights[idx] for idx in string_indices])
                    alpha_values = np.clip(alpha_values, 0.05, 1.0)
                else:
                    alpha_values = 0.8
                
                # Show string positions colored by their LLR values
                scatter = ax.scatter(string_x, string_y, c=llr_values_np, 
                                   cmap='RdYlBu_r', s=min([60, 40*200/len(string_indices)]) * string_size_scale, 
                                   alpha=alpha_values, edgecolor='black', linewidth=1,
                                   label='String Positions')
                
                ax.set_title(f"Combined LLR per String (n={len(llr_values_np)} strings)")
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                set_axis_limits(ax)
                
            else:
                ax.text(0.5, 0.5, "LLR per string data not available\n(Requires 'llr_per_string' and 'string_xy' in kwargs)", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_SIGNAL_LLR_CONTOUR:
            # Signal-only LLR contour plot based on per-string values
            signal_llr_per_string = kwargs.get('signal_llr_per_string', None)
            
            if signal_llr_per_string is not None and string_xy is not None:
                # Convert to numpy arrays if they're tensors
                if hasattr(signal_llr_per_string, 'detach'):
                    signal_llr_values_np = signal_llr_per_string.clone().detach().cpu().numpy()
                else:
                    signal_llr_values_np = np.array(signal_llr_per_string)
                    
                if hasattr(string_xy, 'detach'):
                    string_positions_np = string_xy.clone().detach().cpu().numpy()
                else:
                    string_positions_np = np.array(string_xy)
                
                # Create a grid for interpolation in XY plane
                resolution = slice_res
                x_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                y_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                X_np, Y_np = np.meshgrid(x_grid, y_grid)
                
                # Use string XY positions and their corresponding signal LLR values
                string_x = string_positions_np[:, 0]
                string_y = string_positions_np[:, 1]
                
                # Create grid points for interpolation
                grid_points = np.column_stack([X_np.flatten(), Y_np.flatten()])
                
                # Interpolate signal LLR values from string positions to grid
                fill_val = np.min(signal_llr_values_np) if len(signal_llr_values_np) > 0 else np.nan
                signal_llr_grid = griddata(
                    np.column_stack([string_x, string_y]), 
                    signal_llr_values_np, 
                    grid_points,
                    method='linear', 
                    fill_value=fill_val
                ).reshape(resolution, resolution)
                
                # Create the contour plot with signal-appropriate colormap
                c1 = ax.contourf(X_np, Y_np, signal_llr_grid, cmap='Reds', levels=20)
                cbar = fig.colorbar(c1, ax=ax)
                cbar.set_label('Signal Log-Likelihood Ratio')
                
                # Overlay string positions with their signal LLR values as color
                string_weights = kwargs.get('string_weights', None)
                if string_weights is not None and string_indices is not None:
                    alpha_values = np.array([string_weights[idx] for idx in string_indices])
                    alpha_values = np.clip(alpha_values, 0.05, 1.0)
                else:
                    alpha_values = 0.8
                
                # Show string positions colored by their signal LLR values
                scatter = ax.scatter(string_x, string_y, c=signal_llr_values_np, 
                                   cmap='Reds', s=min([60, 40*200/len(string_indices)]) * string_size_scale, 
                                   alpha=alpha_values, edgecolor='black', linewidth=1,
                                   label='String Positions')
                
                ax.set_title(f"Pred. Signal LLR per String")
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                set_axis_limits(ax)
                
            else:
                ax.text(0.5, 0.5, "Signal LLR per string data not available\n(Requires 'signal_llr_per_string' and 'string_xy' in kwargs)", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_TRUE_SIGNAL_LLR_CONTOUR:
            # Signal-only LLR contour plot based on per-string values
            signal_llr_per_string = kwargs.get('true_signal_llr_per_string', None)
            
            if signal_llr_per_string is not None and string_xy is not None:
                # Convert to numpy arrays if they're tensors
                if hasattr(signal_llr_per_string, 'detach'):
                    signal_llr_values_np = signal_llr_per_string.clone().detach().cpu().numpy()
                else:
                    signal_llr_values_np = np.array(signal_llr_per_string)
                    
                if hasattr(string_xy, 'detach'):
                    string_positions_np = string_xy.clone().detach().cpu().numpy()
                else:
                    string_positions_np = np.array(string_xy)
                
                # Create a grid for interpolation in XY plane
                resolution = slice_res
                x_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                y_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                X_np, Y_np = np.meshgrid(x_grid, y_grid)
                
                # Use string XY positions and their corresponding signal LLR values
                string_x = string_positions_np[:, 0]
                string_y = string_positions_np[:, 1]
                
                # Create grid points for interpolation
                grid_points = np.column_stack([X_np.flatten(), Y_np.flatten()])
                
                # Interpolate signal LLR values from string positions to grid
                fill_val = np.min(signal_llr_values_np) if len(signal_llr_values_np) > 0 else np.nan
                signal_llr_grid = griddata(
                    np.column_stack([string_x, string_y]), 
                    signal_llr_values_np, 
                    grid_points,
                    method='linear', 
                    fill_value=fill_val
                ).reshape(resolution, resolution)
                
                # Create the contour plot with signal-appropriate colormap
                c1 = ax.contourf(X_np, Y_np, signal_llr_grid, cmap='Reds', levels=20)
                cbar = fig.colorbar(c1, ax=ax)
                cbar.set_label('Signal Log-Likelihood Ratio')
                
                # Overlay string positions with their signal LLR values as color
                string_weights = kwargs.get('string_weights', None)
                if string_weights is not None and string_indices is not None:
                    alpha_values = np.array([string_weights[idx] for idx in string_indices])
                    alpha_values = np.clip(alpha_values, 0.05, 1.0)
                else:
                    alpha_values = 0.8
                
                # Show string positions colored by their signal LLR values
                scatter = ax.scatter(string_x, string_y, c=signal_llr_values_np, 
                                   cmap='Reds', s=min([60, 40*200/len(string_indices)]) * string_size_scale, 
                                   alpha=alpha_values, edgecolor='black', linewidth=1,
                                   label='String Positions')
                
                ax.set_title(f"True Signal LLR per String")
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                set_axis_limits(ax)
                
            else:
                ax.text(0.5, 0.5, "True Signal LLR per string data not available\n(Requires 'true_signal_llr_per_string' and 'string_xy' in kwargs)", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_SIGNAL_LLR_CONTOUR_POINTS:
            # Signal-only LLR contour plot based on per-point values
            signal_llr_per_points = kwargs.get('signal_llr_per_point', None)
            
            if signal_llr_per_points is not None and points is not None:
                # Convert to numpy arrays if they're tensors
                if hasattr(signal_llr_per_points, 'detach'):
                    signal_llr_values_np = signal_llr_per_points.clone().detach().cpu().numpy()
                else:
                    signal_llr_values_np = np.array(signal_llr_per_points)
                
                points_np = points.clone().detach().cpu().numpy()
                
                # Create a grid for interpolation in XY plane
                resolution = slice_res
                x_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                y_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                X_np, Y_np = np.meshgrid(x_grid, y_grid)
                
                # Use point XY positions and their corresponding signal LLR values
                points_x = points_np[:, 0]
                points_y = points_np[:, 1]
                
                # Create grid points for interpolation
                grid_points = np.column_stack([X_np.flatten(), Y_np.flatten()])
                
                # Use the safe interpolation method
                success, signal_llr_grid, error_msg = self._safe_griddata_interpolation(
                    np.column_stack([points_x, points_y]),
                    signal_llr_values_np,
                    grid_points,
                    resolution,
                    method='linear'
                )
                
                if success:
                    # Create the contour plot with signal-appropriate colormap
                    c1 = ax.contourf(X_np, Y_np, signal_llr_grid, cmap='Reds', levels=20)
                    cbar = fig.colorbar(c1, ax=ax)
                    cbar.set_label('Signal Log-Likelihood Ratio (per Point)')
                    
                    # Show point positions colored by their signal LLR values
                    scatter = ax.scatter(points_x, points_y, c=signal_llr_values_np, 
                                       cmap='Reds', s=10, alpha=0.6, edgecolor='black', linewidth=0.2,
                                       label='Point Positions')
                    
                    ax.set_title(f"Signal LLR per Point")
                    ax.set_xlabel('X')
                    ax.set_ylabel('Y')
                    set_axis_limits(ax)
                else:
                    ax.text(0.5, 0.5, f"Signal LLR interpolation failed:\n{error_msg}", 
                          ha='center', va='center', transform=ax.transAxes)
                
            else:
                ax.text(0.5, 0.5, "Signal LLR per point data not available\n(Requires 'signal_llr_per_points' and 'points_3d' in kwargs)", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_BACKGROUND_LLR_CONTOUR:
            # Background-only LLR contour plot based on per-string values
            background_llr_per_string = kwargs.get('background_llr_per_string', None)
            
            if background_llr_per_string is not None and string_xy is not None:
                # Convert to numpy arrays if they're tensors
                if hasattr(background_llr_per_string, 'detach'):
                    background_llr_values_np = background_llr_per_string.clone().detach().cpu().numpy()
                else:
                    background_llr_values_np = np.array(background_llr_per_string)
                    
                if hasattr(string_xy, 'detach'):
                    string_positions_np = string_xy.clone().detach().cpu().numpy()
                else:
                    string_positions_np = np.array(string_xy)
                
                # Create a grid for interpolation in XY plane
                resolution = slice_res
                x_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                y_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                X_np, Y_np = np.meshgrid(x_grid, y_grid)
                
                # Use string XY positions and their corresponding background LLR values
                string_x = string_positions_np[:, 0]
                string_y = string_positions_np[:, 1]
                
                # Create grid points for interpolation
                grid_points = np.column_stack([X_np.flatten(), Y_np.flatten()])
                
                # Interpolate background LLR values from string positions to grid
                fill_val = np.min(background_llr_values_np) if len(background_llr_values_np) > 0 else np.nan
                background_llr_grid = griddata(
                    np.column_stack([string_x, string_y]), 
                    background_llr_values_np, 
                    grid_points,
                    method='linear', 
                    fill_value=fill_val
                ).reshape(resolution, resolution)
                
                # Create the contour plot with background-appropriate colormap
                c1 = ax.contourf(X_np, Y_np, background_llr_grid, cmap='Blues', levels=20)
                cbar = fig.colorbar(c1, ax=ax)
                cbar.set_label('Background Log-Likelihood Ratio')
                
                # Overlay string positions with their background LLR values as color
                string_weights = kwargs.get('string_weights', None)
                if string_weights is not None and string_indices is not None:
                    alpha_values = np.array([string_weights[idx] for idx in string_indices])
                    alpha_values = np.clip(alpha_values, 0.05, 1.0)
                else:
                    alpha_values = 0.8
                
                # Show string positions colored by their background LLR values
                scatter = ax.scatter(string_x, string_y, c=background_llr_values_np, 
                                   cmap='Blues', s=min([60, 40*200/len(string_indices)]) * string_size_scale, 
                                   alpha=alpha_values, edgecolor='black', linewidth=1,
                                   label='String Positions')
                
                ax.set_title(f"Pred. Background LLR per String")
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                set_axis_limits(ax)
                
            else:
                ax.text(0.5, 0.5, "Background LLR per string data not available\n(Requires 'background_llr_per_string' and 'string_xy' in kwargs)", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_TRUE_BACKGROUND_LLR_CONTOUR:
            # Background-only LLR contour plot based on per-string values
            background_llr_per_string = kwargs.get('true_background_llr_per_string', None)
            
            if background_llr_per_string is not None and string_xy is not None:
                # Convert to numpy arrays if they're tensors
                if hasattr(background_llr_per_string, 'detach'):
                    background_llr_values_np = background_llr_per_string.clone().detach().cpu().numpy()
                else:
                    background_llr_values_np = np.array(background_llr_per_string)
                    
                if hasattr(string_xy, 'detach'):
                    string_positions_np = string_xy.clone().detach().cpu().numpy()
                else:
                    string_positions_np = np.array(string_xy)
                
                # Create a grid for interpolation in XY plane
                resolution = slice_res
                x_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                y_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                X_np, Y_np = np.meshgrid(x_grid, y_grid)
                
                # Use string XY positions and their corresponding background LLR values
                string_x = string_positions_np[:, 0]
                string_y = string_positions_np[:, 1]
                
                # Create grid points for interpolation
                grid_points = np.column_stack([X_np.flatten(), Y_np.flatten()])
                
                # Interpolate background LLR values from string positions to grid
                fill_val = np.min(background_llr_values_np) if len(background_llr_values_np) > 0 else np.nan
                background_llr_grid = griddata(
                    np.column_stack([string_x, string_y]), 
                    background_llr_values_np, 
                    grid_points,
                    method='linear', 
                    fill_value=fill_val
                ).reshape(resolution, resolution)
                
                # Create the contour plot with background-appropriate colormap
                c1 = ax.contourf(X_np, Y_np, background_llr_grid, cmap='Blues', levels=20)
                cbar = fig.colorbar(c1, ax=ax)
                cbar.set_label('Background Log-Likelihood Ratio')
                
                # Overlay string positions with their background LLR values as color
                string_weights = kwargs.get('string_weights', None)
                if string_weights is not None and string_indices is not None:
                    alpha_values = np.array([string_weights[idx] for idx in string_indices])
                    alpha_values = np.clip(alpha_values, 0.05, 1.0)
                else:
                    alpha_values = 0.8
                
                # Show string positions colored by their background LLR values
                scatter = ax.scatter(string_x, string_y, c=background_llr_values_np, 
                                   cmap='Blues', s=min([60, 40*200/len(string_indices)]) * string_size_scale, 
                                   alpha=alpha_values, edgecolor='black', linewidth=1,
                                   label='String Positions')
                
                ax.set_title(f"True Background LLR per String")
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                set_axis_limits(ax)
                
            else:
                ax.text(0.5, 0.5, "True Background LLR per string data not available\n(Requires 'true_background_llr_per_string' and 'string_xy' in kwargs)", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_BACKGROUND_LLR_CONTOUR_POINTS:
            # Background-only LLR contour plot based on per-point values
            background_llr_per_points = kwargs.get('background_llr_per_point', None)
            
            if background_llr_per_points is not None and points is not None:
                # Convert to numpy arrays if they're tensors
                if hasattr(background_llr_per_points, 'detach'):
                    background_llr_values_np = background_llr_per_points.clone().detach().cpu().numpy()
                else:
                    background_llr_values_np = np.array(background_llr_per_points)
                
                points_np = points.clone().detach().cpu().numpy()
                
                # Create a grid for interpolation in XY plane
                resolution = slice_res
                x_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                y_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                X_np, Y_np = np.meshgrid(x_grid, y_grid)
                
                # Use point XY positions and their corresponding background LLR values
                points_x = points_np[:, 0]
                points_y = points_np[:, 1]
                
                # Create grid points for interpolation
                grid_points = np.column_stack([X_np.flatten(), Y_np.flatten()])
                
                # Use the safe interpolation method
                success, background_llr_grid, error_msg = self._safe_griddata_interpolation(
                    np.column_stack([points_x, points_y]),
                    background_llr_values_np,
                    grid_points,
                    resolution,
                    method='linear'
                )
                
                if success:
                    # Create the contour plot with background-appropriate colormap
                    c1 = ax.contourf(X_np, Y_np, background_llr_grid, cmap='Blues', levels=20)
                    cbar = fig.colorbar(c1, ax=ax)
                    cbar.set_label('Background Log-Likelihood Ratio (per Point)')
                    
                    # Show point positions colored by their background LLR values
                    scatter = ax.scatter(points_x, points_y, c=background_llr_values_np, 
                                       cmap='Blues', s=10, alpha=0.6, edgecolor='black', linewidth=0.2,
                                       label='Point Positions')
                    
                    ax.set_title(f"Background LLR per Point")
                    ax.set_xlabel('X')
                    ax.set_ylabel('Y')
                    set_axis_limits(ax)
                else:
                    ax.text(0.5, 0.5, f"Background LLR interpolation failed:\n{error_msg}", 
                          ha='center', va='center', transform=ax.transAxes)
                
            else:
                ax.text(0.5, 0.5, "Background LLR per point data not available\n(Requires 'background_llr_per_points' and 'points_3d' in kwargs)", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_LLR_HISTOGRAM:
            # LLR density histogram plot with signal and background distributions
            signal_llr_per_string = kwargs.get('signal_llr_per_string', None)/kwargs.get('points_per_string', 1)
            background_llr_per_string = kwargs.get('background_llr_per_string', None)/kwargs.get('points_per_string', 1)
            string_weights = kwargs.get('string_weights', None)
            
            if signal_llr_per_string is not None and background_llr_per_string is not None:
                # Convert to numpy arrays if they're tensors
                if hasattr(signal_llr_per_string, 'detach'):
                    signal_llr_values_np = signal_llr_per_string.clone().detach().cpu().numpy()
                else:
                    signal_llr_values_np = np.array(signal_llr_per_string)
                    
                if hasattr(background_llr_per_string, 'detach'):
                    background_llr_values_np = background_llr_per_string.clone().detach().cpu().numpy()
                else:
                    background_llr_values_np = np.array(background_llr_per_string)
                
                # Apply string weights if available
                if string_weights is not None:
                    if hasattr(string_weights, 'detach'):
                        weights_np = string_weights.clone().detach().cpu().numpy()
                    else:
                        weights_np = np.array(string_weights)
                    
                    # Ensure weights are the same length as LLR values
                    if len(weights_np) == len(signal_llr_values_np) == len(background_llr_values_np):
                        # Apply weights to the LLR values for histogram density
                        signal_weights = weights_np
                        background_weights = weights_np
                    else:
                        print(f"Warning: String weights length ({len(weights_np)}) doesn't match LLR values length ({len(signal_llr_values_np)}). Using uniform weights.")
                        signal_weights = np.ones_like(signal_llr_values_np)
                        background_weights = np.ones_like(background_llr_values_np)
                else:
                    signal_weights = np.ones_like(signal_llr_values_np)
                    background_weights = np.ones_like(background_llr_values_np)
                
                # Determine histogram range to include both distributions
                all_llr_values = np.concatenate([signal_llr_values_np, background_llr_values_np])
                hist_range = (np.min(all_llr_values) - 0.1 * np.abs(np.min(all_llr_values)), 
                             np.max(all_llr_values) + 0.1 * np.abs(np.max(all_llr_values)))
                
                # Create histograms with weights
                bins = 30
                
                # Signal LLR histogram
                ax.hist(signal_llr_values_np, bins=bins, range=hist_range, 
                       weights=signal_weights, alpha=0.7, color='red', 
                       label=f'Signal LLR (n={len(signal_llr_values_np)})', 
                       density=True, edgecolor='darkred', linewidth=0.5)
                
                # Background LLR histogram
                ax.hist(background_llr_values_np, bins=bins, range=hist_range, 
                       weights=background_weights, alpha=0.7, color='blue', 
                       label=f'Background LLR (n={len(background_llr_values_np)})', 
                       density=True, edgecolor='darkblue', linewidth=0.5)
                
                # Calculate weighted means
                signal_mean = np.average(signal_llr_values_np, weights=signal_weights)
                background_mean = np.average(background_llr_values_np, weights=background_weights)
                
                # Plot mean lines
                ax.axvline(signal_mean, color='darkred', linestyle='--', linewidth=2, 
                        #   label=f'Signal Mean: {signal_mean:.3f}'
                          )
                ax.axvline(background_mean, color='darkblue', linestyle='--', linewidth=2, 
                        #   label=f'Background Mean: {background_mean:.3f}'
                          )
                
                # Calculate separation metrics
                separation = abs(signal_mean - background_mean)
                
                # Set labels and title
                ax.set_xlabel('Log-Likelihood Ratio')
                ax.set_ylabel('Density')
                ax.set_title(f'LLR Distribution Comparison')
                ax.legend(fontsize='small')
                ax.grid(True, alpha=0.3)
                
                # Add text box with statistics
                stats_text = f'Signal Strings: {np.sum(signal_weights > 0.1):.0f}/{len(signal_weights)}\n'
                stats_text += f'Background Strings: {np.sum(background_weights > 0.1):.0f}/{len(background_weights)}\n'
                if string_weights is not None:
                    active_strings = np.sum(weights_np > 0.7)
                    stats_text += f'Active Strings: {active_strings}/{len(weights_np)}'
                
                # ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                #        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                #        fontsize='small')
                
            elif signal_llr_per_string is not None or background_llr_per_string is not None:
                # Only one type of LLR data available
                available_data = signal_llr_per_string if signal_llr_per_string is not None else background_llr_per_string
                data_type = "Signal" if signal_llr_per_string is not None else "Background"
                color = 'red' if signal_llr_per_string is not None else 'blue'
                
                # Convert to numpy array
                if hasattr(available_data, 'detach'):
                    llr_values_np = available_data.clone().detach().cpu().numpy()
                else:
                    llr_values_np = np.array(available_data)
                
                # Apply string weights if available
                if string_weights is not None:
                    if hasattr(string_weights, 'detach'):
                        weights_np = string_weights.clone().detach().cpu().numpy()
                    else:
                        weights_np = np.array(string_weights)
                    
                    if len(weights_np) == len(llr_values_np):
                        llr_weights = weights_np
                    else:
                        llr_weights = np.ones_like(llr_values_np)
                else:
                    llr_weights = np.ones_like(llr_values_np)
                
                # Create histogram
                bins = 30
                ax.hist(llr_values_np, bins=bins, weights=llr_weights, alpha=0.7, color=color, 
                       label=f'{data_type} LLR (n={len(llr_values_np)})', 
                       density=True, edgecolor='black', linewidth=0.5)
                
                # Calculate and plot weighted mean
                weighted_mean = np.average(llr_values_np, weights=llr_weights)
                ax.axvline(weighted_mean, color='black', linestyle='--', linewidth=2, 
                          label=f'{data_type} Mean: {weighted_mean:.3f}')
                
                ax.set_xlabel('Log-Likelihood Ratio')
                ax.set_ylabel('Density')
                ax.set_title(f'{data_type} LLR Distribution')
                ax.legend()
                ax.grid(True, alpha=0.3)
                
            else:
                ax.text(0.5, 0.5, "LLR histogram data not available\n(Requires 'signal_llr_per_string' and/or 'background_llr_per_string' in kwargs)", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_LLR_HISTOGRAM_POINTS:
            # LLR density histogram plot with signal and background distributions per point
            signal_llr_per_points = kwargs.get('signal_llr_per_point', None)
            background_llr_per_points = kwargs.get('background_llr_per_point', None)
            
            if signal_llr_per_points is not None and background_llr_per_points is not None:
                # Convert to numpy arrays if they're tensors
                if hasattr(signal_llr_per_points, 'detach'):
                    signal_llr_values_np = signal_llr_per_points.clone().detach().cpu().numpy()
                else:
                    signal_llr_values_np = np.array(signal_llr_per_points)
                    
                if hasattr(background_llr_per_points, 'detach'):
                    background_llr_values_np = background_llr_per_points.clone().detach().cpu().numpy()
                else:
                    background_llr_values_np = np.array(background_llr_per_points)
                
                # Determine histogram range to include both distributions
                all_llr_values = np.concatenate([signal_llr_values_np, background_llr_values_np])
                hist_range = (np.min(all_llr_values) - 0.1 * np.abs(np.min(all_llr_values)), 
                             np.max(all_llr_values) + 0.1 * np.abs(np.max(all_llr_values)))
                
                # Create histograms
                bins = 30
                
                # Signal LLR histogram
                ax.hist(signal_llr_values_np, bins=bins, range=hist_range, 
                       alpha=0.7, color='red', 
                       label=f'Signal LLR (n={len(signal_llr_values_np)})', 
                       density=True, edgecolor='darkred', linewidth=0.5)
                
                # Background LLR histogram
                ax.hist(background_llr_values_np, bins=bins, range=hist_range, 
                       alpha=0.7, color='blue', 
                       label=f'Background LLR (n={len(background_llr_values_np)})', 
                       density=True, edgecolor='darkblue', linewidth=0.5)
                
                # Calculate means
                signal_mean = np.mean(signal_llr_values_np)
                background_mean = np.mean(background_llr_values_np)
                
                # Plot mean lines
                ax.axvline(signal_mean, color='darkred', linestyle='--', linewidth=2)
                ax.axvline(background_mean, color='darkblue', linestyle='--', linewidth=2)
                
                # Calculate separation metrics
                separation = abs(signal_mean - background_mean)
                
                # Set labels and title
                ax.set_xlabel('Log-Likelihood Ratio per Point')
                ax.set_ylabel('Density')
                ax.set_title(f'LLR Distribution Comparison (Per Point)')
                ax.legend(fontsize='small')
                ax.grid(True, alpha=0.3)
                
                # Add text box with statistics
                stats_text = f'Signal Points: {len(signal_llr_values_np)}\n'
                stats_text += f'Background Points: {len(background_llr_values_np)}\n'
                stats_text += f'Signal Mean: {signal_mean:.3f}\n'
                stats_text += f'Background Mean: {background_mean:.3f}\n'
                stats_text += f'Separation: {separation:.3f}'
                
                ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                       fontsize='small')
                
            elif signal_llr_per_points is not None or background_llr_per_points is not None:
                # Only one type of LLR data available
                available_data = signal_llr_per_points if signal_llr_per_points is not None else background_llr_per_points
                data_type = "Signal" if signal_llr_per_points is not None else "Background"
                color = 'red' if signal_llr_per_points is not None else 'blue'
                
                # Convert to numpy array
                if hasattr(available_data, 'detach'):
                    llr_values_np = available_data.clone().detach().cpu().numpy()
                else:
                    llr_values_np = np.array(available_data)
                
                # Create histogram
                bins = 30
                ax.hist(llr_values_np, bins=bins, alpha=0.7, color=color, 
                       label=f'{data_type} LLR (n={len(llr_values_np)})', 
                       density=True, edgecolor='black', linewidth=0.5)
                
                # Calculate and plot mean
                mean_value = np.mean(llr_values_np)
                ax.axvline(mean_value, color='black', linestyle='--', linewidth=2, 
                          label=f'{data_type} Mean: {mean_value:.3f}')
                
                ax.set_xlabel('Log-Likelihood Ratio per Point')
                ax.set_ylabel('Density')
                ax.set_title(f'{data_type} LLR Distribution (Per Point)')
                ax.legend()
                ax.grid(True, alpha=0.3)
                
            else:
                ax.text(0.5, 0.5, "LLR per-point histogram data not available\n(Requires 'signal_llr_per_points' and/or 'background_llr_per_points' in kwargs)", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_SIGNAL_LIGHT_YIELD_CONTOUR:
            # Signal light yield contour plot based on per-string values
            signal_light_yield_per_string = kwargs.get('signal_yield_per_string', None)
            plot_with_surrogate = kwargs.get('plot_with_surrogate', False)
            light_surrogate_func = kwargs.get('signal_surrogate_func', None)
            surrogate_event_params = kwargs.get('signal_event_params', None)
            if surrogate_event_params is None:
                surrogate_event_params = kwargs.get('resolution_params', None)
            
            # Check if we should use surrogate function for full domain contour
            if (plot_with_surrogate or (signal_light_yield_per_string is not None)) and (light_surrogate_func is not None) and (surrogate_event_params is not None):
                # Handle multiple sets of event parameters
                if isinstance(surrogate_event_params, list):
                    event_params_list = surrogate_event_params
                    num_events = len(event_params_list)
                else:
                    event_params_list = [surrogate_event_params]
                    num_events = 1
                
                # Create a dense grid for surrogate function evaluation
                resolution = slice_res
                if kwargs.get('zoom_range', None) is None:
                    x_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                    y_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                else:
                    zoom_num = kwargs['zoom_range']
                    x_grid = np.linspace(-zoom_num, zoom_num, resolution)
                    y_grid = np.linspace(-zoom_num, zoom_num, resolution)
                X_np, Y_np = np.meshgrid(x_grid, y_grid)
                
                # Initialize grid to accumulate averages over events
                signal_light_yield_grid = np.zeros((resolution, resolution))
                
                # Loop over each event parameter set
                for event_idx, event_params in enumerate(event_params_list):
                    if multi_slice:
                        # For multi-slice, generate points across different z values and average
                        z_slices = np.linspace(-self.half_domain, self.half_domain, slice_res)  # 5 z slices
                        event_grid = np.zeros((resolution, resolution))
                        
                        for z_val in z_slices:
                            # Create 3D points for this z slice
                            Z_np = np.full_like(X_np, z_val)
                            grid_points_3d = np.column_stack([X_np.flatten(), Y_np.flatten(), Z_np.flatten()])
                            grid_points_tensor = torch.tensor(grid_points_3d, dtype=torch.float32, device=self.device)
                            
                            # Evaluate surrogate function at all grid points for this slice
                            slice_values = []
                            for i in range(grid_points_tensor.shape[0]):
                                opt_point = grid_points_tensor[i:i+1]  # Keep batch dimension
                                light_yield_val = light_surrogate_func(
                                    opt_point=opt_point,
                                    event_params=event_params
                                )
                                slice_values.append(light_yield_val.clone().detach().cpu().numpy().item())
                            
                            # Reshape and add to z-slice average for this event
                            slice_grid = np.array(slice_values).reshape(resolution, resolution)
                            event_grid += slice_grid / len(z_slices)
                        
                        # Add this event's contribution to the overall average
                        signal_light_yield_grid += event_grid / num_events
                        
                    else:
                        # For single slice, use z=0 plane
                        Z_np = np.zeros_like(X_np)
                        grid_points_3d = np.column_stack([X_np.flatten(), Y_np.flatten(), Z_np.flatten()])
                        grid_points_tensor = torch.tensor(grid_points_3d, dtype=torch.float32, device=self.device)
                        
                        # Evaluate surrogate function at all grid points for this event
                        grid_values = []
                        for i in range(grid_points_tensor.shape[0]):
                            opt_point = grid_points_tensor[i:i+1]  # Keep batch dimension
                            light_yield_val = light_surrogate_func(
                                opt_point=opt_point,
                                event_params=event_params
                            )
                            grid_values.append(light_yield_val.clone().detach().cpu().numpy().item())
                        
                        # Reshape to grid and add to average
                        event_grid = np.array(grid_values).reshape(resolution, resolution)
                        signal_light_yield_grid += event_grid / num_events
                
                # Create the contour plot with surrogate-based values
                c1 = ax.contourf(X_np, Y_np, signal_light_yield_grid, cmap='Oranges', levels=20)
                cbar = fig.colorbar(c1, ax=ax)
                cbar.set_label('Light Yield')
                
                title_text = f"Signal Yield Contour"
                ax.set_title(title_text)
                
            elif signal_light_yield_per_string is not None and string_xy is not None:
                # Original implementation using per-string values
                # Convert to numpy arrays if they're tensors
                if hasattr(signal_light_yield_per_string, 'detach'):
                    signal_light_yield_values_np = signal_light_yield_per_string.clone().detach().cpu().numpy()
                else:
                    signal_light_yield_values_np = np.array(signal_light_yield_per_string)
                    
                if hasattr(string_xy, 'detach'):
                    string_positions_np = string_xy.clone().detach().cpu().numpy()
                else:
                    string_positions_np = np.array(string_xy)
                
                # Create a grid for interpolation in XY plane
                resolution = slice_res
                x_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                y_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                X_np, Y_np = np.meshgrid(x_grid, y_grid)
                
                # Use string XY positions and their corresponding signal light yield values
                string_x = string_positions_np[:, 0]
                string_y = string_positions_np[:, 1]
                
                # Create grid points for interpolation
                grid_points = np.column_stack([X_np.flatten(), Y_np.flatten()])
                
                # Interpolate signal light yield values from string positions to grid
                if np.any(signal_light_yield_values_np != signal_light_yield_values_np[0]):
                    fill_val = np.min(signal_light_yield_values_np) if len(signal_light_yield_values_np) > 0 else np.nan
                    signal_light_yield_grid = griddata(
                        np.column_stack([string_x, string_y]), 
                        signal_light_yield_values_np, 
                        grid_points,
                        method='linear', 
                        fill_value=fill_val
                    ).reshape(resolution, resolution)
                    
                    # Create the contour plot with signal-appropriate colormap
                    c1 = ax.contourf(X_np, Y_np, signal_light_yield_grid, cmap='Oranges', levels=20)
                else:
                    # If all values are identical, create a uniform grid
                    signal_light_yield_grid = np.full((resolution, resolution), signal_light_yield_values_np[0])
                    c1 = ax.contourf(X_np, Y_np, signal_light_yield_grid, cmap='Oranges', levels=1)
                    # force colorbar to just show that single value
                    c1.set_clim(signal_light_yield_values_np[0]-0.5, signal_light_yield_values_np[0]+0.5)
                cbar = fig.colorbar(c1, ax=ax)
                cbar.set_label('Light Yield')
                
                ax.set_title(f"Signal Light Yield per String")
                
            else:
                ax.text(0.5, 0.5, "Signal light yield data not available\n(Requires either surrogate function setup or 'signal_light_yield_per_string' and 'string_xy' in kwargs)", 
                      ha='center', va='center', transform=ax.transAxes)
                ax.set_title("Signal Light Yield - No Data")
                
            # Always overlay string positions if available (regardless of method used)
            if string_xy is not None:
                if hasattr(string_xy, 'detach'):
                    string_positions_np = string_xy.clone().detach().cpu().numpy()
                else:
                    string_positions_np = np.array(string_xy)
                    
                string_x = string_positions_np[:, 0]
                string_y = string_positions_np[:, 1]
                
                # Get string weights and spacing for visualization
                string_weights = kwargs.get('string_weights', None)
                if string_weights is not None and string_indices is not None:
                    alpha_values = np.array([string_weights[idx] for idx in range(len(string_weights))])
                    alpha_values = np.clip(alpha_values, 0.05, 1.0)
                else:
                    alpha_values = 0.8
                    
                if kwargs.get('string_spacing', None) is not None:
                    size_factor = kwargs['string_spacing']/2
                else:
                    size_factor = 1.0
                # if kwargs.get('zoom_range', None) is not None:
                #     size_factor *= (self.domain_size/kwargs['zoom_range'])
                # else:
                #     size_factor *= self.domain_size
                
                # Color string positions by their per-string light yield if available
                if signal_light_yield_per_string is not None:
                    if hasattr(signal_light_yield_per_string, 'detach'):
                        signal_light_yield_values_np = signal_light_yield_per_string.clone().detach().cpu().numpy()
                    else:
                        signal_light_yield_values_np = np.array(signal_light_yield_per_string)
                        
                    scatter = ax.scatter(string_x, string_y, c=signal_light_yield_values_np, 
                                       cmap='Oranges', s=min([60, 40*200*size_factor/len(string_indices)]) * string_size_scale, 
                                       alpha=alpha_values, edgecolor='black', linewidth=1,
                                       label='String Positions')
                else:
                    # Just show string positions without color coding
                    point_size = (min([60, 40*200*size_factor/len(string_indices)]) if (string_indices is not None and len(string_indices) > 0) else 60) * string_size_scale
                    scatter = ax.scatter(string_x, string_y, c='red', 
                                       s=point_size, 
                                       alpha=alpha_values, edgecolor='black', linewidth=1,
                                       label='String Positions')
                
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            set_axis_limits(ax)
        
        elif plot_type == self.PLOT_SIGNAL_LIGHT_YIELD_CONTOUR_POINTS:
            # Signal light yield contour plot based on per-point values
            signal_light_yield_per_points = kwargs.get('signal_yield_per_point', None)
            
            if signal_light_yield_per_points is not None and points is not None:
                # Convert to numpy arrays if they're tensors
                if hasattr(signal_light_yield_per_points, 'detach'):
                    signal_light_yield_values_np = signal_light_yield_per_points.clone().detach().cpu().numpy()
                else:
                    signal_light_yield_values_np = np.array(signal_light_yield_per_points)
                
                points_np = points.clone().detach().cpu().numpy()
                
                # Create a grid for interpolation in XY plane
                resolution = slice_res
                x_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                y_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                X_np, Y_np = np.meshgrid(x_grid, y_grid)
                
                # Use point XY positions and their corresponding signal light yield values
                points_x = points_np[:, 0]
                points_y = points_np[:, 1]
                
                # Create grid points for interpolation
                grid_points = np.column_stack([X_np.flatten(), Y_np.flatten()])
                
                # Use the safe interpolation method
                success, signal_light_yield_grid, error_msg = self._safe_griddata_interpolation(
                    np.column_stack([points_x, points_y]),
                    signal_light_yield_values_np,
                    grid_points,
                    resolution,
                    method='linear'
                )
                
                if success:
                    # Create the contour plot with signal light yield-appropriate colormap
                    c1 = ax.contourf(X_np, Y_np, signal_light_yield_grid, cmap='Oranges', levels=20)
                    cbar = fig.colorbar(c1, ax=ax)
                    cbar.set_label('Signal Light Yield (per Point)')
                    
                    # Show point positions colored by their signal light yield values
                    scatter = ax.scatter(points_x, points_y, c=signal_light_yield_values_np, 
                                       cmap='Oranges', s=10, alpha=0.6, edgecolor='black', linewidth=0.2,
                                       label='Point Positions')
                    
                    ax.set_title(f"Signal Light Yield per Point")
                    ax.set_xlabel('X')
                    ax.set_ylabel('Y')
                    set_axis_limits(ax)
                else:
                    ax.text(0.5, 0.5, f"Signal light yield interpolation failed:\n{error_msg}", 
                          ha='center', va='center', transform=ax.transAxes)
                
            else:
                ax.text(0.5, 0.5, "Signal light yield per point data not available\n(Requires 'signal_yield_per_points' and 'points' in kwargs)", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_SNR_CONTOUR:
            # SNR contour plot based on per-string values
            snr_per_string = kwargs.get('snr_per_string', None)
            
            if snr_per_string is not None and string_xy is not None:
                # Convert to numpy arrays if they're tensors
                if hasattr(snr_per_string, 'detach'):
                    snr_values_np = snr_per_string.clone().detach().cpu().numpy()
                else:
                    snr_values_np = np.array(snr_per_string)
                    
                if hasattr(string_xy, 'detach'):
                    string_positions_np = string_xy.clone().detach().cpu().numpy()
                else:
                    string_positions_np = np.array(string_xy)
                
                # Create a grid for interpolation in XY plane
                resolution = slice_res
                x_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                y_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                X_np, Y_np = np.meshgrid(x_grid, y_grid)
                
                # Use string XY positions and their corresponding SNR values
                string_x = string_positions_np[:, 0]
                string_y = string_positions_np[:, 1]
                
                # Create grid points for interpolation
                grid_points = np.column_stack([X_np.flatten(), Y_np.flatten()])
                
                # Interpolate SNR values from string positions to grid
                # Use the minimum value in the data as fill_value to preserve negative values
                fill_val = np.min(snr_values_np) if len(snr_values_np) > 0 else np.nan
                snr_grid = griddata(
                    np.column_stack([string_x, string_y]), 
                    snr_values_np, 
                    grid_points,
                    method='linear', 
                    fill_value=fill_val
                ).reshape(resolution, resolution)
                
                # Create the contour plot with a colormap suitable for SNR (higher values = better)
                c1 = ax.contourf(X_np, Y_np, snr_grid, cmap='viridis', levels=20)
                cbar = fig.colorbar(c1, ax=ax)
                cbar.set_label('Signal-to-Noise Ratio')
                
                # Overlay string positions with their SNR values as color
                string_weights = kwargs.get('string_weights', None)
                if string_weights is not None and string_indices is not None:
                    alpha_values = np.array([string_weights[idx] for idx in string_indices])
                    alpha_values = np.clip(alpha_values, 0.05, 1.0)
                else:
                    alpha_values = 0.8
                
                # Show string positions colored by their SNR values
                scatter = ax.scatter(string_x, string_y, c=snr_values_np, 
                                   cmap='viridis', s=min([60, 40*200/len(string_indices)]) * string_size_scale, 
                                   alpha=alpha_values, edgecolor='black', linewidth=1,
                                   label='String Positions')
                
                ax.set_title(f"SNR per String (n={len(snr_values_np)} strings)")
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                set_axis_limits(ax)
                
            else:
                ax.text(0.5, 0.5, "SNR per string data not available\n(Requires 'snr_per_string' and 'string_xy' in kwargs)", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_FISHER_INFO_CONTOUR:
            # Log determinant of Fisher Information matrix
            # fisher_info_per_string = kwargs.get('fisher_info_per_string', None)
            # string_weights = kwargs.get('string_weights', None)
            
            # if fisher_info_per_string is not None and string_xy is not None:
            #     # Convert to numpy arrays if they're tensors
            #     if hasattr(string_xy, 'detach'):
            #         string_positions_np = string_xy.clone().detach().cpu().numpy()
            #     else:
            #         string_positions_np = np.array(string_xy)
                
            #     # Compute Fisher Information matrix per string and its log determinant
            #     fisher_logdet_values = []
            #     for s_idx in range(len(fisher_info_per_string)):
            #         fisher_matrix = fisher_info_per_string[s_idx]
            #         # if hasattr(fisher_matrix, 'detach'):
            #         #     fisher_matrix = fisher_matrix.clone().detach().cpu().numpy()
                    
            #         # Add regularization for numerical stability
            #         reg_matrix = torch.eye(fisher_matrix.shape[0]) * 1e-6
            #         regularized_fisher = fisher_matrix + reg_matrix
            #         fisher_logdet = torch.logdet(regularized_fisher).detach().cpu().numpy()
            #         fisher_logdet_values.append(fisher_logdet)
                    # Compute log determinant
                #     try:
                #         # Compute eigenvalues to check positive definiteness
                #         eigenvals = np.linalg.eigvals(regularized_fisher)
                #         if np.all(eigenvals > 0):
                #             logdet = np.log(np.linalg.det(regularized_fisher))
                #         else:
                #             # Use pseudodeterminant for non-positive definite matrices
                #             eigenvals_pos = eigenvals[eigenvals > 1e-12]
                #             logdet = np.sum(np.log(eigenvals_pos)) if len(eigenvals_pos) > 0 else -np.inf
                #         fisher_logdet_values.append(logdet)
                #     except:
                #         fisher_logdet_values.append(-np.inf)
                # fisher_logdet_values = np.array(fisher_logdet_values)
            fisher_info_per_string_per_event = kwargs.get('fisher_info_per_string_per_event', None)
            string_weights = kwargs.get('string_weights', None)
            trace_fisher_info_per_string_per_event = np.zeros((fisher_info_per_string_per_event.shape[0], len(string_xy)))
            if fisher_info_per_string_per_event is not None:
                fisher_info_per_string_per_event = np.array(fisher_info_per_string_per_event)
                if hasattr(string_xy, 'detach'):
                    string_positions_np = string_xy.clone().detach().cpu().numpy()
                else:
                    string_positions_np = np.array(string_xy)
                
                for event_idx in range(fisher_info_per_string_per_event.shape[0]):
                    for s_idx in range(len(string_positions_np)):
                        trace_fisher_info_per_string_per_event[event_idx, s_idx] = np.trace(np.linalg.inv(fisher_info_per_string_per_event[event_idx, s_idx] + np.eye(fisher_info_per_string_per_event.shape[-1])*1e-6))
                fisher_logdet_values = np.mean(trace_fisher_info_per_string_per_event, axis=0)
                

                # Create a grid for interpolation in XY plane
                resolution = slice_res
                x_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                y_grid = np.linspace(-self.half_domain, self.half_domain, resolution)
                X_np, Y_np = np.meshgrid(x_grid, y_grid)
                
                # Use string XY positions and their corresponding Fisher log-det values
                string_x = string_positions_np[:, 0]
                string_y = string_positions_np[:, 1]
                
                # Create grid points for interpolation
                grid_points = np.column_stack([X_np.flatten(), Y_np.flatten()])
                
                # Use safe griddata interpolation
                points_xy = np.column_stack([string_x, string_y])
                fill_val = np.min(fisher_logdet_values[np.isfinite(fisher_logdet_values)]) if np.any(np.isfinite(fisher_logdet_values)) else np.nan
                
                success, fisher_logdet_grid, error_msg = self._safe_griddata_interpolation(
                    points_xy, fisher_logdet_values, grid_points, resolution, 
                    method='linear', fill_value=fill_val
                )
                
                if success:
                    # Create the contour plot
                    c1 = ax.contourf(X_np, Y_np, fisher_logdet_grid, cmap='plasma', levels=20)
                    cbar = fig.colorbar(c1, ax=ax)
                    cbar.set_label(r'tr(I$_F^{-1}$)')
                    
                    # Overlay string positions
                    if string_weights is not None:
                        alpha_values = np.array([string_weights[idx] for idx in range(len(string_weights))])
                        alpha_values = np.clip(alpha_values, 0.05, 1.0)
                    else:
                        alpha_values = 0.8
                    
                    scatter = ax.scatter(string_x, string_y, c=fisher_logdet_values, 
                                       cmap='plasma', s=min([60, 40*200/len(string_x)]) * string_size_scale, 
                                       alpha=alpha_values, edgecolor='black', linewidth=1)
                    
                    ax.set_title(f"Fisher Info Inv. Trace per String")
                else:
                    # Fallback based on error type
                    finite_mask = np.isfinite(fisher_logdet_values)
                    num_finite = np.sum(finite_mask)
                    if num_finite > 0:
                        ax.scatter(string_x[finite_mask], string_y[finite_mask], 
                                 c=fisher_logdet_values[finite_mask], cmap='plasma', 
                                 s=min([60, 40*200/len(string_x)]) * string_size_scale, alpha=0.8, 
                                 edgecolor='black', linewidth=1)
                        ax.set_title(f"Fisher Info Inv. Trace per String")
                        ax.text(0.5, 0.02, f"Interpolation failed: {error_msg}", 
                              ha='center', va='bottom', transform=ax.transAxes, fontsize=8)
                    else:
                        ax.text(0.5, 0.5, "All Fisher Information matrices are singular", 
                              ha='center', va='center', transform=ax.transAxes)
                
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                set_axis_limits(ax)
                
            else:
                ax.text(0.5, 0.5, "Fisher Information data not available\n(Requires 'fisher_info_per_string' and 'string_xy' in kwargs)", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_ANGULAR_RESOLUTION:
            # Angular resolution history from Fisher Information matrix using Cramér-Rao bound.
            #
            # Preferred source: resolution_per_event (same per-event array used by
            # PLOT_ANGULAR_RESOLUTION_VS_ZENITH / PLOT_ANGULAR_RESOLUTION_VS_ENERGY),
            # aggregated per-iteration with the same resolution_stat convention
            # ('mean', 'median', or 'fom') those plots use. Falls back to the scalar
            # angular_resolution_loss history in uw_loss_dict when resolution_per_event
            # isn't provided (e.g. non-weighted resolution loss without per-event output).
            resolution_per_event = kwargs.get('angular_resolution_per_event', None)
            resolution_stat = kwargs.get('resolution_stat', None)
            if resolution_stat is None and bool(kwargs.get('resolution_use_mean', False)):
                resolution_stat = 'mean'
            resolution_stat = str(resolution_stat).lower() if resolution_stat is not None else 'median'
            if resolution_stat not in ('median', 'mean', 'fom'):
                resolution_stat = 'median'
            resolution_use_fom = bool(kwargs.get('resolution_use_fom', False)) or resolution_stat == 'fom'
            resolution_fom_min_resolution = kwargs.get('resolution_fom_min_resolution', 1e-12)

            angular_resolution_history = None
            using_per_event_history = False

            if resolution_per_event is not None and iteration is not None:
                if isinstance(resolution_per_event, torch.Tensor):
                    res_values = resolution_per_event.clone().detach().cpu().numpy().flatten()
                else:
                    res_values = np.array(resolution_per_event).flatten()
                res_values = res_values[np.isfinite(res_values)]

                if res_values.size > 0:
                    if resolution_use_fom:
                        agg_val, _ = self._compute_fom_from_resolution(
                            res_values, min_resolution=resolution_fom_min_resolution,
                        )
                    elif resolution_stat == 'mean':
                        agg_val = float(np.nanmean(res_values))
                    else:
                        agg_val = float(np.nanmedian(res_values))

                    if np.isfinite(agg_val):
                        self._angular_resolution_per_event_history[int(iteration)] = float(agg_val)

            if len(self._angular_resolution_per_event_history) > 0:
                iters_sorted = sorted(self._angular_resolution_per_event_history.keys())
                angular_resolution_history = np.array(
                    [self._angular_resolution_per_event_history[i] for i in iters_sorted]
                )
                using_per_event_history = True
            else:
                loss_dict = kwargs.get('uw_loss_dict', None)
                if loss_dict is not None:
                    angular_resolution_history = loss_dict.get('angular_resolution_loss', None)
                iters_sorted = None

            if angular_resolution_history is not None:
                angular_resolution_history = np.array(angular_resolution_history)
                # Plot the history of angular resolution (aggregated per resolution_stat when
                # using per-event data; otherwise the weighted total angular resolution).
                x_axis = iters_sorted if using_per_event_history else range(len(angular_resolution_history))
                is_fom = using_per_event_history and resolution_use_fom
                if not is_fom:
                    angular_resolution_history = angular_resolution_history * 180.0/np.pi  # radians -> degrees
                ax.plot(x_axis, angular_resolution_history, color='blue', linewidth=2, markersize=4)
                title_stat = (
                    ('FoM' if resolution_use_fom else resolution_stat.capitalize())
                    if using_per_event_history else 'Total'
                )
                ax.set_title(f'Angular Resolution History ({title_stat})')
                ax.set_xlabel('Iteration')
                ax.set_ylabel('Angular FoM (rad$^{-1}$)' if is_fom else 'Angular Resolution (degrees)')
                if kwargs.get('resolution_logy_angular', False):
                    ax.set_yscale('log')
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, "Angular resolution history not available\n(Pass 'resolution_per_event' or 'angular_resolution_history' in kwargs)",
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_ENERGY_RESOLUTION:
            # Energy resolution history. As for the angular panel, the preferred source is
            # energy_resolution_per_event aggregated per iteration with resolution_stat; the
            # scalar energy_resolution_loss history in uw_loss_dict is the fallback.
            #
            # Units of the per-event values: 'energy_resolution_units' if the loss reports it
            # ('log10' = sigma of log10 E, as AnalysisLoss returns), else sigma_E / E with
            # use_relative_energy, else sigma_E in GeV. log10 is shown as sigma_E / E = ln(10) sigma.
            resolution_per_event = kwargs.get('energy_resolution_per_event', None)
            iteration = kwargs.get('iteration', None)
            units = kwargs.get('energy_resolution_units', None)
            if units is None:
                units = 'relative' if kwargs.get('use_relative_energy', False) else 'absolute'
            resolution_stat = kwargs.get('resolution_stat', None)
            if resolution_stat is None and bool(kwargs.get('resolution_use_mean', False)):
                resolution_stat = 'mean'
            resolution_stat = str(resolution_stat).lower() if resolution_stat is not None else 'median'
            if resolution_stat not in ('median', 'mean', 'fom'):
                resolution_stat = 'median'
            resolution_use_fom = bool(kwargs.get('resolution_use_fom', False)) or resolution_stat == 'fom'

            if resolution_per_event is not None and iteration is not None:
                if isinstance(resolution_per_event, torch.Tensor):
                    res_values = resolution_per_event.detach().cpu().numpy().flatten()
                else:
                    res_values = np.array(resolution_per_event, dtype=float).flatten()
                if units == 'log10':
                    res_values = res_values * np.log(10.0)
                res_values = res_values[np.isfinite(res_values)]
                if res_values.size > 0:
                    if resolution_use_fom:
                        agg_val, _ = self._compute_fom_from_resolution(
                            res_values, min_resolution=kwargs.get('resolution_fom_min_resolution', 1e-12),
                        )
                    elif resolution_stat == 'mean':
                        agg_val = float(np.nanmean(res_values))
                    else:
                        agg_val = float(np.nanmedian(res_values))
                    if np.isfinite(agg_val):
                        self._energy_resolution_per_event_history[int(iteration)] = float(agg_val)

            energy_resolution_history = None
            using_per_event_history = len(self._energy_resolution_per_event_history) > 0
            if using_per_event_history:
                x_axis = sorted(self._energy_resolution_per_event_history.keys())
                energy_resolution_history = np.array(
                    [self._energy_resolution_per_event_history[i] for i in x_axis]
                )
            else:
                loss_dict = kwargs.get('uw_loss_dict', None)
                if loss_dict is not None and loss_dict.get('energy_resolution_loss'):
                    energy_resolution_history = np.array(loss_dict['energy_resolution_loss'])
                    x_axis = range(len(energy_resolution_history))

            if energy_resolution_history is not None:
                ax.plot(x_axis, energy_resolution_history, color='red', linewidth=2, markersize=4)
                title_stat = (
                    ('FoM' if resolution_use_fom else resolution_stat.capitalize())
                    if using_per_event_history else 'Total'
                )
                ax.set_title(f'Energy Resolution History ({title_stat})')
                ax.set_xlabel('Iteration')
                if using_per_event_history and resolution_use_fom:
                    ylabel = 'Energy FoM'
                elif units == 'absolute':
                    ylabel = r'$\sigma_E$ [GeV]'
                else:
                    ylabel = r'$\sigma_E / E$'
                ax.set_ylabel(ylabel)
                if kwargs.get('resolution_logy_energy', False):
                    ax.set_yscale('log')
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, "Energy resolution history not available\n(needs 'energy_resolution_per_event' from a loss,\nor an 'energy_resolution_loss' in loss_func_dict)",
                      ha='center', va='center', transform=ax.transAxes)

        elif plot_type == self.PLOT_ENERGY_RESOLUTION_HIST:
            # Distribution of the current per-event energy resolutions, in the units of the
            # energy_resolution panel ('log10' is shown as sigma_E / E).
            resolution_per_event = kwargs.get('energy_resolution_per_event', None)
            units = kwargs.get('energy_resolution_units', None)
            if units is None:
                units = 'relative' if kwargs.get('use_relative_energy', False) else 'absolute'

            res_values = None
            if resolution_per_event is not None:
                if isinstance(resolution_per_event, torch.Tensor):
                    res_values = resolution_per_event.detach().cpu().numpy().flatten()
                else:
                    res_values = np.array(resolution_per_event, dtype=float).flatten()
                if units == 'log10':
                    res_values = res_values * np.log(10.0)
                res_values = res_values[np.isfinite(res_values) & (res_values > 0)]

            if res_values is not None and res_values.size > 0:
                n_bins = int(kwargs.get('energy_resolution_hist_bins', 50))
                log_lo, log_hi = np.log10(res_values.min()), np.log10(res_values.max())
                if log_hi <= log_lo:
                    log_lo, log_hi = log_lo - 0.5, log_hi + 0.5
                bins = np.logspace(log_lo, log_hi, n_bins + 1)
                ax.hist(res_values, bins=bins, color='red', alpha=0.7, edgecolor='darkred')
                ax.set_xscale('log')

                median = float(np.median(res_values))
                ax.axvline(median, color='k', linestyle='--', linewidth=1.2, label=f'median {median:.3g}')
                threshold = kwargs.get('energy_resolution_hist_threshold', None)
                if threshold is not None:
                    frac = float(np.mean(res_values < threshold))
                    ax.axvline(threshold, color='tab:blue', linestyle=':', linewidth=1.5,
                               label=f'threshold {threshold:g} ({100 * frac:.0f}% below)')

                iteration = kwargs.get('iteration', None)
                title = 'Energy Resolution Distribution'
                if iteration is not None:
                    title += f' (iteration {iteration})'
                ax.set_title(title)
                ax.set_xlabel(r'$\sigma_E$ [GeV]' if units == 'absolute' else r'$\sigma_E / E$')
                ax.set_ylabel(f'Events (of {res_values.size})')
                ax.legend(fontsize=8, loc='best')
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, "Energy resolutions not available\n(needs 'energy_resolution_per_event' from a loss)",
                      ha='center', va='center', transform=ax.transAxes)

        elif plot_type == self.PLOT_DETECTOR_EFFICIENCY_HISTORY:
            # Mean detector efficiency (per-event trigger probability, or binned
            # efficiency matrix, from EffectiveAreaLoss/FoMLoss) over optimization iterations.
            # Recorded against the actual optimizer iteration number (see the `it` loop
            # variable / vis_kwargs['iteration'] in Optimizer.optimize), not call order,
            # so gaps from vis_freq skipping and NaN-revert overwrites are both handled correctly.
            detector_efficiencies = kwargs.get('detector_efficiency_per_event', None)

            if detector_efficiencies is not None and iteration is not None:
                if isinstance(detector_efficiencies, torch.Tensor):
                    eff_values = detector_efficiencies.clone().detach().cpu().numpy().flatten()
                else:
                    eff_values = np.array(detector_efficiencies).flatten()

                finite_eff = eff_values[np.isfinite(eff_values)]
                if finite_eff.size > 0:
                    self._mean_detector_efficiency_history[int(iteration)] = float(np.mean(finite_eff))

            if len(self._mean_detector_efficiency_history) > 0:
                iters_sorted = sorted(self._mean_detector_efficiency_history.keys())
                values_sorted = [self._mean_detector_efficiency_history[i] for i in iters_sorted]
                ax.plot(iters_sorted, values_sorted, color='green', linewidth=2, markersize=4)
                ax.set_title('Mean Detector Efficiency History')
                ax.set_xlabel('Iteration')
                ax.set_ylabel('Mean Detector Efficiency')
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, "Detector efficiency history not available\n(Pass 'detector_efficiency_per_event' in kwargs)",
                      ha='center', va='center', transform=ax.transAxes)

        elif plot_type == self.PLOT_EFFECTIVE_AREA_HISTORY:
            # Mean effective area (per-event or binned effective area matrix from
            # EffectiveAreaLoss/FoMLoss) over optimization iterations. Recorded against
            # the actual optimizer iteration number, same rationale as detector efficiency above.
            effective_area_values = kwargs.get('effective_area_per_event', None)
            if effective_area_values is None:
                effective_area_values = kwargs.get('effective_area_matrix', None)

            if effective_area_values is not None and iteration is not None:
                if isinstance(effective_area_values, torch.Tensor):
                    aeff_values = effective_area_values.clone().detach().cpu().numpy().flatten()
                else:
                    aeff_values = np.array(effective_area_values).flatten()

                finite_aeff = aeff_values[np.isfinite(aeff_values)]
                if finite_aeff.size > 0:
                    self._mean_effective_area_history[int(iteration)] = float(np.mean(finite_aeff))

            if len(self._mean_effective_area_history) > 0:
                iters_sorted = sorted(self._mean_effective_area_history.keys())
                values_sorted = [self._mean_effective_area_history[i] for i in iters_sorted]
                ax.plot(iters_sorted, values_sorted, color='orange', linewidth=2, markersize=4)
                ax.set_title('Mean Effective Area History')
                ax.set_xlabel('Iteration')
                ax.set_ylabel('Mean Effective Area (m$^2$)')
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, "Effective area history not available\n(Pass 'effective_area_per_event' or 'effective_area_matrix' in kwargs)",
                      ha='center', va='center', transform=ax.transAxes)

        elif plot_type == self.PLOT_NN_DISTANCE_HISTORY:
            # History of the (weighted) average per-string mean distance to its 5
            # nearest neighbours, accumulated across optimization iterations, alongside
            # the global minimum pairwise string-string distance.
            #
            # When string_weights is provided, distances are restricted to active
            # strings only - those with sigmoid(weight) >= weight_threshold (default
            # 0.7), matching the hard active_mask convention used by the ROV penalty
            # and string_xy plots (see 'weight_threshold' elsewhere, e.g. the
            # string_xy_rov_penalty active_mask). kwargs['string_weights'] here is
            # already sigmoided (done once, up front, for all plot types), so the
            # threshold and the weights passed to the helpers below both operate
            # directly on those probabilities. Within that active subset, the helpers
            # still apply their own soft weighting/softmin, but since every remaining
            # string has weight >= threshold, that soft weighting no longer
            # meaningfully discounts any of them.
            if string_xy is not None:
                num_neighbours = int(kwargs.get('nn_distance_num_neighbours', 5))
                nn_tau = kwargs.get('nn_distance_nn_tau', None)
                min_tau = kwargs.get('nn_distance_min_tau', None)
                string_weights = kwargs.get('string_weights', None)
                weight_threshold = kwargs.get('weight_threshold', 0.7)

                xy_np = string_xy.clone().detach().cpu().numpy() if torch.is_tensor(string_xy) else np.asarray(string_xy)

                nn_string_weights = string_weights
                if string_weights is not None:
                    string_weights_np = (
                        string_weights.clone().detach().cpu().numpy()
                        if torch.is_tensor(string_weights) else np.asarray(string_weights)
                    ).reshape(-1)
                    active_mask = string_weights_np >= weight_threshold
                    xy_np = xy_np[active_mask]
                    nn_string_weights = string_weights_np[active_mask]

                mean_metric = self._weighted_mean_nn_distance(
                    xy_np,
                    string_weights=nn_string_weights,
                    num_neighbours=num_neighbours,
                    nn_tau=nn_tau,
                )
                if mean_metric is not None and np.isfinite(mean_metric) and iteration is not None:
                    self._nn_distance_history[int(iteration)] = float(mean_metric)

                min_metric = self._mean_min_nn_distance(
                    xy_np,
                    string_weights=nn_string_weights,
                    min_tau=min_tau,
                )
                if min_metric is not None and np.isfinite(min_metric) and iteration is not None:
                    self._min_pairwise_distance_history[int(iteration)] = float(min_metric)

            if len(self._nn_distance_history) > 0 or len(self._min_pairwise_distance_history) > 0:
                if len(self._nn_distance_history) > 0:
                    nn_iters_sorted = sorted(self._nn_distance_history.keys())
                    ax.plot(
                        nn_iters_sorted, [self._nn_distance_history[i] for i in nn_iters_sorted],
                        color='teal', linewidth=2, markersize=4,
                        label=f'Mean {int(kwargs.get("nn_distance_num_neighbours", 5))} N.N.',
                    )
                if len(self._min_pairwise_distance_history) > 0:
                    min_iters_sorted = sorted(self._min_pairwise_distance_history.keys())
                    ax.plot(
                        min_iters_sorted, [self._min_pairwise_distance_history[i] for i in min_iters_sorted],
                        color='crimson', linewidth=2, markersize=4,
                        label='Min.',
                    )
                ax.set_title(f'String Spacing History')
                ax.set_xlabel('Iteration')
                ax.set_ylabel('Distance')
                ax.legend()
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, "Nearest-neighbour distance history not available\n(Pass 'string_xy')",
                      ha='center', va='center', transform=ax.transAxes)

        elif plot_type == self.PLOT_COST_HISTORY:
            # CostLoss outputs, recorded once per visualized iteration (keyed by iteration,
            # like the other *_history plots).
            cost_keys = {'cable': 'cable_cost', 'cjb_count': 'cjb_count_cost', 'connection': 'connection_cost'}
            if iteration is not None:
                entry = {}
                for name, key in cost_keys.items():
                    val = self._to_numpy_or_none(kwargs.get(key, None))
                    if val is not None:
                        entry[name] = float(np.sum(val))  # sum in case a component is per-CJB
                if len(entry) == len(cost_keys):
                    entry['total'] = sum(entry.values())
                elif kwargs.get('estimated_total_cost', None) is not None:
                    entry['total'] = float(np.sum(self._to_numpy_or_none(kwargs['estimated_total_cost'])))
                if entry:
                    self._cost_history[int(iteration)] = entry

            if self._cost_history:
                iters = sorted(self._cost_history)
                for name, label, color, lw in (('total', 'Total', 'black', 2.0),
                                               ('cable', 'Cables', 'tab:blue', 1.5),
                                               ('cjb_count', 'CJBs', 'tab:red', 1.5),
                                               ('connection', 'Connections', 'tab:green', 1.5)):
                    pts = [(i, self._cost_history[i][name]) for i in iters if name in self._cost_history[i]]
                    if pts:
                        x_vals, y_vals = zip(*pts)
                        ax.plot(x_vals, y_vals, color=color, linewidth=lw, label=label)
                ax.set_title('Cost History')
                ax.set_xlabel('Iteration')
                ax.set_ylabel('Estimated Cost')
                ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
                ax.set_yscale('log')
            else:
                ax.text(0.5, 0.5, "Cost history not available\n(needs 'cost_loss' (CostLoss) outputs)",
                      ha='center', va='center', transform=ax.transAxes)

        elif isinstance(plot_type, str) and plot_type.split(':', 1)[0] == self.PLOT_FLUX_LIKELIHOOD_SCAN:
            scan = self._likelihood_scan_inputs(kwargs, plot_type.split(':', 1)[1] if ':' in plot_type else None)
            if scan is None or not np.isfinite(scan[4]) or scan[4] <= 0:
                ax.text(0.5, 0.5, "Likelihood scan not available\n(needs 'analysis_fisher_matrix' and "
                        "'analysis_param_names' from AnalysisLoss)", ha='center', va='center', transform=ax.transAxes)
            else:
                name, theta_hat, has_value, sigma_cond, sigma_prof = scan
                nsigma = float(kwargs.get('likelihood_scan_nsigma', 3.0))
                x = np.linspace(theta_hat - nsigma * sigma_prof, theta_hat + nsigma * sigma_prof, 401)
                x_plot = x if has_value else x - theta_hat
                ax.plot(x_plot, ((x - theta_hat) / sigma_prof) ** 2, color='crimson', linewidth=2,
                        label=rf'profiled  $\sigma$ = {sigma_prof:.3g}')
                if kwargs.get('likelihood_scan_conditional', True) and np.isfinite(sigma_cond):
                    ax.plot(x_plot, ((x - theta_hat) / sigma_cond) ** 2, color='crimson', linestyle='--',
                            linewidth=1.2, label=rf'others fixed  $\sigma$ = {sigma_cond:.3g}')
                self._likelihood_scan_axes(ax, name, has_value, nsigma)
                ax.legend(fontsize=8, loc='upper center')

        elif plot_type == self.PLOT_FLUX_VARIANCE_HISTORY:
            # Combined variance of the signal flux parameters from AnalysisLoss,
            # over optimization iterations.
            #
            # AnalysisLoss returns A-optimality: sum_p sqrt(Cov_pp), i.e. the sum
            # of marginal 1-sigma errors on the flux parameters listed in
            # 'analysis_signal_flux_var_names'. The optimizer records that scalar
            # under 'fisher_analysis_loss' in uw_loss_dict, so the combined
            # history is read straight from there - no extra state needed.
            loss_dict = kwargs.get('uw_loss_dict', None)

            flux_variance_history = None
            if loss_dict is not None:
                flux_variance_history = loss_dict.get('fisher_analysis_loss', None)
                if flux_variance_history is None:
                    flux_variance_history = loss_dict.get('analysis_loss', None)

            # Optional per-parameter breakdown: pass 'flux_param_variance_history'
            # as {param_name: [variance_per_iteration, ...]} to overlay the
            # individual contributions (from the loss's 'flux_param_variances'),
            # and 'flux_param_names' to label the combined curve.
            per_param_history = kwargs.get('flux_param_variance_history', None)
            flux_param_names = kwargs.get('flux_param_names', None)
            plot_as_sigma = kwargs.get('flux_variance_as_sigma', True)

            if flux_variance_history is not None and len(flux_variance_history) > 0:
                combined = np.asarray(flux_variance_history, dtype=float)

                # A_optimality already returns a sum of sigmas; square it only if
                # the caller explicitly asks for a variance-like quantity.
                if plot_as_sigma:
                    combined_plot = combined
                    ylabel = r'Combined flux error  $\sum_p \sigma_p$'
                else:
                    combined_plot = combined ** 2
                    ylabel = r'Combined flux variance  $(\sum_p \sigma_p)^2$'

                ax.plot(combined_plot, color='crimson', linewidth=2, markersize=4,
                        label='combined', zorder=3)

                if per_param_history:
                    names = list(per_param_history.keys())
                    cmap = plt.get_cmap('viridis')
                    for idx, name in enumerate(names):
                        series = np.asarray(per_param_history[name], dtype=float)
                        if series.size == 0:
                            continue
                        # Stored as variances; show sigma to match the combined curve.
                        series_plot = np.sqrt(np.clip(series, 0.0, None)) if plot_as_sigma else series
                        denom = max(1, len(names) - 1)
                        ax.plot(series_plot, linewidth=1.4, alpha=0.85, linestyle='--',
                                color=cmap(0.15 + 0.7 * idx / denom), label=str(name))

                title = 'Flux Parameter Variance History'
                if flux_param_names:
                    title += f"  ({', '.join(str(n) for n in flux_param_names)})"
                ax.set_title(title)
                ax.set_xlabel('Iteration')
                ax.set_ylabel(ylabel)
                ax.grid(True, alpha=0.3)
                if np.all(np.isfinite(combined_plot)) and np.all(combined_plot > 0):
                    ax.set_yscale('log')
                if per_param_history or flux_param_names:
                    ax.legend(fontsize=8, loc='best')
            else:
                ax.text(
                    0.5,
                    0.5,
                    "Flux variance history not available\n(Pass 'uw_loss_dict' with 'fisher_analysis_loss' history)",
                    ha='center',
                    va='center',
                    transform=ax.transAxes,
                )

        elif plot_type == self.PLOT_POINTSOURCE_FOM:
            # Pointsource FoM history from unweighted loss dictionary.
            loss_dict = kwargs.get('uw_loss_dict', None)

            pointsource_fom_history = None
            if loss_dict is not None:
                pointsource_fom_history = loss_dict.get('pointsource_fom_loss', None)
                if pointsource_fom_history is None:
                    pointsource_fom_history = loss_dict.get('effective_area_resolution_loss', None)
                if pointsource_fom_history is None:
                    pointsource_fom_history = loss_dict.get('pointsource_fom', None)

            if pointsource_fom_history is not None:
                pointsource_fom_history = 1/np.array(pointsource_fom_history)
                ax.plot(pointsource_fom_history, color='purple', linewidth=2, markersize=4)
                ax.set_title('Pointsource FoM History')
                ax.set_xlabel('Iteration')
                if kwargs.get('ps_fom_logy', False):
                    ax.set_yscale('log')
                ax.set_ylabel('Pointsource FoM')
                ax.grid(True, alpha=0.3)
            else:
                ax.text(
                    0.5,
                    0.5,
                    "Pointsource FoM history not available\n(Pass 'uw_loss_dict' with pointsource_fom/effective_area_resolution history)",
                    ha='center',
                    va='center',
                    transform=ax.transAxes,
                )
        
        elif plot_type == self.PLOT_ANGULAR_RESOLUTION_VS_ZENITH:
            # Plot binned angular resolution vs zenith angle
            resolution_per_event = kwargs.get('angular_resolution_per_event', None)
            signal_event_params = kwargs.get('resolution_params', None)
            # max_angular_resolution = kwargs.get('max_angular_resolution', np.pi)
            n_bins = kwargs.get('n_zenith_bins', 10)
            resolution_stat = kwargs.get('resolution_stat', None)
            if resolution_stat is None and bool(kwargs.get('resolution_use_mean', False)):
                resolution_stat = 'mean'
            resolution_stat = str(resolution_stat).lower() if resolution_stat is not None else 'median'
            if resolution_stat not in ('median', 'mean', 'fom'):
                resolution_stat = 'median'
            resolution_use_fom = bool(kwargs.get('resolution_use_fom', False)) or resolution_stat == 'fom'
            if resolution_use_fom:
                resolution_stat = 'fom'
            resolution_fom_min_resolution = kwargs.get('resolution_fom_min_resolution', 1e-12)
            show_resolution_ci = bool(kwargs.get('show_resolution_ci', False))
            resolution_ci_percentiles = kwargs.get('resolution_ci_percentiles', None)
            resolution_ci_level = kwargs.get('resolution_ci_level', None)
            zenith_range = kwargs.get('zenith_range', None)
            zenith_range_deg = kwargs.get('zenith_range_deg', None)
            # Dedicated to this plot only: does not fall back to the generic
            # 'resolution_logy' or to the energy-resolution/FoM/effective-area plots'
            # keys, so toggling log-y on one vs-plot never silently affects another.
            resolution_logy = bool(kwargs.get('resolution_logy_angular', kwargs.get('resolution_logy_vs_zenith', False)))
            min_ang_res = kwargs.get('min_angular_resolution', None)
            max_ang_res = kwargs.get('max_angular_resolution', None)

            if resolution_per_event is not None and signal_event_params is not None:
                # Convert to numpy
                if isinstance(resolution_per_event, torch.Tensor):
                    res_values = resolution_per_event.clone().detach().cpu().numpy()
                else:
                    res_values = np.array(resolution_per_event)
                
                # Extract zenith angles from event parameters
                zenith_values = []
                for event_params in signal_event_params:
                    if isinstance(event_params, dict) and 'zenith' in event_params:
                        zenith = event_params['zenith']
                        if isinstance(zenith, torch.Tensor):
                            zenith_values.append(zenith.detach().cpu().item())
                        else:
                            zenith_values.append(float(zenith))
                
                zenith_values = np.array(zenith_values)
                
                # Filter out NaN/Inf values
                valid_mask = np.isfinite(res_values) & np.isfinite(zenith_values)
                res_values = res_values[valid_mask]
                zenith_values = zenith_values[valid_mask]
                
                if len(res_values) > 0 and len(zenith_values) > 0:
                    # Convert to degrees for easier interpretation
                    zenith_deg = np.rad2deg(zenith_values)

                    # Optional zenith range restriction.
                    zmin_deg, zmax_deg = 0.0, 180.0
                    if zenith_range_deg is not None and len(zenith_range_deg) == 2:
                        try:
                            zmin_deg, zmax_deg = float(zenith_range_deg[0]), float(zenith_range_deg[1])
                        except Exception:
                            zmin_deg, zmax_deg = 0.0, 180.0
                    elif zenith_range is not None and len(zenith_range) == 2:
                        try:
                            zmin_deg = float(np.rad2deg(float(zenith_range[0])))
                            zmax_deg = float(np.rad2deg(float(zenith_range[1])))
                        except Exception:
                            zmin_deg, zmax_deg = 0.0, 180.0
                    if zmax_deg < zmin_deg:
                        zmin_deg, zmax_deg = zmax_deg, zmin_deg

                    range_mask = (zenith_deg >= zmin_deg) & (zenith_deg <= zmax_deg)
                    zenith_deg = zenith_deg[range_mask]
                    res_values = res_values[range_mask]

                    if resolution_logy:
                        pos_mask = np.array(res_values) > 0
                        zenith_deg = zenith_deg[pos_mask]
                        res_values = res_values[pos_mask]
                    
                    # Create bins
                    bin_edges = np.linspace(zmin_deg, zmax_deg, n_bins + 1)
                    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                    
                    # Compute binned statistics
                    bin_medians = []
                    band_lower = []
                    band_upper = []
                    fom_errors = []
                    bin_counts = []
                    
                    for i in range(n_bins):
                        mask = (zenith_deg >= bin_edges[i]) & (zenith_deg < bin_edges[i+1])
                        if mask.sum() > 0:
                            vals = np.array(res_values[mask], dtype=float)
                            if resolution_use_fom:
                                center_val, fom_err = self._compute_fom_from_resolution(
                                    vals,
                                    min_resolution=resolution_fom_min_resolution,
                                )
                                bin_medians.append(center_val)
                                fom_errors.append(fom_err)
                                if np.isfinite(center_val) and np.isfinite(fom_err):
                                    band_lower.append(center_val - fom_err)
                                    band_upper.append(center_val + fom_err)
                                else:
                                    band_lower.append(np.nan)
                                    band_upper.append(np.nan)
                            elif resolution_stat == 'mean':
                                center_val = float(np.nanmean(vals))
                                spread_val = float(np.nanstd(vals))
                                bin_medians.append(center_val)
                                fom_errors.append(np.nan)
                            else:
                                center_val = float(np.nanmedian(vals))
                                spread_val = np.nan
                                bin_medians.append(center_val)
                                fom_errors.append(np.nan)
                            if (not resolution_use_fom) and show_resolution_ci:
                                if resolution_stat == 'mean':
                                    lo = center_val - 2.0 * spread_val
                                    hi = center_val + 2.0 * spread_val
                                    if min_ang_res is not None:    
                                        lo = float(max(lo, min_ang_res))
                                    if max_ang_res is not None:
                                        hi = float(min(hi, max_ang_res))
                                    band_lower.append(lo)
                                    band_upper.append(float(hi))
                                else:
                                    q_lo = None
                                    q_hi = None
                                    if resolution_ci_percentiles is not None and len(resolution_ci_percentiles) == 2:
                                        try:
                                            q_lo = float(resolution_ci_percentiles[0])
                                            q_hi = float(resolution_ci_percentiles[1])
                                        except Exception:
                                            q_lo, q_hi = None, None
                                    if q_lo is None or q_hi is None:
                                        if resolution_ci_level is not None:
                                            try:
                                                lvl = float(resolution_ci_level)
                                                lvl = float(np.clip(lvl, 0.0, 1.0))
                                                alpha = 0.5 * (1.0 - lvl)
                                                q_lo = 100.0 * alpha
                                                q_hi = 100.0 * (1.0 - alpha)
                                            except Exception:
                                                q_lo, q_hi = 16.0, 84.0
                                        else:
                                            q_lo, q_hi = 16.0, 84.0
                                    if q_hi < q_lo:
                                        q_lo, q_hi = q_hi, q_lo
                                    resid = vals - center_val
                                    band_lower.append(center_val + np.nanpercentile(resid, q_lo))
                                    band_upper.append(center_val + np.nanpercentile(resid, q_hi))
                            else:
                                if not resolution_use_fom:
                                    band_lower.append(np.nan)
                                    band_upper.append(np.nan)
                            bin_counts.append(mask.sum())
                        else:
                            bin_medians.append(np.nan)
                            band_lower.append(np.nan)
                            band_upper.append(np.nan)
                            fom_errors.append(np.nan)
                            bin_counts.append(0)
                    
                    bin_medians = np.array(bin_medians)
                    band_lower = np.array(band_lower)
                    band_upper = np.array(band_upper)
                    fom_errors = np.array(fom_errors)
                    bin_counts = np.array(bin_counts)
                    if min_ang_res is not None or max_ang_res is not None:
                        lo_lim = -np.inf
                        hi_lim = np.inf
                        try:
                            if min_ang_res is not None:
                                lo_lim = float(min_ang_res)
                        except Exception:
                            lo_lim = -np.inf
                        try:
                            if max_ang_res is not None:
                                hi_lim = float(max_ang_res)
                        except Exception:
                            hi_lim = np.inf
                        if np.isfinite(lo_lim) and np.isfinite(hi_lim) and hi_lim < lo_lim:
                            lo_lim, hi_lim = hi_lim, lo_lim

                        bin_medians = np.clip(bin_medians, lo_lim, hi_lim)
                        if show_resolution_ci or resolution_use_fom:
                            band_lower = np.clip(band_lower, lo_lim, hi_lim)
                            band_upper = np.clip(band_upper, lo_lim, hi_lim)
                            band_lower = np.minimum(band_lower, band_upper)

                    ci_lower = band_lower
                    ci_upper = band_upper
                    
                    # Plot with error bars
                    valid_bins = np.isfinite(bin_medians)
                    # ax.errorbar(bin_centers[valid_bins], bin_means[valid_bins], 
                    #            yerr=bin_stds[valid_bins], fmt='o-', capsize=5, 
                    #            linewidth=2, markersize=8, label='Mean ± Std')
                    if resolution_use_fom:
                        valid_err = valid_bins & np.isfinite(fom_errors)
                        if np.any(valid_err):
                            ax.errorbar(
                                bin_centers[valid_err],
                                bin_medians[valid_err],
                                yerr=fom_errors[valid_err],
                                fmt='o-',
                                linewidth=2,
                                markersize=8,
                                capsize=4,
                                label='FOM',
                            )
                        else:
                            ax.plot(
                                bin_centers[valid_bins],
                                bin_medians[valid_bins],
                                'o-',
                                linewidth=2,
                                markersize=8,
                                label='FOM',
                            )
                    elif show_resolution_ci and ci_lower is not None and ci_upper is not None:
                        valid_ci = valid_bins & np.isfinite(ci_lower) & np.isfinite(ci_upper)
                        if np.any(valid_ci):
                            q_lo, q_hi = 16.0, 84.0
                            ci_label = None
                            if resolution_stat == 'mean':
                                ci_label = 'Mean ± 2σ'
                            else:
                                if resolution_ci_percentiles is not None and len(resolution_ci_percentiles) == 2:
                                    try:
                                        q_lo = float(resolution_ci_percentiles[0])
                                        q_hi = float(resolution_ci_percentiles[1])
                                    except Exception:
                                        q_lo, q_hi = 16.0, 84.0
                                elif resolution_ci_level is not None:
                                    try:
                                        lvl = float(resolution_ci_level)
                                        lvl = float(np.clip(lvl, 0.0, 1.0))
                                        alpha = 0.5 * (1.0 - lvl)
                                        q_lo = 100.0 * alpha
                                        q_hi = 100.0 * (1.0 - alpha)
                                    except Exception:
                                        q_lo, q_hi = 16.0, 84.0
                                if q_hi < q_lo:
                                    q_lo, q_hi = q_hi, q_lo
                                ci_label = f"Residual band (p{q_lo:g}-p{q_hi:g})"
                            ax.plot(
                                bin_centers[valid_ci],
                                ci_lower[valid_ci],
                                linestyle='--',
                                linewidth=1.5,
                                color='gray',
                                alpha=0.9,
                                label=str(ci_label),
                                zorder=1,
                            )
                            ax.plot(
                                bin_centers[valid_ci],
                                ci_upper[valid_ci],
                                linestyle='--',
                                linewidth=1.5,
                                color='gray',
                                alpha=0.9,
                                label='_nolegend_',
                                zorder=1,
                            )
                    if not resolution_use_fom:
                        ax.plot(
                            bin_centers[valid_bins],
                            bin_medians[valid_bins],
                            'o-',
                            linewidth=2,
                            markersize=8,
                            label=('Mean' if resolution_stat == 'mean' else 'Median'),
                        )
                    if resolution_logy:
                        ax.set_yscale('log')

                    if resolution_stat == 'mean':
                        try:
                            y0, y1 = ax.get_ylim()
                            if y0 < 1e-5:
                                ax.set_ylim(bottom=1e-5)
                        except Exception:
                            pass
                    # Add scatter plot of raw data points (semi-transparent)
                    # ax.scatter(zenith_deg, res_values, alpha=0.3, s=20, 
                    #           c='gray', label='Individual events')
                    
                    ax.set_xlabel('Zenith Angle (degrees)', fontsize=10)
                    ax.set_ylabel('FOM (rad$^{-1}$)' if resolution_use_fom else 'Angular Resolution (radians)', fontsize=10)
                    ax.set_title('Angular FOM vs Zenith' if resolution_use_fom else 'Angular Resolution vs Zenith', fontsize=12)
                    ax.grid(True, alpha=0.3)
                    ax.legend()
                    
                    # Add secondary y-axis for resolution in degrees (not used in FOM mode).
                    if not resolution_use_fom:
                        ax2 = ax.twinx()
                        ax2.set_ylabel('Angular Resolution (degrees)', fontsize=10)
                        ax2.set_yscale(ax.get_yscale())
                        ax2.set_ylim(np.rad2deg(ax.get_ylim()[0]), np.rad2deg(ax.get_ylim()[1]))
                        ax2.tick_params(axis='y')
                    
                    # Add text showing bin counts
                    # textstr = f'Total events: {len(res_values)}\n'
                    # textstr += f'Bins: {n_bins}\n'
                    # textstr += f'Mean resolution: {np.mean(res_values):.3f} rad ({np.rad2deg(np.mean(res_values)):.2f}°)'
                    # ax.text(0.02, 0.98, textstr, transform=ax.transAxes,
                    #        verticalalignment='top', bbox=dict(boxstyle='round', 
                    #        facecolor='wheat', alpha=0.5), fontsize=10)
                else:
                    ax.text(0.5, 0.5, 'No valid data', ha='center', va='center', 
                           transform=ax.transAxes, fontsize=14)
            else:
                ax.text(0.5, 0.5, 'Data not available\\nProvide resolution_per_event and signal_event_params', 
                       ha='center', va='center', transform=ax.transAxes, fontsize=12)
        
        elif plot_type == self.PLOT_ANGULAR_RESOLUTION_VS_ENERGY:
            # Plot binned angular resolution vs log10(energy)
            resolution_per_event = kwargs.get('angular_resolution_per_event', None)
            signal_event_params = kwargs.get('resolution_params', None)
            n_bins = kwargs.get('n_energy_bins', 10)
            resolution_stat = kwargs.get('resolution_stat', None)
            if resolution_stat is None and bool(kwargs.get('resolution_use_mean', False)):
                resolution_stat = 'mean'
            resolution_stat = str(resolution_stat).lower() if resolution_stat is not None else 'median'
            if resolution_stat not in ('median', 'mean', 'fom'):
                resolution_stat = 'median'
            resolution_use_fom = bool(kwargs.get('resolution_use_fom', False)) or resolution_stat == 'fom'
            if resolution_use_fom:
                resolution_stat = 'fom'
            resolution_fom_min_resolution = kwargs.get('resolution_fom_min_resolution', 1e-12)
            show_resolution_ci = bool(kwargs.get('show_resolution_ci', False))
            resolution_ci_percentiles = kwargs.get('resolution_ci_percentiles', None)
            resolution_ci_level = kwargs.get('resolution_ci_level', None)
            energy_range = kwargs.get('energy_range', None)
            # Dedicated to this plot only: shares 'resolution_logy_angular' with the
            # angular-vs-zenith plot (both are angular resolution), but does not fall
            # back to the generic 'resolution_logy' or to the energy-resolution/FoM/
            # effective-area plots' keys.
            resolution_logy = bool(kwargs.get('resolution_logy_angular', kwargs.get('resolution_logy_vs_energy', False)))
            min_ang_res = kwargs.get('min_angular_resolution', None)
            max_ang_res = kwargs.get('max_angular_resolution', None)
            # energy_axis: 'neutrino' | 'muon' (at the detector) | None (the params' 'energy');
            # energy_plot_style: 'line' (default) | 'bars' (one bar per energy bin).
            energy_axis = kwargs.get('energy_axis', None)
            bar_style = kwargs.get('energy_plot_style', 'line') == 'bars'
            # weight_by_efficiency: per-bin mean/median/band weighted by detector_efficiency_per_event.
            weight_by_eff = bool(kwargs.get('weight_by_efficiency', False))
            show_initial = bool(kwargs.get('show_initial_geometry', True))  # grey bins of the first iteration seen

            if resolution_per_event is not None and signal_event_params is not None:
                # Convert to numpy
                if isinstance(resolution_per_event, torch.Tensor):
                    res_values = resolution_per_event.clone().detach().cpu().numpy().flatten()
                else:
                    res_values = np.array(resolution_per_event).flatten()

                # Extract energy values from event parameters
                energy_values = self._event_energies(signal_event_params, energy_axis)
                w_values = self._efficiency_weights(kwargs, len(res_values)) if weight_by_eff else None

                # Filter out NaN/Inf and non-positive energy values
                valid_mask = np.isfinite(res_values) & np.isfinite(energy_values) & (energy_values > 0)
                res_values = res_values[valid_mask]
                energy_values = energy_values[valid_mask]
                w_values = None if w_values is None else w_values[valid_mask]

                if energy_range is not None and len(energy_range) == 2:
                    try:
                        emin, emax = float(energy_range[0]), float(energy_range[1])
                        if emax < emin:
                            emin, emax = emax, emin
                        range_mask = (energy_values >= emin) & (energy_values <= emax)
                        res_values = res_values[range_mask]
                        energy_values = energy_values[range_mask]
                        w_values = None if w_values is None else w_values[range_mask]
                    except Exception:
                        pass

                if resolution_logy:
                    pos_mask = np.array(res_values) > 0
                    res_values = np.array(res_values)[pos_mask]
                    energy_values = np.array(energy_values)[pos_mask]
                    w_values = None if w_values is None else w_values[pos_mask]

                if len(res_values) > 0 and len(energy_values) > 0:
                    # Create logarithmic bins for energy
                    log_energy_min = np.log10(energy_values.min())
                    log_energy_max = np.log10(energy_values.max())
                    bin_edges = np.logspace(log_energy_min, log_energy_max, n_bins + 1)
                    bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])  # Geometric mean

                    # Compute binned statistics
                    bin_medians = []
                    band_lower = []
                    band_upper = []
                    fom_errors = []
                    bin_counts = []

                    for i in range(n_bins):
                        mask = (energy_values >= bin_edges[i]) & (energy_values < bin_edges[i+1])
                        if mask.sum() > 0:
                            vals = np.array(res_values[mask], dtype=float)
                            wts = None if w_values is None else w_values[mask]
                            if resolution_use_fom:
                                center_val, fom_err = self._compute_fom_from_resolution(
                                    vals,
                                    min_resolution=resolution_fom_min_resolution,
                                )
                                bin_medians.append(center_val)
                                fom_errors.append(fom_err)
                                if np.isfinite(center_val) and np.isfinite(fom_err):
                                    band_lower.append(center_val - fom_err)
                                    band_upper.append(center_val + fom_err)
                                else:
                                    band_lower.append(np.nan)
                                    band_upper.append(np.nan)
                            elif resolution_stat == 'mean':
                                center_val, spread_val = self._weighted_center(vals, wts, 'mean')
                                bin_medians.append(center_val)
                                fom_errors.append(np.nan)
                            else:
                                center_val, spread_val = self._weighted_center(vals, wts, 'median')
                                bin_medians.append(center_val)
                                fom_errors.append(np.nan)
                            if (not resolution_use_fom) and show_resolution_ci:
                                if resolution_stat == 'mean':
                                    lo = center_val - 2.0 * spread_val
                                    hi = center_val + 2.0 * spread_val
                                    if min_ang_res is not None:    
                                        lo = float(max(lo, min_ang_res))
                                    if max_ang_res is not None:
                                        hi = float(min(hi, max_ang_res))
                                    band_lower.append(lo)
                                    band_upper.append(float(hi))
                                else:
                                    q_lo = None
                                    q_hi = None
                                    if resolution_ci_percentiles is not None and len(resolution_ci_percentiles) == 2:
                                        try:
                                            q_lo = float(resolution_ci_percentiles[0])
                                            q_hi = float(resolution_ci_percentiles[1])
                                        except Exception:
                                            q_lo, q_hi = None, None
                                    if q_lo is None or q_hi is None:
                                        if resolution_ci_level is not None:
                                            try:
                                                lvl = float(resolution_ci_level)
                                                lvl = float(np.clip(lvl, 0.0, 1.0))
                                                alpha = 0.5 * (1.0 - lvl)
                                                q_lo = 100.0 * alpha
                                                q_hi = 100.0 * (1.0 - alpha)
                                            except Exception:
                                                q_lo, q_hi = 16.0, 84.0
                                        else:
                                            q_lo, q_hi = 16.0, 84.0
                                    if q_hi < q_lo:
                                        q_lo, q_hi = q_hi, q_lo
                                    resid = vals - center_val
                                    band_lower.append(center_val + self._weighted_percentile(resid, wts, q_lo))
                                    band_upper.append(center_val + self._weighted_percentile(resid, wts, q_hi))
                            else:
                                if not resolution_use_fom:
                                    band_lower.append(np.nan)
                                    band_upper.append(np.nan)
                            bin_counts.append(mask.sum())
                        else:
                            bin_medians.append(np.nan)
                            band_lower.append(np.nan)
                            band_upper.append(np.nan)
                            fom_errors.append(np.nan)
                            bin_counts.append(0)

                    bin_medians = np.array(bin_medians)
                    band_lower = np.array(band_lower)
                    band_upper = np.array(band_upper)
                    fom_errors = np.array(fom_errors)
                    bin_counts = np.array(bin_counts)
                    if min_ang_res is not None or max_ang_res is not None:
                        lo_lim = -np.inf
                        hi_lim = np.inf
                        try:
                            if min_ang_res is not None:
                                lo_lim = float(min_ang_res)
                        except Exception:
                            lo_lim = -np.inf
                        try:
                            if max_ang_res is not None:
                                hi_lim = float(max_ang_res)
                        except Exception:
                            hi_lim = np.inf
                        if np.isfinite(lo_lim) and np.isfinite(hi_lim) and hi_lim < lo_lim:
                            lo_lim, hi_lim = hi_lim, lo_lim

                        bin_medians = np.clip(bin_medians, lo_lim, hi_lim)
                        if show_resolution_ci or resolution_use_fom:
                            band_lower = np.clip(band_lower, lo_lim, hi_lim)
                            band_upper = np.clip(band_upper, lo_lim, hi_lim)
                            band_lower = np.minimum(band_lower, band_upper)
                    ci_lower = band_lower
                    ci_upper = band_upper
                    # print(fom_errors)
                    # Plot mean line vs log10(energy)
                    valid_bins = np.isfinite(bin_medians)
                    x_plot = bin_centers
                    self._draw_initial_energy_bins(
                        ax, (plot_type, resolution_stat, energy_axis, weight_by_eff),
                        iteration, bin_edges, bin_medians, bar_style, log10_x=False, positive=resolution_logy, show=show_initial)
                    if w_values is not None:
                        ax.text(0.02, 0.02, 'weighted by detector efficiency', transform=ax.transAxes, fontsize=8, color='0.3')
                    if bar_style:
                        band = (not resolution_use_fom) and show_resolution_ci
                        self._draw_energy_bars(
                            ax, bin_edges, x_plot, bin_medians,
                            lower=ci_lower if band else None, upper=ci_upper if band else None,
                            yerr=fom_errors if resolution_use_fom else None,
                            label=('FOM' if resolution_use_fom else ('Mean' if resolution_stat == 'mean' else 'Median')),
                            band_label=self._ci_band_label(resolution_stat, resolution_ci_percentiles, resolution_ci_level),
                            positive=resolution_logy,
                        )
                    elif resolution_use_fom:
                        valid_err = valid_bins & np.isfinite(fom_errors)
                        if np.any(valid_err):
                            ax.errorbar(
                                x_plot[valid_err],
                                bin_medians[valid_err],
                                yerr=fom_errors[valid_err],
                                fmt='o-',
                                linewidth=2,
                                markersize=8,
                                capsize=4,
                                label='FOM',
                            )
                            
                        else:
                            ax.plot(
                                x_plot[valid_bins],
                                bin_medians[valid_bins],
                                'o-',
                                linewidth=2,
                                markersize=8,
                                label='FOM',
                            )
                    elif show_resolution_ci and ci_lower is not None and ci_upper is not None:
                        valid_ci = valid_bins & np.isfinite(ci_lower) & np.isfinite(ci_upper)
                        if np.any(valid_ci):
                            q_lo, q_hi = 16.0, 84.0
                            ci_label = None
                            if resolution_stat == 'mean':
                                ci_label = 'Mean ± 2σ'
                            else:
                                if resolution_ci_percentiles is not None and len(resolution_ci_percentiles) == 2:
                                    try:
                                        q_lo = float(resolution_ci_percentiles[0])
                                        q_hi = float(resolution_ci_percentiles[1])
                                    except Exception:
                                        q_lo, q_hi = 16.0, 84.0
                                elif resolution_ci_level is not None:
                                    try:
                                        lvl = float(resolution_ci_level)
                                        lvl = float(np.clip(lvl, 0.0, 1.0))
                                        alpha = 0.5 * (1.0 - lvl)
                                        q_lo = 100.0 * alpha
                                        q_hi = 100.0 * (1.0 - alpha)
                                    except Exception:
                                        q_lo, q_hi = 16.0, 84.0
                                if q_hi < q_lo:
                                    q_lo, q_hi = q_hi, q_lo
                                ci_label = f"Residual band (p{q_lo:g}-p{q_hi:g})"
                            ax.plot(
                                x_plot[valid_ci],
                                ci_lower[valid_ci],
                                linestyle='--',
                                linewidth=1.5,
                                color='gray',
                                alpha=0.9,
                                label=str(ci_label),
                                zorder=1,
                            )
                            ax.plot(
                                x_plot[valid_ci],
                                ci_upper[valid_ci],
                                linestyle='--',
                                linewidth=1.5,
                                color='gray',
                                alpha=0.9,
                                label='_nolegend_',
                                zorder=1,
                            )
                    if not resolution_use_fom and not bar_style:
                        ax.plot(
                            x_plot[valid_bins],
                            bin_medians[valid_bins],
                            'o-',
                            linewidth=2,
                            markersize=8,
                            label=('Mean' if resolution_stat == 'mean' else 'Median'),
                        )
                    if resolution_logy:
                        ax.set_yscale('log')

                    if resolution_stat == 'mean':
                        try:
                            y0, y1 = ax.get_ylim()
                            if y0 < 1e-5:
                                ax.set_ylim(bottom=1e-5)
                        except Exception:
                            pass

                    ax.set_xlabel(self._energy_axis_label(energy_axis), fontsize=10)
                    self._decade_energy_xaxis(ax)
                    ax.set_ylabel('FOM (rad$^{-1}$)' if resolution_use_fom else 'Angular Resolution (radians)', fontsize=10)
                    ax.set_title('Angular FOM vs Energy' if resolution_use_fom else 'Angular Resolution vs Energy', fontsize=12)
                    ax.grid(True, alpha=0.3)
                    ax.legend()

                    # Add secondary y-axis in degrees (not used in FOM mode).
                    if not resolution_use_fom:
                        ax2 = ax.twinx()
                        ax2.set_ylabel('Angular Resolution (degrees)', fontsize=10)
                        ax2.set_yscale(ax.get_yscale())
                        ax2.set_ylim(np.rad2deg(ax.get_ylim()[0]), np.rad2deg(ax.get_ylim()[1]))
                        ax2.tick_params(axis='y')
                else:
                    ax.text(0.5, 0.5, 'No valid data', ha='center', va='center',
                            transform=ax.transAxes, fontsize=14)
            else:
                ax.text(0.5, 0.5, 'Data not available\nProvide resolution_per_event and resolution_params',
                        ha='center', va='center', transform=ax.transAxes, fontsize=12)

        elif plot_type == self.PLOT_POINTSOURCE_FOM_VS_ENERGY:
            # Plot binned pointsource FoM vs log10(energy)
            resolution_per_event = kwargs.get('angular_resolution_per_event', None)
            effective_area_per_event = kwargs.get('effective_area_per_event', None)
            signal_event_params = kwargs.get('resolution_params', None)
            if signal_event_params is None:
                signal_event_params = kwargs.get('effective_area_params', None)
            if signal_event_params is None:
                signal_event_params = kwargs.get('signal_event_params', None)
            n_bins = kwargs.get('n_energy_bins', 10)
            energy_range = kwargs.get('energy_range', None)
            fom_min_resolution = kwargs.get('resolution_fom_min_resolution', 1e-12)
            # Dedicated to this plot only: does not fall back to the generic
            # 'resolution_logy' or to the angular/energy-resolution/effective-area
            # plots' keys, so e.g. setting only 'ps_fom_logy' never affects them.
            resolution_logy = bool(kwargs.get('ps_fom_logy', False))

            if (
                resolution_per_event is not None
                and effective_area_per_event is not None
                and signal_event_params is not None
            ):
                if isinstance(resolution_per_event, torch.Tensor):
                    res_values = resolution_per_event.clone().detach().cpu().numpy().flatten()
                else:
                    res_values = np.array(resolution_per_event).flatten()

                if isinstance(effective_area_per_event, torch.Tensor):
                    aeff_values = effective_area_per_event.clone().detach().cpu().numpy().flatten()
                else:
                    aeff_values = np.array(effective_area_per_event).flatten()

                energy_values = []
                for event_params in signal_event_params:
                    if isinstance(event_params, dict) and 'energy' in event_params:
                        energy = event_params['energy']
                        if isinstance(energy, torch.Tensor):
                            energy_values.append(energy.detach().cpu().item())
                        else:
                            energy_values.append(float(energy))

                energy_values = np.array(energy_values)

                n = min(len(res_values), len(aeff_values), len(energy_values))
                if n > 0:
                    res_values = res_values[:n]
                    aeff_values = aeff_values[:n]
                    energy_values = energy_values[:n]

                valid_mask = (
                    np.isfinite(res_values)
                    & np.isfinite(aeff_values)
                    & np.isfinite(energy_values)
                    & (energy_values > 0)
                )
                res_values = res_values[valid_mask]
                aeff_values = aeff_values[valid_mask]
                energy_values = energy_values[valid_mask]

                if energy_range is not None and len(energy_range) == 2:
                    try:
                        emin, emax = float(energy_range[0]), float(energy_range[1])
                        if emax < emin:
                            emin, emax = emax, emin
                        range_mask = (energy_values >= emin) & (energy_values <= emax)
                        res_values = res_values[range_mask]
                        aeff_values = aeff_values[range_mask]
                        energy_values = energy_values[range_mask]
                    except Exception:
                        pass

                if len(res_values) > 0 and len(aeff_values) > 0 and len(energy_values) > 0:
                    log_energy_min = np.log10(energy_values.min())
                    log_energy_max = np.log10(energy_values.max())
                    bin_edges = np.logspace(log_energy_min, log_energy_max, n_bins + 1)
                    bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])

                    bin_fom = []
                    bin_fom_err = []
                    for i in range(n_bins):
                        mask = (energy_values >= bin_edges[i]) & (energy_values < bin_edges[i + 1])
                        if mask.sum() > 0:
                            fval, ferr = self._compute_pointsource_fom_from_resolution_and_aeff(
                                res_values[mask],
                                aeff_values[mask],
                                min_resolution=fom_min_resolution,
                            )
                            bin_fom.append(fval)
                            bin_fom_err.append(ferr)
                        else:
                            bin_fom.append(np.nan)
                            bin_fom_err.append(np.nan)

                    bin_fom = np.array(bin_fom)
                    bin_fom_err = np.array(bin_fom_err)
                    valid_bins = np.isfinite(bin_fom)
                    if resolution_logy:
                        valid_bins = valid_bins & (bin_fom > 0)
                    x_plot = bin_centers

                    valid_err = valid_bins & np.isfinite(bin_fom_err)
                    if np.any(valid_err):
                        ax.errorbar(
                            x_plot[valid_err],
                            bin_fom[valid_err],
                            yerr=bin_fom_err[valid_err],
                            fmt='o-',
                            linewidth=2,
                            markersize=8,
                            capsize=4,
                            label='Pointsource FoM',
                        )
                    else:
                        ax.plot(
                            x_plot[valid_bins],
                            bin_fom[valid_bins],
                            'o-',
                            linewidth=2,
                            markersize=8,
                            label='Pointsource FoM',
                        )

                    ax.set_xlabel('Energy (GeV)', fontsize=10)
                    self._decade_energy_xaxis(ax)
                    ax.set_ylabel('Pointsource FoM', fontsize=10)
                    ax.set_title('Pointsource FoM vs Energy', fontsize=12)
                    ax.grid(True, alpha=0.3)
                    if resolution_logy:
                        ax.set_yscale('log')
                    ax.legend()
                else:
                    ax.text(0.5, 0.5, 'No valid data', ha='center', va='center',
                            transform=ax.transAxes, fontsize=14)
            else:
                ax.text(
                    0.5,
                    0.5,
                    'Data not available\nProvide resolution_per_event, effective_area_per_event, and event params',
                    ha='center',
                    va='center',
                    transform=ax.transAxes,
                    fontsize=12,
                )

        elif plot_type == self.PLOT_EFFECTIVE_AREA_VS_ENERGY:
            # Plot binned (mean or median) effective area vs energy, from the same
            # per-event 'effective_area_per_event' + event params used by
            # 'pointsource_fom_vs_energy'. Unlike the resolution/FoM-vs plots, there is
            # no 'fom' aggregation here - effective area isn't a resolution, so a FOM
            # transform (1/r^2-style) doesn't apply; only 'mean'/'median' are supported
            # for resolution_stat, same as the other vs-energy plots otherwise.
            effective_area_per_event = kwargs.get('effective_area_per_event', None)
            signal_event_params = kwargs.get('resolution_params', None)
            if signal_event_params is None:
                signal_event_params = kwargs.get('effective_area_params', None)
            if signal_event_params is None:
                signal_event_params = kwargs.get('signal_event_params', None)
            n_bins = kwargs.get('n_energy_bins', 10)
            resolution_stat = kwargs.get('resolution_stat', None)
            if resolution_stat is None and bool(kwargs.get('resolution_use_mean', False)):
                resolution_stat = 'mean'
            resolution_stat = str(resolution_stat).lower() if resolution_stat is not None else 'median'
            if resolution_stat not in ('median', 'mean'):
                resolution_stat = 'median'
            show_resolution_ci = bool(kwargs.get('show_resolution_ci', False))
            resolution_ci_percentiles = kwargs.get('resolution_ci_percentiles', None)
            resolution_ci_level = kwargs.get('resolution_ci_level', None)
            energy_range = kwargs.get('energy_range', None)
            # Dedicated to this plot only: does not fall back to the generic
            # 'resolution_logy' or to the angular/energy-resolution/FoM plots' keys.
            resolution_logy = bool(kwargs.get('effective_area_logy', False))
            # A_eff is a function of the neutrino energy: energy_axis defaults to 'neutrino' here.
            energy_axis = kwargs.get('energy_axis', 'neutrino')
            bar_style = kwargs.get('energy_plot_style', 'line') == 'bars'
            show_initial = bool(kwargs.get('show_initial_geometry', True))  # grey bins of the first iteration seen

            if effective_area_per_event is not None and signal_event_params is not None:
                if isinstance(effective_area_per_event, torch.Tensor):
                    aeff_values = effective_area_per_event.clone().detach().cpu().numpy().flatten()
                else:
                    aeff_values = np.array(effective_area_per_event).flatten()

                energy_values = self._event_energies(signal_event_params, energy_axis)

                n = min(len(aeff_values), len(energy_values))
                if n > 0:
                    aeff_values = aeff_values[:n]
                    energy_values = energy_values[:n]

                valid_mask = np.isfinite(aeff_values) & np.isfinite(energy_values) & (energy_values > 0)
                aeff_values = aeff_values[valid_mask]
                energy_values = energy_values[valid_mask]

                if energy_range is not None and len(energy_range) == 2:
                    try:
                        emin, emax = float(energy_range[0]), float(energy_range[1])
                        if emax < emin:
                            emin, emax = emax, emin
                        range_mask = (energy_values >= emin) & (energy_values <= emax)
                        aeff_values = aeff_values[range_mask]
                        energy_values = energy_values[range_mask]
                    except Exception:
                        pass

                if resolution_logy:
                    pos_mask = aeff_values > 0
                    aeff_values = aeff_values[pos_mask]
                    energy_values = energy_values[pos_mask]

                if len(aeff_values) > 0 and len(energy_values) > 0:
                    log_energy_min = np.log10(energy_values.min())
                    log_energy_max = np.log10(energy_values.max())
                    bin_edges = np.logspace(log_energy_min, log_energy_max, n_bins + 1)
                    bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])  # Geometric mean for log scale

                    bin_medians = []
                    band_lower = []
                    band_upper = []

                    for i in range(n_bins):
                        mask = (energy_values >= bin_edges[i]) & (energy_values < bin_edges[i + 1])
                        if mask.sum() > 0:
                            vals = np.array(aeff_values[mask], dtype=float)
                            if resolution_stat == 'mean':
                                center_val = float(np.nanmean(vals))
                                spread_val = float(np.nanstd(vals))
                            else:
                                center_val = float(np.nanmedian(vals))
                                spread_val = np.nan
                            bin_medians.append(center_val)
                            if show_resolution_ci:
                                if resolution_stat == 'mean':
                                    band_lower.append(center_val - 2.0 * spread_val)
                                    band_upper.append(center_val + 2.0 * spread_val)
                                else:
                                    q_lo = None
                                    q_hi = None
                                    if resolution_ci_percentiles is not None and len(resolution_ci_percentiles) == 2:
                                        try:
                                            q_lo = float(resolution_ci_percentiles[0])
                                            q_hi = float(resolution_ci_percentiles[1])
                                        except Exception:
                                            q_lo, q_hi = None, None
                                    if q_lo is None or q_hi is None:
                                        if resolution_ci_level is not None:
                                            try:
                                                lvl = float(resolution_ci_level)
                                                lvl = float(np.clip(lvl, 0.0, 1.0))
                                                alpha = 0.5 * (1.0 - lvl)
                                                q_lo = 100.0 * alpha
                                                q_hi = 100.0 * (1.0 - alpha)
                                            except Exception:
                                                q_lo, q_hi = 16.0, 84.0
                                        else:
                                            q_lo, q_hi = 16.0, 84.0
                                    if q_hi < q_lo:
                                        q_lo, q_hi = q_hi, q_lo
                                    resid = vals - center_val
                                    band_lower.append(center_val + np.nanpercentile(resid, q_lo))
                                    band_upper.append(center_val + np.nanpercentile(resid, q_hi))
                            else:
                                band_lower.append(np.nan)
                                band_upper.append(np.nan)
                        else:
                            bin_medians.append(np.nan)
                            band_lower.append(np.nan)
                            band_upper.append(np.nan)

                    bin_medians = np.array(bin_medians)
                    band_lower = np.array(band_lower)
                    band_upper = np.array(band_upper)

                    valid_bins = np.isfinite(bin_medians)
                    if resolution_logy:
                        valid_bins = valid_bins & (bin_medians > 0)

                    if show_resolution_ci:
                        valid_ci = valid_bins & np.isfinite(band_lower) & np.isfinite(band_upper)
                        if np.any(valid_ci):
                            q_lo, q_hi = 16.0, 84.0
                            if resolution_stat == 'mean':
                                ci_label = 'Mean ± 2σ'
                            else:
                                if resolution_ci_percentiles is not None and len(resolution_ci_percentiles) == 2:
                                    try:
                                        q_lo = float(resolution_ci_percentiles[0])
                                        q_hi = float(resolution_ci_percentiles[1])
                                    except Exception:
                                        q_lo, q_hi = 16.0, 84.0
                                elif resolution_ci_level is not None:
                                    try:
                                        lvl = float(resolution_ci_level)
                                        lvl = float(np.clip(lvl, 0.0, 1.0))
                                        alpha = 0.5 * (1.0 - lvl)
                                        q_lo = 100.0 * alpha
                                        q_hi = 100.0 * (1.0 - alpha)
                                    except Exception:
                                        q_lo, q_hi = 16.0, 84.0
                                if q_hi < q_lo:
                                    q_lo, q_hi = q_hi, q_lo
                                ci_label = f"Residual band (p{q_lo:g}-p{q_hi:g})"
                            # ax.fill_between(
                            #     bin_centers[valid_ci],
                            #     band_lower[valid_ci],
                            #     band_upper[valid_ci],
                            #     alpha=0.2,
                            #     label=str(ci_label),
                            #     zorder=1,
                            # )

                    self._draw_initial_energy_bins(ax, (plot_type, resolution_stat, energy_axis), iteration, bin_edges,
                                                   bin_medians, bar_style, positive=resolution_logy, show=show_initial)
                    if bar_style:
                        self._draw_energy_bars(
                            ax, bin_edges, bin_centers, bin_medians,
                            lower=band_lower if show_resolution_ci else None,
                            upper=band_upper if show_resolution_ci else None,
                            label=('Mean' if resolution_stat == 'mean' else 'Median'),
                            band_label=self._ci_band_label(resolution_stat, resolution_ci_percentiles, resolution_ci_level),
                            color='orange', positive=resolution_logy,
                        )
                    else:
                        ax.plot(
                            bin_centers[valid_bins],
                            bin_medians[valid_bins],
                            'o-',
                            linewidth=2,
                            markersize=8,
                            label=('Mean' if resolution_stat == 'mean' else 'Median'),
                            color='orange',
                        )

                    ax.set_xlabel(self._energy_axis_label(energy_axis), fontsize=10)
                    ax.set_ylabel('Effective Area (m$^2$)', fontsize=10)
                    ax.set_title('Effective Area vs Energy', fontsize=12)
                    self._decade_energy_xaxis(ax)
                    if resolution_logy:
                        ax.set_yscale('log')
                    ax.grid(True, alpha=0.3, which='both')
                    ax.legend()
                else:
                    ax.text(0.5, 0.5, 'No valid data', ha='center', va='center',
                           transform=ax.transAxes, fontsize=14)
            else:
                ax.text(0.5, 0.5, 'Data not available\nProvide effective_area_per_event and event params',
                       ha='center', va='center', transform=ax.transAxes, fontsize=12)

        elif plot_type == self.PLOT_ENERGY_RESOLUTION_VS_ENERGY:
            # Plot binned energy resolution vs energy
            resolution_per_event = kwargs.get('energy_resolution_per_event', None)
            signal_event_params = kwargs.get('resolution_params', None)
            n_bins = kwargs.get('n_energy_bins', 10)
            use_relative_energy = kwargs.get('use_relative_energy', False)
            resolution_stat = kwargs.get('resolution_stat', None)
            if resolution_stat is None and bool(kwargs.get('resolution_use_mean', False)):
                resolution_stat = 'mean'
            resolution_stat = str(resolution_stat).lower() if resolution_stat is not None else 'median'
            if resolution_stat not in ('median', 'mean', 'fom'):
                resolution_stat = 'median'
            resolution_use_fom = bool(kwargs.get('resolution_use_fom', False)) or resolution_stat == 'fom'
            if resolution_use_fom:
                resolution_stat = 'fom'
            resolution_fom_min_resolution = kwargs.get('resolution_fom_min_resolution', 1e-12)
            show_resolution_ci = bool(kwargs.get('show_resolution_ci', False))
            resolution_ci_percentiles = kwargs.get('resolution_ci_percentiles', None)
            resolution_ci_level = kwargs.get('resolution_ci_level', None)
            energy_range = kwargs.get('energy_range', None)
            # Dedicated to this plot only: does not fall back to the generic
            # 'resolution_logy' or to the angular-resolution/FoM/effective-area
            # plots' keys.
            resolution_logy = bool(kwargs.get('resolution_logy_energy', False))
            energy_axis = kwargs.get('energy_axis', None)  # 'neutrino' | 'muon' | None (the params' 'energy')
            bar_style = kwargs.get('energy_plot_style', 'line') == 'bars'
            # weight_by_efficiency: per-bin mean/median/band weighted by detector_efficiency_per_event.
            weight_by_eff = bool(kwargs.get('weight_by_efficiency', False))
            show_initial = bool(kwargs.get('show_initial_geometry', True))  # grey bins of the first iteration seen

            if resolution_per_event is not None and signal_event_params is not None:
                # Convert to numpy
                if isinstance(resolution_per_event, torch.Tensor):
                    res_values = resolution_per_event.clone().detach().cpu().numpy().flatten()
                else:
                    res_values = np.array(resolution_per_event).flatten()
                if kwargs.get('energy_resolution_units', None) == 'log10':
                    # sigma of log10 E (AnalysisLoss), shown as the relative resolution sigma_E / E
                    res_values = res_values * np.log(10.0)
                    use_relative_energy = True

                # Extract energy values from event parameters
                energy_values = self._event_energies(signal_event_params, energy_axis)
                w_values = self._efficiency_weights(kwargs, len(res_values)) if weight_by_eff else None

                # Filter out NaN/Inf values
                valid_mask = np.isfinite(res_values) & np.isfinite(energy_values) & (energy_values > 0)
                res_values = res_values[valid_mask]
                energy_values = energy_values[valid_mask]
                w_values = None if w_values is None else w_values[valid_mask]

                if energy_range is not None and len(energy_range) == 2:
                    try:
                        emin, emax = float(energy_range[0]), float(energy_range[1])
                        if emax < emin:
                            emin, emax = emax, emin
                        range_mask = (energy_values >= emin) & (energy_values <= emax)
                        res_values = res_values[range_mask]
                        energy_values = energy_values[range_mask]
                        w_values = None if w_values is None else w_values[range_mask]
                    except Exception:
                        pass

                if resolution_logy:
                    pos_mask = np.array(res_values) > 0
                    res_values = np.array(res_values)[pos_mask]
                    energy_values = np.array(energy_values)[pos_mask]
                    w_values = None if w_values is None else w_values[pos_mask]
                
                if len(res_values) > 0 and len(energy_values) > 0:
                    # Create logarithmic bins for energy
                    log_energy_min = np.log10(energy_values.min())
                    log_energy_max = np.log10(energy_values.max())
                    bin_edges = np.logspace(log_energy_min, log_energy_max, n_bins + 1)
                    bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])  # Geometric mean for log scale
                    
                    # Compute binned statistics
                    bin_medians = []
                    band_lower = []
                    band_upper = []
                    fom_errors = []
                    bin_counts = []
                    
                    for i in range(n_bins):
                        mask = (energy_values >= bin_edges[i]) & (energy_values < bin_edges[i+1])
                        if mask.sum() > 0:
                            vals = np.array(res_values[mask], dtype=float)
                            wts = None if w_values is None else w_values[mask]
                            if resolution_use_fom:
                                center_val, fom_err = self._compute_fom_from_resolution(
                                    vals,
                                    min_resolution=resolution_fom_min_resolution,
                                )
                                bin_medians.append(center_val)
                                fom_errors.append(fom_err)
                                if np.isfinite(center_val) and np.isfinite(fom_err):
                                    band_lower.append(center_val - fom_err)
                                    band_upper.append(center_val + fom_err)
                                else:
                                    band_lower.append(np.nan)
                                    band_upper.append(np.nan)
                            elif resolution_stat == 'mean':
                                center_val, spread_val = self._weighted_center(vals, wts, 'mean')
                                bin_medians.append(center_val)
                                fom_errors.append(np.nan)
                            else:
                                center_val, spread_val = self._weighted_center(vals, wts, 'median')
                                bin_medians.append(center_val)
                                fom_errors.append(np.nan)
                            if (not resolution_use_fom) and show_resolution_ci:
                                if resolution_stat == 'mean':
                                    band_lower.append(center_val - 2.0 * spread_val)
                                    band_upper.append(center_val + 2.0 * spread_val)
                                else:
                                    q_lo = None
                                    q_hi = None
                                    if resolution_ci_percentiles is not None and len(resolution_ci_percentiles) == 2:
                                        try:
                                            q_lo = float(resolution_ci_percentiles[0])
                                            q_hi = float(resolution_ci_percentiles[1])
                                        except Exception:
                                            q_lo, q_hi = None, None
                                    if q_lo is None or q_hi is None:
                                        if resolution_ci_level is not None:
                                            try:
                                                lvl = float(resolution_ci_level)
                                                lvl = float(np.clip(lvl, 0.0, 1.0))
                                                alpha = 0.5 * (1.0 - lvl)
                                                q_lo = 100.0 * alpha
                                                q_hi = 100.0 * (1.0 - alpha)
                                            except Exception:
                                                q_lo, q_hi = 16.0, 84.0
                                        else:
                                            q_lo, q_hi = 16.0, 84.0
                                    if q_hi < q_lo:
                                        q_lo, q_hi = q_hi, q_lo
                                    resid = vals - center_val
                                    band_lower.append(center_val + self._weighted_percentile(resid, wts, q_lo))
                                    band_upper.append(center_val + self._weighted_percentile(resid, wts, q_hi))
                            else:
                                if not resolution_use_fom:
                                    band_lower.append(np.nan)
                                    band_upper.append(np.nan)
                            bin_counts.append(mask.sum())
                        else:
                            bin_medians.append(np.nan)
                            band_lower.append(np.nan)
                            band_upper.append(np.nan)
                            fom_errors.append(np.nan)
                            bin_counts.append(0)
                    
                    bin_medians = np.array(bin_medians)
                    band_lower = np.array(band_lower)
                    band_upper = np.array(band_upper)
                    fom_errors = np.array(fom_errors)
                    bin_counts = np.array(bin_counts)

                    ci_lower = band_lower
                    ci_upper = band_upper
                    
                    # Plot with error bars
                    valid_bins = np.isfinite(bin_medians)
                    if resolution_logy:
                        valid_bins = valid_bins & (np.array(bin_medians) > 0)
                    self._draw_initial_energy_bins(
                        ax, (plot_type, resolution_stat, energy_axis, weight_by_eff, use_relative_energy),
                        iteration, bin_edges, bin_medians, bar_style, log10_x=False, positive=resolution_logy, show=show_initial)
                    if w_values is not None:
                        ax.text(0.02, 0.02, 'weighted by detector efficiency', transform=ax.transAxes, fontsize=8, color='0.3')
                    if bar_style:
                        band = (not resolution_use_fom) and show_resolution_ci
                        self._draw_energy_bars(
                            ax, bin_edges, bin_centers, bin_medians,
                            lower=ci_lower if band else None, upper=ci_upper if band else None,
                            yerr=fom_errors if resolution_use_fom else None,
                            label=('FOM' if resolution_use_fom else ('Mean' if resolution_stat == 'mean' else 'Median')),
                            band_label=self._ci_band_label(resolution_stat, resolution_ci_percentiles, resolution_ci_level),
                            positive=resolution_logy,
                        )
                    elif resolution_use_fom:
                        valid_err = valid_bins & np.isfinite(fom_errors)
                        if np.any(valid_err):
                            ax.errorbar(
                                bin_centers[valid_err],
                                bin_medians[valid_err],
                                yerr=fom_errors[valid_err],
                                fmt='o-',
                                linewidth=2,
                                markersize=8,
                                capsize=4,
                                label='FOM',
                            )
                        else:
                            ax.plot(
                                bin_centers[valid_bins],
                                bin_medians[valid_bins],
                                'o-',
                                linewidth=2,
                                markersize=8,
                                label='FOM',
                            )
                    elif show_resolution_ci and ci_lower is not None and ci_upper is not None:
                        valid_ci = valid_bins & np.isfinite(ci_lower) & np.isfinite(ci_upper)
                        if np.any(valid_ci):
                            q_lo, q_hi = 16.0, 84.0
                            ci_label = None
                            if resolution_stat == 'mean':
                                ci_label = 'Mean ± 2σ'
                            else:
                                if resolution_ci_percentiles is not None and len(resolution_ci_percentiles) == 2:
                                    try:
                                        q_lo = float(resolution_ci_percentiles[0])
                                        q_hi = float(resolution_ci_percentiles[1])
                                    except Exception:
                                        q_lo, q_hi = 16.0, 84.0
                                elif resolution_ci_level is not None:
                                    try:
                                        lvl = float(resolution_ci_level)
                                        lvl = float(np.clip(lvl, 0.0, 1.0))
                                        alpha = 0.5 * (1.0 - lvl)
                                        q_lo = 100.0 * alpha
                                        q_hi = 100.0 * (1.0 - alpha)
                                    except Exception:
                                        q_lo, q_hi = 16.0, 84.0
                                if q_hi < q_lo:
                                    q_lo, q_hi = q_hi, q_lo
                                ci_label = f"Residual band (p{q_lo:g}-p{q_hi:g})"
                            ax.fill_between(
                                bin_centers[valid_ci],
                                ci_lower[valid_ci],
                                ci_upper[valid_ci],
                                alpha=0.2,
                                label=str(ci_label),
                                zorder=1,
                            )
                    if not resolution_use_fom and not bar_style:
                        ax.plot(
                            bin_centers[valid_bins],
                            bin_medians[valid_bins],
                            'o-',
                            linewidth=2,
                            markersize=8,
                            label=('Mean' if resolution_stat == 'mean' else 'Median'),
                        )
                    
                    ax.set_xlabel(self._energy_axis_label(energy_axis), fontsize=10)
                    if resolution_use_fom:
                        ax.set_ylabel('FOM (dimensionless)' if use_relative_energy else 'FOM (GeV$^{-1}$)', fontsize=10)
                        ax.set_title('Energy FOM vs Energy', fontsize=12)
                    elif use_relative_energy:
                        ax.set_ylabel('Relative Energy Resolution (ΔE/E)', fontsize=10)
                        ax.set_title(f'Relative Energy Resolution vs Energy', fontsize=12)
                    else:
                        ax.set_ylabel('Energy Resolution (GeV)', fontsize=10)
                        ax.set_title(f'Energy Resolution vs Energy', fontsize=12)
                    
                    self._decade_energy_xaxis(ax)
                    if resolution_logy:
                        ax.set_yscale('log')
                    ax.grid(True, alpha=0.3, which='both')
                    ax.legend()
                else:
                    ax.text(0.5, 0.5, 'No valid data', ha='center', va='center', 
                           transform=ax.transAxes, fontsize=14)
            else:
                ax.text(0.5, 0.5, 'Data not available\nProvide resolution_per_event and signal_event_params', 
                       ha='center', va='center', transform=ax.transAxes, fontsize=12)
        
        elif plot_type == self.PLOT_EVENTS_VS_ENERGY:
            # Expected detected events per energy bin over events_live_time (s, default 10 yr):
            # live_time * sum(event_rate_per_event) / number of events, with the rates from AnalysisLoss
            # (sim weight * N_gen * detector efficiency * total flux, in Hz). Pooled batches are
            # normalised by the pooled count, so repeats need no extra scaling.
            #   energy_axis: 'neutrino' (default) | 'muon' (at the detector) | None (the params' 'energy')
            #   energy_plot_style: 'bars' (default) | 'line'
            #   events_with_selection: also multiply by selection_efficiency_per_event (default False)
            #   events_logy (default True); show_resolution_ci: MC statistical errors per bin
            rates = kwargs.get('event_rate_per_event', None)
            event_params = kwargs.get('resolution_params', None) or kwargs.get('effective_area_params', None)
            live_time = float(kwargs.get('events_live_time', 10 * 365.25 * 24 * 3600))
            years = live_time / (365.25 * 24 * 3600)
            n_bins = kwargs.get('n_energy_bins', 10)
            energy_range = kwargs.get('energy_range', None)
            energy_axis = kwargs.get('energy_axis', 'neutrino')
            bar_style = kwargs.get('energy_plot_style', 'bars') == 'bars'
            show_initial = bool(kwargs.get('show_initial_geometry', True))  # grey bins of the first iteration seen
            events_logy = bool(kwargs.get('events_logy', True))
            show_errors = bool(kwargs.get('show_resolution_ci', False))

            if rates is not None and event_params:
                to_np = lambda x: (x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)).astype(float).reshape(-1)
                rate_values = to_np(rates)
                selection = kwargs.get('selection_efficiency_per_event', None)
                if kwargs.get('events_with_selection', False) and selection is not None:
                    rate_values = rate_values * to_np(selection)
                energy_values = self._event_energies(event_params, energy_axis)
                n = min(len(rate_values), len(energy_values))
                rate_values, energy_values = rate_values[:n], energy_values[:n]
                n_events = n  # every generated event counts in the normalisation, detected or not
                valid_mask = np.isfinite(rate_values) & np.isfinite(energy_values) & (energy_values > 0)
                if energy_range is not None and len(energy_range) == 2:
                    emin, emax = sorted(float(e) for e in energy_range)
                    valid_mask &= (energy_values >= emin) & (energy_values <= emax)
                rate_values, energy_values = rate_values[valid_mask], energy_values[valid_mask]

                if n_events > 0 and len(energy_values) > 0 and energy_values.max() > energy_values.min():
                    bin_edges = np.logspace(np.log10(energy_values.min()), np.log10(energy_values.max()), n_bins + 1)
                    bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
                    scale = live_time / n_events
                    counts = scale * np.histogram(energy_values, bin_edges, weights=rate_values)[0]
                    errors = scale * np.sqrt(np.histogram(energy_values, bin_edges, weights=rate_values ** 2)[0])
                    label = f'{years:g} yr: {counts.sum():.3g} events'
                    self._draw_initial_energy_bins(
                        ax, (plot_type, energy_axis, live_time, bool(kwargs.get('events_with_selection', False))), iteration,
                        bin_edges, counts, bar_style, positive=events_logy, show=show_initial)
                    if bar_style:
                        self._draw_energy_bars(ax, bin_edges, bin_centers, counts,
                                               yerr=errors if show_errors else None,
                                               label=label, color='C2', positive=events_logy)
                    else:
                        ok = np.isfinite(counts) & ((counts > 0) if events_logy else True)
                        ax.errorbar(bin_centers[ok], counts[ok], yerr=errors[ok] if show_errors else None,
                                    fmt='o-', linewidth=2, markersize=8, capsize=4, color='C2', label=label)
                    self._decade_energy_xaxis(ax)
                    if events_logy and np.any(counts > 0):
                        ax.set_yscale('log')
                    ax.set_xlabel(self._energy_axis_label(energy_axis), fontsize=10)
                    ax.set_ylabel('Expected detected events per bin', fontsize=10)
                    ax.set_title(f'Detected Events vs Energy ({years:g} yr)', fontsize=12)
                    ax.grid(True, alpha=0.3, which='both')
                    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,), numticks=50))
                    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
                    ax.yaxis.set_minor_locator(NullLocator())
                    ax.legend()
                else:
                    ax.text(0.5, 0.5, 'No valid data', ha='center', va='center',
                            transform=ax.transAxes, fontsize=14)
            else:
                ax.text(0.5, 0.5, 'Data not available\nProvide event_rate_per_event (AnalysisLoss) and event params',
                        ha='center', va='center', transform=ax.transAxes, fontsize=12)

        elif plot_type == self.PLOT_LOSS_COMPONENTS:
            # Loss components plot from loss dictionary.
            #
            # moving_average_losses: optional list of loss names (keys of loss_dict) whose
            # raw series should be drawn faded, with a moving average (window
            # moving_average_window, default 10) overlaid at normal opacity. Total Loss
            # sums the moving-average values for those losses (and the raw values for
            # everything else), so it reflects the same smoothing shown for each component.
            loss_dict = kwargs.get('loss_dict', None)
            loss_filter_list = kwargs.get('loss_filter', [])
            loss_weights_dict = kwargs.get('loss_weights_dict', None)
            loss_iterations_dict = kwargs.get('loss_iterations_dict', None)
            moving_average_losses = set(kwargs.get('moving_average_losses', []) or [])
            moving_average_window = kwargs.get('moving_average_window', 10)
            if loss_dict is not None and isinstance(loss_dict, dict) and loss_dict:
                # Per-loss series actually used for the Total Loss sum below: the moving
                # average where requested, otherwise the raw (gap-filled) history.
                totals_input = {}

                # Plot each loss component
                for loss_name, loss_history in loss_dict.items():
                    if loss_name in loss_filter_list:
                        continue
                    if loss_weights_dict is not None and loss_name in loss_weights_dict:
                        weight = loss_weights_dict[loss_name]
                        if weight == 0.0:
                            continue
                    use_moving_average = loss_name in moving_average_losses

                    if loss_iterations_dict is not None:
                        iterations = loss_iterations_dict.get(loss_name, None)
                        if iterations is not None and len(iterations) == len(loss_history):
                            # If iterations have gaps, we need to handle missing iterations
                            # Create a full range from 0 to max iteration
                            max_iter = max(iterations)
                            full_range = list(range(max_iter + 1))

                            # Create loss values array with None for missing iterations
                            full_loss_history = []
                            iter_idx = 0
                            for i in full_range:
                                if iter_idx < len(iterations) and iterations[iter_idx] == i:
                                    full_loss_history.append(loss_history[iter_idx])
                                    iter_idx += 1
                                else:
                                    full_loss_history.append(None)

                            if use_moving_average:
                                smoothed = self._moving_average(full_loss_history, moving_average_window)
                                line, = ax.plot(full_range, full_loss_history, alpha=0.25, linewidth=2)
                                ax.plot(full_range, smoothed, label=loss_name, color=line.get_color(),
                                        alpha=0.9, linewidth=2)
                                totals_input[loss_name] = list(smoothed)
                            else:
                                # Plot with gaps handled
                                ax.plot(full_range, full_loss_history, label=loss_name, alpha=0.8, linewidth=2)
                                totals_input[loss_name] = full_loss_history
                            continue
                    if loss_history and len(loss_history) > 0:
                        if use_moving_average:
                            smoothed = self._moving_average(loss_history, moving_average_window)
                            line, = ax.plot(loss_history, alpha=0.25, linewidth=2)
                            ax.plot(smoothed, label=loss_name, color=line.get_color(), alpha=0.9, linewidth=2)
                            totals_input[loss_name] = list(smoothed)
                        else:
                            ax.plot(loss_history, label=loss_name, alpha=0.8, linewidth=2)
                            totals_input[loss_name] = loss_history

                # Calculate and plot total loss (sum of all components, using the
                # moving-average series in place of the raw one for smoothed losses).
                # Find the maximum length of all loss histories
                max_length = max(len(history) for history in totals_input.values() if history)

                # Calculate total loss at each iteration
                total_loss = []
                for i in range(max_length):
                    iteration_total = 0.0
                    for loss_name, loss_history in totals_input.items():
                        if loss_weights_dict is not None and loss_name in loss_weights_dict:
                            weight = loss_weights_dict[loss_name]
                            if weight == 0.0:
                                continue
                        if loss_history and i < len(loss_history):
                            val = loss_history[i]
                            if val is not None and np.isfinite(val):
                                iteration_total += val
                    total_loss.append(iteration_total)

                # Plot total loss with a distinct style
                ax.plot(total_loss, label='Total Loss', color='black',
                       linewidth=3, linestyle='--', alpha=0.9)

                ax.set_title(f"Loss Components")
                ax.set_xlabel("Iteration")
                ax.set_ylabel("Loss Value")
                ax.legend(loc='best', fontsize='small')
                ax.grid(True, alpha=0.3)

                # Use log scale if all values are positive
                all_values = [val for history in totals_input.values() for val in history if val is not None and np.isfinite(val) and val != 0]
                all_values.extend(total_loss)
                if all_values and all(val > 0 for val in all_values):
                    ax.set_yscale('log')
                    # Set y-axis limits
                    min_val = min(all_values) if all_values else 1e-4
                    max_val = max(total_loss) if total_loss else 1.0

                    # Set lower limit to 1e-4 if any loss reaches that value
                    if min_val <= 1e-4:
                        ax.set_ylim(bottom=1e-4)

                    # Adjust upper limit based on total loss with some margin
                    ax.set_ylim(top=max_val * 1.5)
            else:
                ax.text(0.5, 0.5, "Loss dictionary not available or empty\n(Pass 'loss_dict' in kwargs)",
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_UW_LOSS_COMPONENTS:
            # Unweighted loss components plot from unweighted loss dictionary.
            #
            # moving_average_losses: optional list of loss names (keys of uw_loss_dict)
            # whose (normalized) raw series should be drawn faded, with a moving average
            # (window moving_average_window, default 10) overlaid at normal opacity.
            uw_loss_dict = kwargs.get('uw_loss_dict', None)
            loss_weights_dict = kwargs.get('loss_weights_dict', None)
            loss_iterations_dict = kwargs.get('loss_iterations_dict', None)
            moving_average_losses = set(kwargs.get('moving_average_losses', []) or [])
            moving_average_window = kwargs.get('moving_average_window', 10)
            if uw_loss_dict is not None and isinstance(uw_loss_dict, dict) and uw_loss_dict:
                # Plot each unweighted loss component
                for loss_name, loss_history in uw_loss_dict.items():
                    if loss_history and len(loss_history) > 0:
                        # transform each component to [1, 0] range for better visibility (min at 0, max at 1)
                        loss_array = np.log10(loss_history)
                        loss_array[np.isnan(loss_array)] = 0.0  # Handle NaN values by setting them to 0 (log10(1))
                        if len(loss_array) > 0 and np.max(loss_array) > np.min(loss_array):
                            # Normalize to [0, 1] first, then scale to [1e-2, 1]
                            normalized_loss = (loss_array - np.min(loss_array)) / (np.max(loss_array) - np.min(loss_array))
                            # normalized_loss = normalized_loss * (1 - 0.01) + 0.01
                        else:
                            # If all values are the same, set them to middle of range
                            normalized_loss = np.full_like(loss_array, 0.5)

                        use_moving_average = loss_name in moving_average_losses

                        if loss_iterations_dict is None:
                            if use_moving_average:
                                smoothed = self._moving_average(normalized_loss, moving_average_window)
                                line, = ax.plot(normalized_loss, alpha=0.25, linewidth=2)
                                ax.plot(smoothed, label=f"{loss_name}", color=line.get_color(), alpha=0.9, linewidth=2)
                            else:
                                ax.plot(normalized_loss, label=f"{loss_name}", alpha=0.8, linewidth=2)
                        else:
                            iterations = loss_iterations_dict.get(loss_name, None)
                            if iterations is not None:
                                # If iterations have gaps, we need to handle missing iterations
                                # Create a full range from 0 to max iteration
                                max_iter = max(iterations)
                                full_range = list(range(max_iter + 1))

                                # Create loss values array with None for missing iterations
                                full_loss_history = []
                                iter_idx = 0
                                for i in full_range:
                                    if iter_idx < len(iterations) and iterations[iter_idx] == i:
                                        full_loss_history.append(normalized_loss[iter_idx])
                                        iter_idx += 1
                                    else:
                                        full_loss_history.append(None)
                                # Plot with gaps handled
                                if use_moving_average:
                                    smoothed = self._moving_average(full_loss_history, moving_average_window)
                                    line, = ax.plot(full_range, full_loss_history, alpha=0.25, linewidth=2)
                                    ax.plot(full_range, smoothed, label=f"{loss_name}", color=line.get_color(),
                                            alpha=0.9, linewidth=2)
                                else:
                                    ax.plot(full_range, full_loss_history, label=f"{loss_name}", alpha=0.8, linewidth=2)
                            else:
                                if use_moving_average:
                                    smoothed = self._moving_average(normalized_loss, moving_average_window)
                                    line, = ax.plot(normalized_loss, alpha=0.25, linewidth=2)
                                    ax.plot(smoothed, label=f"{loss_name}", color=line.get_color(), alpha=0.9, linewidth=2)
                                else:
                                    ax.plot(normalized_loss, label=f"{loss_name}", alpha=0.8, linewidth=2)

                # Calculate and plot total unweighted loss (sum of all components)
                # Find the maximum length of all loss histories
                max_length = max(len(history) for history in uw_loss_dict.values() if history)
               
                
                # Calculate total unweighted loss at each iteration
                # total_uw_loss = []
                # for i in range(max_length):
                #     iteration_total = 0.0
                #     for loss_history in uw_loss_dict.values():
                #         if loss_history and i < len(loss_history):
                #             iteration_total += loss_history[i]
                #     total_uw_loss.append(iteration_total)
                
                # Plot total unweighted loss with a distinct style
                # ax.plot(total_uw_loss, label='Total UW Loss', color='black', 
                #        linewidth=3, linestyle='--', alpha=0.9)
                
                ax.set_title(f"Unweighted Loss Components")
                ax.set_xlabel("Iteration")
                ax.set_ylabel("Normalized Loss Value (log scale)")
                ax.legend(loc='best', fontsize='small')
                ax.grid(True, alpha=0.3)
                
                # Use log scale if all values are positive
                # all_values = [val for history in uw_loss_dict.values() for val in history if val is not None and val != 0]
                # # all_values.extend(total_uw_loss)
                # if all_values and all(val > 0 for val in all_values):
                #     ax.set_yscale('log')
            else:
                ax.text(0.5, 0.5, "Unweighted loss dictionary not available or empty\n(Pass 'uw_loss_dict' in kwargs)", 
                      ha='center', va='center', transform=ax.transAxes)
        
        elif plot_type == self.PLOT_ALM_MU:
            # Plot ALM penalty parameter (mu) history for each constraint
            alm_mus_history = kwargs.get('alm_mus_history', {})
            loss_iterations_dict = kwargs.get('loss_iterations_dict', {})
            
            if not alm_mus_history:
                ax.text(0.5, 0.5, 'No ALM mu history available', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title('ALM Penalty Parameters (μ)')
            else:
                # Get the iteration numbers (use the first available loss component's iterations)
                if loss_iterations_dict:
                    iterations = loss_iterations_dict[list(loss_iterations_dict.keys())[0]]
                else:
                    # Fall back to assuming sequential iterations
                    max_len = max(len(v) for v in alm_mus_history.values()) if alm_mus_history else 0
                    iterations = list(range(max_len))
                
                # Plot mu for each constraint
                for constraint_name, mu_history in alm_mus_history.items():
                    if len(mu_history) > 0:
                        # Align iterations with history length
                        plot_iterations = iterations[:len(mu_history)]
                        ax.plot(plot_iterations, mu_history, label=f'{constraint_name}', linewidth=2)
                
                ax.set_xlabel('Iteration')
                ax.set_ylabel('μ (Penalty Parameter)')
                ax.set_title('ALM Penalty Parameters (μ) History')
                ax.legend()
                ax.grid(True, alpha=0.3)
                ax.set_yscale('log')  # Often mu values vary over orders of magnitude
        
        elif plot_type == self.PLOT_ALM_LAMBDA:
            # Plot ALM Lagrange multiplier (lambda) history for each constraint
            alm_lambdas_history = kwargs.get('alm_lambdas_history', {})
            loss_iterations_dict = kwargs.get('loss_iterations_dict', {})
            
            if not alm_lambdas_history:
                ax.text(0.5, 0.5, 'No ALM lambda history available', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title('ALM Lagrange Multipliers (λ)')
            else:
                # Get the iteration numbers (use the first available loss component's iterations)
                if loss_iterations_dict:
                    iterations = loss_iterations_dict[list(loss_iterations_dict.keys())[0]]
                else:
                    # Fall back to assuming sequential iterations
                    max_len = max(len(v) for v in alm_lambdas_history.values()) if alm_lambdas_history else 0
                    iterations = list(range(max_len))
                
                # Plot lambda for each constraint
                for constraint_name, lambda_history in alm_lambdas_history.items():
                    if len(lambda_history) > 0:
                        # Align iterations with history length
                        plot_iterations = iterations[:len(lambda_history)]
                        ax.plot(plot_iterations, lambda_history, label=f'{constraint_name}', linewidth=2)
                
                ax.set_xlabel('Iteration')
                ax.set_ylabel('λ (Lagrange Multiplier)')
                ax.set_title('ALM Lagrange Multipliers (λ) History')
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        else:
            # Unknown plot type
            ax.text(0.5, 0.5, f"Unknown plot type: {plot_type}", 
                  ha='center', va='center', transform=ax.transAxes)
    
    def visualize_function(self, points_3d, test_points=None, num_funcs_viz=100, 
                         slice_res=50, multi_slice=False, make_test_funcs=None,
                         compute_rbf_interpolant=None, epsilon=30.0,
                         plot_types=None, surrogate_model=None, surrogate_funcs=None):
        """
        Visualize function interpolation quality with customizable plot selection.
        
        Parameters:
        -----------
        points_3d : torch.Tensor
            3D points to visualize.
        test_points : torch.Tensor or None
            Test points for visualization.
        num_funcs_viz : int
            Number of functions to average for visualization.
        slice_res : int
            Resolution for visualization slices.
        multi_slice : bool
            Whether to use multiple slices for visualization.
        make_test_funcs : callable or None
            Function to generate test functions.
        compute_rbf_interpolant : callable or None
            Function to compute RBF interpolant.
        epsilon : float
            RBF kernel parameter.
        plot_types : list of str or None
            List of plot types to display. If None, displays default function visualization plots.
            Suggested values for function visualization:
            - 'true_function': True function contour
            - 'interp_function': Interpolated function contour
            - 'error_function': Error function contour
            - 'surrogate_function': Surrogate function contour
        surrogate_model : object or None
            The surrogate model to use for generating functions. 
        surrogate_funcs : list or callable or None
            Pre-generated surrogate functions to visualize.
        """
        # Safely handle torch tensor inputs by cloning and detaching them
        points_3d = self._safe_tensor_convert(points_3d)
        test_points = self._safe_tensor_convert(test_points)
        
        # Set default plot types if not specified
        if plot_types is None:
            if surrogate_model is not None or surrogate_funcs is not None:
                plot_types = [self.PLOT_SURROGATE_FUNCTION, self.PLOT_INTERP_FUNCTION, self.PLOT_ERROR_FUNCTION]
            else:
                plot_types = [self.PLOT_TRUE_FUNCTION, self.PLOT_INTERP_FUNCTION, self.PLOT_ERROR_FUNCTION]
        
        # Create kwargs dict for the visualization
        kwargs = {
            'make_test_funcs': make_test_funcs,
            'compute_rbf_interpolant': compute_rbf_interpolant,
            'test_points': test_points,
            'epsilon': epsilon,
            'num_funcs_viz': num_funcs_viz,
            'surrogate_model': surrogate_model,
            'surrogate_funcs': surrogate_funcs
        }
        
        # Use the general visualization function
        self.visualize_progress(
            iteration=0,  # Not relevant for function visualization
            points_3d=points_3d,
            loss_history=[],  # Not used for function visualization
            slice_res=slice_res,
            multi_slice=multi_slice,
            loss_type='surrogate' if surrogate_model is not None or surrogate_funcs is not None else 'rbf',
            plot_types=plot_types,
            **kwargs
        )
    
    def _draw_string_history(self, ax, string_xy_history, string_weights_history=None,
                           weight_threshold=0.7, apply_sigmoid=True,
                           match_strings=None, min_segment_length=1e-3,
                           zoom_range=None,
                           color_start='red', color_end='green',
                           line_kwargs=None, title='String Position History: Start to End of Optimization'):
        """
        Draw the full path traced by each detector string across every recorded
        iteration, from its position at the start of optimization (red) to its
        position at the end (green), onto an existing axis. Each string's path is
        drawn as a poly-line color-graded from red to green along its length, with
        an arrowhead on the final segment showing the direction of travel.

        Parameters:
        -----------
        ax : matplotlib.axes.Axes
            Axis to draw on.
        string_xy_history : list of (torch.Tensor or np.ndarray)
            Sequence of (N, 2) XY string positions, one snapshot per recorded
            iteration, in chronological order. The first entry is treated as the
            starting geometry and the last as the current/final geometry.
        string_weights_history : list of (torch.Tensor, np.ndarray, or None) or None
            Optional per-snapshot per-string weights (raw, pre-sigmoid unless
            apply_sigmoid=False), used to determine which strings are active in the
            final snapshot (weight < weight_threshold strings are dropped entirely).
            If None, all strings are treated as active.
        weight_threshold : float
            Minimum (post-sigmoid, if apply_sigmoid) weight for a string to be
            considered active in the final snapshot and included in the plot.
        apply_sigmoid : bool
            Whether to apply a sigmoid to the raw weights before thresholding.
        match_strings : bool or None
            Whether to match strings between consecutive snapshots via
            nearest-neighbor (Hungarian) assignment rather than by index. If None,
            matching is automatic: index-aligned when consecutive snapshots have the
            same number of active strings, and Hungarian-matched otherwise (e.g. if
            strings were added/removed during optimization).
        min_segment_length : float
            Segments shorter than this are skipped (avoids zero-length artifacts).
        zoom_range : float or None
            If provided, sets axis limits to [-zoom_range, zoom_range]. Defaults to
            the visualizer's domain.
        color_start, color_end : str
            Colors for the start (first snapshot) and end (last snapshot) of each
            string's path; intermediate segments are linearly interpolated between
            them.
        line_kwargs : dict or None
            Extra keyword arguments forwarded to each path's `LineCollection`.
        title : str
            Plot title.

        Returns:
        --------
        dict with keys 'xy_snapshots' (list of active-string-filtered snapshots,
        index-aligned across snapshots) and 'n_strings'.
        """
        from matplotlib.collections import LineCollection
        from matplotlib.patches import FancyArrowPatch
        from matplotlib.lines import Line2D
        from matplotlib.colors import to_rgb

        if string_xy_history is None or len(string_xy_history) == 0:
            ax.text(0.5, 0.5, "No string_xy snapshots recorded yet",
                  ha='center', va='center', transform=ax.transAxes)
            return {'xy_snapshots': [], 'n_strings': 0}

        n_snapshots = len(string_xy_history)
        if string_weights_history is None:
            string_weights_history = [None] * n_snapshots

        snapshots = [np.asarray(self._safe_tensor_convert(xy), dtype=float) for xy in string_xy_history]
        weights = [
            np.asarray(self._safe_tensor_convert(w), dtype=float).reshape(-1) if w is not None else None
            for w in string_weights_history
        ]

        def active_mask(w, n):
            """Strings with (post-sigmoid, if apply_sigmoid) weight >= weight_threshold; all without weights."""
            if w is None or len(w) != n:
                return np.ones(n, dtype=bool)
            if apply_sigmoid:
                w = 1.0 / (1.0 + np.exp(-w))
            return np.nan_to_num(w, nan=0.0) >= weight_threshold

        if n_snapshots == 1:
            # First iteration: no path to trace yet, so show the initial geometry.
            xy = snapshots[0][active_mask(weights[0], len(snapshots[0]))]
            half = self.half_domain
            if zoom_range is not None:
                half = zoom_range
            elif xy.size > 0 and np.isfinite(np.max(np.abs(xy))) and np.max(np.abs(xy)) > half:
                half = float(np.max(np.abs(xy))) * 1.05
            ax.set_xlim(-half, half)
            ax.set_ylim(-half, half)
            ax.scatter(xy[:, 0], xy[:, 1], c=color_start, alpha=0.8,
                       s=25 * min(1.0, self.half_domain / half), zorder=4)
            ax.legend(handles=[Line2D([0], [0], marker='o', color='none', markerfacecolor=color_start,
                                      markersize=8, label='Initial string positions')],
                      loc='best', fontsize='small')
            ax.set_aspect('equal')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_title(title)
            return {'xy_snapshots': [[pt] for pt in xy], 'n_strings': len(xy)}

        # Determine the active-string mask from the final snapshot's weights (if any),
        # applied uniformly across all snapshots so each string's path is complete.
        final_mask = active_mask(weights[-1], len(snapshots[-1]))

        # Walk snapshots backwards from the final one, matching each snapshot to the
        # previous one so string identity is tracked consistently even if string
        # count/order changes between snapshots (e.g. strings added/removed). The
        # result is one aligned path per final active string, in chronological order.
        # `latest_xy[k]` is path k's most-recently-matched point (initially its final
        # position); each step matches it against the previous snapshot's active
        # strings and prepends the match (or stops extending that path if unmatched).
        latest_xy = snapshots[-1][final_mask]
        n_strings = len(latest_xy)
        paths = [[pt] for pt in latest_xy]

        for snap_idx in range(n_snapshots - 2, -1, -1):
            xy_prev_full = snapshots[snap_idx]
            xy_prev_active = xy_prev_full[active_mask(weights[snap_idx], len(xy_prev_full))]

            if len(xy_prev_active) == 0:
                # Nothing to match against this snapshot; paths stop extending here.
                continue

            do_match = match_strings
            if do_match is None:
                do_match = len(xy_prev_active) != len(latest_xy)

            if do_match:
                from scipy.optimize import linear_sum_assignment
                dist_matrix = np.linalg.norm(
                    latest_xy[:, None, :] - xy_prev_active[None, :, :], axis=-1
                )
                row_idx, col_idx = linear_sum_assignment(dist_matrix)
                match_of = {r: c for r, c in zip(row_idx.tolist(), col_idx.tolist())}
            else:
                n_common = min(len(latest_xy), len(xy_prev_active))
                match_of = {i: i for i in range(n_common)}

            new_latest_xy = list(latest_xy)
            for k in range(n_strings):
                if k in match_of:
                    matched_pt = xy_prev_active[match_of[k]]
                    paths[k].append(matched_pt)
                    new_latest_xy[k] = matched_pt
            latest_xy = np.array(new_latest_xy)

        for path in paths:
            path.reverse()  # chronological order: start -> end

        # Expand the plotted half-domain to cover any string whose path strays outside
        # the nominal domain, rather than clipping it out of view; shrink point/marker
        # sizes proportionally so the plot stays visually consistent when nothing is out
        # of bounds. An explicit zoom_range is a deliberate user choice and wins outright.
        string_size_scale = 1.0
        effective_half_domain = self.half_domain
        if zoom_range is None and n_strings > 0:
            all_coords = np.concatenate([np.array(path) for path in paths], axis=0)
            max_abs_coord = float(np.max(np.abs(all_coords))) if all_coords.size > 0 else 0.0
            if np.isfinite(max_abs_coord) and max_abs_coord > self.half_domain:
                effective_half_domain = max_abs_coord * 1.05
                string_size_scale = self.half_domain / effective_half_domain

        if zoom_range is not None:
            ax.set_xlim(-zoom_range, zoom_range)
            ax.set_ylim(-zoom_range, zoom_range)
        else:
            ax.set_xlim(-effective_half_domain, effective_half_domain)
            ax.set_ylim(-effective_half_domain, effective_half_domain)

        rgb_start = np.array(to_rgb(color_start))
        rgb_end = np.array(to_rgb(color_end))

        default_line_kwargs = dict(linewidth=1.2, alpha=0.7, zorder=2)
        if line_kwargs:
            default_line_kwargs.update(line_kwargs)

        start_points = []
        end_points = []
        for path in paths:
            path_arr = np.array(path)
            # Drop consecutive duplicate points (string didn't move that step).
            deltas = np.linalg.norm(np.diff(path_arr, axis=0), axis=-1)
            keep = np.concatenate([[True], deltas >= min_segment_length])
            path_arr = path_arr[keep]
            if len(path_arr) < 2:
                if len(path_arr) == 1:
                    start_points.append(path_arr[0])
                    end_points.append(path_arr[0])
                continue

            segments = np.stack([path_arr[:-1], path_arr[1:]], axis=1)
            n_segs = len(segments)
            t = np.linspace(0.0, 1.0, n_segs) if n_segs > 1 else np.array([0.0])
            seg_colors = rgb_start[None, :] * (1 - t[:, None]) + rgb_end[None, :] * t[:, None]

            lc = LineCollection(segments, colors=seg_colors, **default_line_kwargs)
            ax.add_collection(lc)

            # Arrowhead on the final segment to show direction of travel.
            arrow = FancyArrowPatch(
                posA=tuple(path_arr[-2]), posB=tuple(path_arr[-1]),
                arrowstyle='-|>', mutation_scale=8, linewidth=0,
                color=color_end, alpha=0.9, zorder=3,
            )
            ax.add_patch(arrow)

            start_points.append(path_arr[0])
            end_points.append(path_arr[-1])

        start_points = np.array(start_points) if start_points else np.empty((0, 2))
        end_points = np.array(end_points) if end_points else np.empty((0, 2))

        if len(start_points) > 0:
            ax.scatter(start_points[:, 0], start_points[:, 1], c=color_start, alpha=0.8, s=25 * string_size_scale, zorder=4)
        if len(end_points) > 0:
            ax.scatter(end_points[:, 0], end_points[:, 1], c=color_end, alpha=0.8, s=25 * string_size_scale, zorder=4)

        legend_elements = [
            Line2D([0], [0], marker='o', color='none', markerfacecolor=color_start,
                   markersize=8, label='Original string positions'),
            Line2D([0], [0], marker='o', color='none', markerfacecolor=color_end,
                   markersize=8, label='New string positions'),
            # Line2D([0], [0], color=color_end, lw=1.5, marker='>', markersize=6),
        ]
        ax.legend(handles=legend_elements, loc='best', fontsize='small')

        ax.set_aspect('equal')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title(title)

        return {'xy_snapshots': paths, 'n_strings': n_strings}

    def plot_string_history(self, string_xy_history=None, string_weights_history=None,
                          weight_threshold=0.7, apply_sigmoid=True,
                          match_strings=None, min_segment_length=1e-3,
                          zoom_range=None, figsize=(7, 7), ax=None,
                          color_start='red', color_end='green',
                          line_kwargs=None, title='String Position History: Start to End of Optimization',
                          use_cached_history=True):
        """
        Standalone convenience wrapper around `_draw_string_history` that creates its own
        figure/axis (unless one is passed in).

        By default (`use_cached_history=True`, `string_xy_history=None`) this plots
        whatever trajectory has already been cached on this Visualizer instance from
        prior `visualize_progress(plot_types=['string_history'], ...)` calls (e.g.
        made automatically during `optimizer.optimize(vis_kwargs=..., vis_freq=...)`)
        - so no positions need to be passed in explicitly. Pass an explicit
        `string_xy_history` list to bypass the cache, or call `clear_string_history()`
        first to start a fresh trajectory.

        See `_draw_string_history` for full parameter details.

        Returns:
        --------
        dict with keys 'fig', 'ax', 'xy_snapshots', 'n_strings'.
        """
        if string_xy_history is None and use_cached_history:
            string_xy_history = self._string_xy_history
            string_weights_history = self._string_weights_history

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.get_figure()

        result = self._draw_string_history(
            ax, string_xy_history, string_weights_history=string_weights_history,
            weight_threshold=weight_threshold, apply_sigmoid=apply_sigmoid,
            match_strings=match_strings, min_segment_length=min_segment_length,
            zoom_range=zoom_range,
            color_start=color_start, color_end=color_end,
            line_kwargs=line_kwargs, title=title,
        )
        result['fig'] = fig
        result['ax'] = ax
        return result

    def create_interactive_3d_plot(self, points_3d, weight_threshold=None,
                                 points_per_string_list=None, string_xy=None, string_weights=None):
        """
        Create an interactive 3D plot with Plotly.
        
        Parameters:
        -----------
        points_3d : torch.Tensor
            3D points to visualize.
        string_indices : list or None
            String index for each point.
        points_per_string_list : list or None
            Number of points on each string.
        string_xy : torch.Tensor or None
            XY positions of strings.
            
        Returns:
        --------
        plotly.graph_objects.Figure or None
            Interactive 3D plot if Plotly is available, otherwise None.
        """
        # Safely handle torch tensor inputs by cloning and detaching them
        points_3d = self._safe_tensor_convert(points_3d)
        string_xy = self._safe_tensor_convert(string_xy)
        string_weights = self._safe_tensor_convert(string_weights)
        
        if not PLOTLY_AVAILABLE:
            print("Plotly is required for interactive 3D plotting.")
            print("Install with: pip install plotly")
            return None
        
        # Convert to numpy for plotting
        if torch.is_tensor(points_3d):
            points_np = points_3d.clone().detach().cpu().numpy()
        else:
            points_np = points_3d
            
        # Create figure
        fig = make_subplots(
            rows=1, cols=1,
            specs=[[{'type': 'scatter3d'}]],
            subplot_titles=["Interactive 3D Visualization"]
        )
        
        if points_per_string_list is not None:
            # Color by string for string-based methods
            n_strings = len(points_per_string_list)
            
            # Generate colors using matplotlib's colormap
            import matplotlib.cm as cm
            colormap = cm.rainbow(np.linspace(0, 1, n_strings))
            colormap_hex = [f'rgb({int(r*255)},{int(g*255)},{int(b*255)})' 
                          for r, g, b, _ in colormap]
            
            # Add traces for each string
            for s in range(n_strings):
                # Skip empty strings
                if points_per_string_list[s] == 0:
                    continue
                if string_weights is not None and weight_threshold is not None:
                    string_probs = torch.sigmoid(string_weights).detach().cpu().numpy()
                    if string_probs[s] < weight_threshold:
                        continue
                
                # Get points for this string
                # mask = np.array(string_indices) == s
                # if len(mask) != len(points_np):
                #     full_mask = np.zeros(len(points_np), dtype=bool)
                #     for k, pps in enumerate(points_per_string_list):
                #         if pps > 0: # set bool values to the mask value at s
                #            full_mask[k*pps:(k+1)*pps] = mask[s]
                              
                #     mask = full_mask  
                mask = (points_np[:,0] == string_xy[s][0]) & (points_np[:,1] == string_xy[s][1]) if string_xy is not None else np.array([True]*len(points_np))     
                string_points = points_np[mask]
                
                # Add vertical line for string if string_xy is provided
                if string_xy is not None:
                    x_pos, y_pos = string_xy[s].clone().detach().cpu().numpy()
                    
                    # Add a vertical line for the string
                    fig.add_trace(
                        go.Scatter3d(
                            x=[x_pos, x_pos],
                            y=[y_pos, y_pos],
                            z=[-self.half_domain, self.half_domain],
                            mode='lines',
                            line=dict(
                                color='rgba(0,0,0,0.2)',  # Black with alpha 0.2
                                width=2,
                            ),
                            showlegend=False
                        )
                    )
                    
                    # Create hover text for string positions
                    hovertext = [f"String {s+1}: {points_per_string_list[s]} points"]
                    
                    # Add string position markers
                    # fig.add_trace(
                    #     go.Scatter3d(
                    #         x=[x_pos],
                    #         y=[y_pos],
                    #         z=[-self.half_domain],  # Place at bottom of domain
                    #         mode='markers',
                    #         marker=dict(
                    #             size=8,
                    #             color=colormap_hex[s],
                    #             symbol='diamond',
                    #             opacity=0.8
                    #         ),
                    #         name=f'String {s} ({points_per_string_list[s]} pts)',
                    #         text=hovertext,
                    #         hoverinfo='text'
                    #     )
                    # )
                if string_weights is not None:
                    string_probs = torch.sigmoid(string_weights).detach().cpu().numpy()
                    # Use string weights for alpha transparency
                    alpha_value = 0.9 if string_probs[s] > 0.7 else 0.2
                # Add points with same colors as in the visualization
                fig.add_trace(
                    go.Scatter3d(
                        x=string_points[:, 0],
                        y=string_points[:, 1],
                        z=string_points[:, 2],
                        mode='markers',
                        marker=dict(
                            size=6,
                            color=colormap_hex[s],
                            opacity=alpha_value if string_weights is not None else 0.9,
                            symbol='circle'
                        ),
                        name=f'String {s} ({points_per_string_list[s]} pts)'
                    )
                )
        else:
            # Single color for all points if not using strings
            fig.add_trace(
                go.Scatter3d(
                    x=points_np[:, 0],
                    y=points_np[:, 1],
                    z=points_np[:, 2],
                    mode='markers',
                    marker=dict(
                        size=6,
                        color=points_np[:, 2],  # Color by z-coordinate
                        colorscale='Viridis',
                        opacity=0.8
                    ),
                    name='Optimized Points'
                )
            )
        
        # Update layout for better 3D visualization
        fig.update_layout(
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Z',
                aspectmode='cube',
                camera=dict(
                    up=dict(x=0, y=0, z=1),
                    center=dict(x=0, y=0, z=0),
                    eye=dict(x=1.5, y=1.5, z=1.5)
                ),
                xaxis=dict(range=[-self.half_domain*1.05, self.half_domain*1.05]),
                yaxis=dict(range=[-self.half_domain*1.05, self.half_domain*1.05]),
                zaxis=dict(range=[-self.half_domain*1.05, self.half_domain*1.05])
            ),
            margin=dict(l=0, r=0, b=0, t=50),
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            ),
            title=dict(
                text=f"Interactive 3D Visualization of {len(points_np)} Points on {len(points_per_string_list) if points_per_string_list else 'N/A'} Strings",
                font=dict(size=16)
            ),
            height=700
        )
        
        return fig
    
    def _compile_gif_from_images(self, gif_filename: str, gif_fps: int = 2) -> bool:
        """
        Compile a GIF from saved image files.
        
        Parameters:
        -----------
        gif_filename : str
            Output filename for the GIF.
        gif_fps : int
            Frames per second for the GIF.
            
        Returns:
        --------
        bool
            True if successful, False otherwise.
        """
        if not self.gif_image_paths:
            print("No images available to compile into GIF.")
            return False
            
        try:
            # Sort image paths numerically by extracting frame numbers
            def extract_frame_number(path):
                """Extract frame number from filename for proper numerical sorting."""
                filename = os.path.basename(path)
                # Look for pattern like "frame_0001.png" or "frame_1.png"
                match = re.search(r'frame_(\d+)', filename)
                if match:
                    return int(match.group(1))
                else:
                    # Fallback to alphabetical sorting if no number found
                    return float('inf')
            
            # Sort paths by frame number
            sorted_paths = sorted(self.gif_image_paths, key=extract_frame_number)
            
            # Load images in order and create GIF
            images = []
            for image_path in sorted_paths:
                if os.path.exists(image_path):
                    images.append(imageio.v3.imread(image_path))
                else:
                    print(f"Warning: Image file not found: {image_path}")
            
            if images:
                images = self._pad_frames_to_max_size(images)
                imageio.mimsave(gif_filename, images, fps=gif_fps)
                print(f"Successfully compiled GIF '{gif_filename}' with {len(images)} frames.")
                return True
            else:
                print("No valid images found to compile into GIF.")
                return False
                
        except Exception as e:
            print(f"Error compiling GIF: {e}")
            return False
    
    def finalize_gif(self, gif_filename: str = "optimization_progress.gif", 
                     gif_fps: int = 2, cleanup_images: bool = True) -> bool:
        """
        Finalize GIF creation by compiling from saved images and optionally cleaning up.
        
        Parameters:
        -----------
        gif_filename : str
            Output filename for the GIF.
        gif_fps : int
            Frames per second for the GIF.
        cleanup_images : bool
            If True, remove temporary image files after creating GIF.
            
        Returns:
        --------
        bool
            True if successful, False otherwise.
        """
        success = False
        
        # Compile GIF from saved images
        if self.gif_image_paths:
            success = self._compile_gif_from_images(gif_filename, gif_fps)
        elif self.gif_frames:
            # Fallback: compile from memory frames if no saved images
            try:
                frames = self._pad_frames_to_max_size(self.gif_frames)
                imageio.mimsave(gif_filename, frames, fps=gif_fps)
                print(f"Successfully compiled GIF '{gif_filename}' from {len(self.gif_frames)} memory frames.")
                success = True
            except Exception as e:
                print(f"Error compiling GIF from memory frames: {e}")
        else:
            print("No frames available to create GIF.")
        
        # Clean up temporary files if requested
        if cleanup_images and success:
            self.cleanup_gif_temp_files()
    
    def cleanup_gif_temp_files(self) -> None:
        """
        Clean up temporary files and directories created for GIF generation.
        """
        # Clear image paths list
        self.gif_image_paths.clear()
        
        # Clear memory frames
        self.gif_frames.clear()
        
        # Remove temporary directory and all its contents
        if self.gif_temp_dir and os.path.exists(self.gif_temp_dir):
            try:
                shutil.rmtree(self.gif_temp_dir)
                print(f"Cleaned up temporary directory: {self.gif_temp_dir}")
                # self.gif_temp_dir = None
            except Exception as e:
                print(f"Error cleaning up temporary directory: {e}")
        print("GIF temporary files cleanup completed.")

    def clear_string_history(self) -> None:
        """
        Clear the cached string XY position/weight history used by the
        'string_history' plot type (and the 'nn_distance_history' and 'cost_history' plots). Call
        this before starting a fresh optimization run if you want the traced
        path / metric history to restart from that run's initial geometry
        rather than continuing from a previous run.
        """
        self._string_xy_history = []
        self._string_weights_history = []
        self._string_history_iterations = []
        self._last_recorded_iteration_string_history = None
        self._nn_distance_history = {}
        self._min_pairwise_distance_history = {}
        self._cost_history = {}
        self._initial_energy_bins = {}

def plot_nll_landscape(llrnet, signal_sampler, signal_surrogate_func,
                       param_names=None, param_ranges=None, n_points=50,
                       event_labels=['position', 'energy', 'zenith', 'azimuth'],
                       true_event=None, detector_point=None, figsize=(10, 8),
                       contour_levels=[0, 1, 4, 9], cmap='viridis',
                       nll_cbar_max=None,
                       use_mollweide=False, skip_zero_response=False, use_patd=False,
                       num_detector_points=1, min_detector_points=1,
                       min_detector_response=0.0, max_detector_resample_attempts=1000,
                       plot_opposite_direction_true_params=False,
                       use_rich_features=False,
                       progress_print_every_n_points=None,
                       parquet_dataset=None, parquet_event_seed=None,
                       flow_model=None, flow_n_steps=32, flow_seed=0,
                       flow_pmt_direction=(0.0, 0.0, -1.0)):
    # flow_model : FlowMatchLY or None
    #     If provided, the per-PMT term is the flow's log p(q | theta, x) instead of
    #     the LLRnet log-ratio, and `llrnet` may be None.
    #
    #     With parquet_dataset: detector positions and observed light yields come
    #     from a real event, exactly as on the LLRnet path.
    #     Without parquet_dataset: the flow generates its own pseudo-data -- the
    #     true event comes from signal_sampler, detector points are sampled as
    #     usual, and each light yield is DRAWN FROM THE FLOW at the true params.
    #     That makes the scan a self-consistency test: the NLL minimum should sit
    #     at the parameters the data were generated from.
    #
    #     Flow and LLRnet landscapes have the same SHAPE: the LLR differs from the
    #     true log-likelihood by + log p_marg(q), which is theta-independent and
    #     cancels once the landscape is shifted to NLL=0 at its minimum. The flow
    #     version is properly normalised, so its absolute scale is meaningful too.
    #
    #     flow_n_steps : ODE steps per hypothesis evaluation (cost scales with this).
    #     flow_seed    : seeds both the pseudo-data light yields and the
    #         dequantisation draw q~ = q + u. The dequantisation is fixed ONCE and
    #         reused at every grid point, so the landscape is smooth and
    #         reproducible instead of carrying fresh U(0,1) noise per hypothesis.
    #     flow_pmt_direction : PMT direction used on the synthetic (non-parquet)
    #         path when the flow was trained with add_pmt_direction=True. Real PMT
    #         directions only exist for parquet events; the same value is used for
    #         generation and evaluation, so the test stays self-consistent.
    # parquet_dataset : LLRnet.LightYieldParquetDataset or None
    #     If provided, the true event, detector points (OM positions) and the
    #     observed light yields are taken from a randomly chosen event in this
    #     dataset instead of being sampled via signal_surrogate_func. The number
    #     of detector points used is min(num_detector_points, PMTs hit in that
    #     event); pass num_detector_points=None (or <=0) to use all hit PMTs.
    #     parquet_event_seed seeds the random event choice for reproducibility.
    """
    Plot negative log-likelihood landscape for a trained signal-only LLRnet.
    
    This function visualizes how the predicted negative log-likelihood changes when
    varying one or two event parameters while keeping the detector response fixed
    to that of a true event. This helps assess whether the network has learned
    the correct relationship between event parameters and detector response.
    
    The predicted log-likelihood is normalized such that the true event parameters
    have NLL = 0, allowing interpretation of contours as confidence levels
    (NLL = 1, 4, 9 correspond to 1σ, 2σ, 3σ for chi-squared with 1-2 DOF).
    
    When multiple detector points are provided, the log-likelihoods are summed
    across all points to produce a combined likelihood landscape.
    
    Parameters:
    -----------
    llrnet : LLRnet
        Trained LLRnet instance (must be trained with signal-only approach)
    signal_sampler : ToySampler
        Sampler instance for generating signal event parameters and detector points
    signal_surrogate_func : callable
        Function to calculate light yield for signal events (or PATD generator if use_patd=True)
    param_names : list of str, optional
        Names of 1 or 2 parameters to vary. Must be keys in event_labels.
        If None, defaults to ['energy', 'zenith'] for 2D or ['energy'] for 1D.
        Examples: ['energy'], ['zenith', 'azimuth'], ['energy', 'zenith']
    param_ranges : dict, optional
        Dictionary mapping parameter names to (min, max) tuples.
        If None, uses sampler's default ranges.
        Example: {'energy': (1.0, 10.0), 'zenith': (0, np.pi)}
    n_points : int
        Number of points to sample along each parameter axis
    event_labels : list
        List of event parameter keys to include as features
    true_event : dict, optional
        True event parameters. If None, samples a new event from signal_sampler.
    detector_point : torch.Tensor or list of torch.Tensor, optional
        Detector point coordinates. Can be a single point or a list/tensor of multiple points.
        If None, detector points are sampled from signal_sampler until at least
        min_detector_points satisfy response >= min_detector_response.
        If multiple points, log-likelihoods are summed.
    num_detector_points : int
        Number of detector points to sample per resampling attempt when detector_point is None.
    min_detector_points : int
        Minimum number of detector points required to satisfy the detector response threshold.
    min_detector_response : float
        Minimum detector response threshold used when selecting sampled detector points.
    max_detector_resample_attempts : int
        Maximum number of resampling attempts before raising an error.
    plot_opposite_direction_true_params : bool
        If True, and if zenith and/or azimuth are plotted, also mark the opposite
        direction corresponding to the same physical line through the detector.
        Opposite direction is computed as:
        - zenith' = pi - zenith
        - azimuth' = (azimuth + pi) mod 2*pi
    figsize : tuple
        Figure size (width, height)
    contour_levels : list
        NLL contour levels to plot (default: [0, 1, 4, 9])
    cmap : str
        Colormap for the plot
    nll_cbar_max : float or None
        Maximum value for the contour fill color scale in the 2D landscape plot.
        Values above this threshold are clipped for color mapping so colorbars can
        be kept consistent across multiple plots. If None, uses the data maximum.
    use_mollweide : bool
        If True and param_names are ['zenith', 'azimuth'] or ['azimuth', 'zenith'],
        use Mollweide projection for plotting (default: False)
    skip_zero_response : bool
        If True, skip detector points with zero response when calculating total LLR
        (effectively adds zero to the sum for those points). This can be useful when
        some detector points have zero expected response for certain parameter values.
        (default: False)
    use_patd : bool
        If True, uses PATD (Photon Arrival Time Distribution) mode with evaluate_patd_likelihood
        method. The likelihoods from all photon hits across all detector points are summed.
        (default: False)
    use_rich_features : bool
        If True, passes use_rich_features=True to evaluate_patd_likelihood, which uses
        prepare_features_patd instead of prepare_data_from_raw_patd. Must match the flag
        used during training. Only relevant when use_patd=True. (default: False)
    progress_print_every_n_points : int or None
        If set to a positive integer, print progress every N processed landscape points.

   """

    if flow_model is None:
        if llrnet is None:
            raise ValueError("provide either llrnet or flow_model")
        if not llrnet.is_trained:
            raise RuntimeError("LLRnet must be trained before plotting NLL landscape")
    else:
        if not getattr(flow_model, 'is_trained', False):
            raise RuntimeError("flow_model must be trained before plotting NLL landscape")
        if llrnet is None:
            # The flow exposes the same device / domain_size / add_pmt_direction
            # attributes, so all the geometry and bookkeeping below work unchanged.
            # Every call that would hit an LLRnet-only method is routed to the flow.
            llrnet = flow_model

    # Default parameter names
    if param_names is None:
        param_names = ['energy', 'zenith']
    
    if len(param_names) > 2:
        raise ValueError("Can only vary up to 2 parameters")
    
    # Validate parameter names
    # for param_name in param_names:
    #     if param_name not in event_labels and param_name not in ['position', 'x', 'y', 'z']:
    #         raise ValueError(f"Parameter '{param_name}' not in event_labels or position coordinates: {event_labels}")
    
    # ---- Optionally take the true event + detector points + observed light
    #      yields from a randomly chosen event in a LightYieldParquetDataset ----
    parquet_light_yields = None  # per-detector observed light yields (list of tensors)
    if parquet_dataset is not None:
        pq = parquet_dataset
        prng = np.random.default_rng(parquet_event_seed)

        # Pick a random event that has at least one hit PMT.
        ev = pq._events[int(prng.integers(0, pq._n_events))]
        rows = np.asarray(pq._event_rows[ev])  # row indices (one per hit PMT) for this event

        # How many detector points (PMTs) to use: min(requested, available), or
        # all available when num_detector_points is None/<=0.
        n_avail = len(rows)
        if num_detector_points is None or int(num_detector_points) <= 0:
            n_use = n_avail
        else:
            n_use = min(int(num_detector_points), n_avail)
        if n_use < n_avail:
            sel = prng.choice(n_avail, size=n_use, replace=False)
            rows = rows[np.sort(sel)]

        # Build the true event dict from the first row (event params are shared
        # across all rows of the same event). Add zenith/azimuth scalars so the
        # landscape's direction-varying logic works.
        rep = int(rows[0])
        true_event = pq._event_data(rep)
        true_event['zenith'] = torch.tensor(
            [float(pq._zenith[rep])], device=llrnet.device, dtype=torch.float32)
        true_event['azimuth'] = torch.tensor(
            [float(pq._azimuth[rep])], device=llrnet.device, dtype=torch.float32)

        # Detector points = OM positions of the hit PMTs; observed light yields =
        # their recorded counts. Per-PMT direction is carried in per-row event dicts.
        detector_point = [
            torch.tensor(pq._point[int(i)], device=llrnet.device, dtype=torch.float32)
            for i in rows
        ]
        parquet_light_yields = [
            torch.tensor(float(pq._count[int(i)]), device=llrnet.device, dtype=torch.float32)
            for i in rows
        ]
        # Per-PMT event dicts (differ only in 'pmt_direction') for feature building.
        parquet_pmt_event_data = [pq._event_data(int(i)) for i in rows]
        for ed in parquet_pmt_event_data:
            ed['zenith'] = true_event['zenith']
            ed['azimuth'] = true_event['azimuth']

        # Pre-stacked constants for the batched charge-feature path (these do NOT
        # change across the parameter grid; only the hypothesis event does):
        #   points (n_det, 3), light yields (n_det,), pmt directions (n_det, 3).
        parquet_points_stacked = torch.stack(detector_point).to(llrnet.device)   # (n_det, 3)
        parquet_ly_stacked = torch.stack([l.reshape(()) for l in parquet_light_yields]).to(llrnet.device)  # (n_det,)
        parquet_pmt_dir_stacked = None
        if getattr(llrnet, 'add_pmt_direction', False):
            parquet_pmt_dir_stacked = torch.stack([
                torch.as_tensor(pq._pmt_direction[int(i)], device=llrnet.device, dtype=torch.float32)
                for i in rows
            ])  # (n_det, 3)

        print("plot_nll_landscape: using parquet event "
              f"{ev} with {n_use}/{n_avail} hit PMT(s).")
        print(f"  neutrino energy : {float(pq._energy[rep]):.4g} GeV")
        print(f"  zenith          : {float(pq._zenith[rep]):.4f} rad "
              f"(cos = {np.cos(float(pq._zenith[rep])):.4f})")
        print(f"  azimuth         : {float(pq._azimuth[rep]):.4f} rad")
        print(f"  muon vertex     : "
              f"({float(pq._muon_pos[rep][0]):.2f}, "
              f"{float(pq._muon_pos[rep][1]):.2f}, "
              f"{float(pq._muon_pos[rep][2]):.2f}) m")
        print(f"  light yields    : "
              f"min {min(float(l) for l in parquet_light_yields):.1f}, "
              f"max {max(float(l) for l in parquet_light_yields):.1f}, "
              f"sum {sum(float(l) for l in parquet_light_yields):.1f}")

    # Sample true event and detector point if not provided
    if true_event is None:
        true_event = signal_sampler.sample_events(1)[0]

    # use_rich_features is now stored on the model — read from it,
    # falling back to the explicit parameter for backward compatibility.
    use_rich_features = getattr(llrnet, 'use_rich_features', use_rich_features)
    if flow_model is not None:
        # The flow always evaluates through the batched charge-style path.
        use_rich_features = True

        _flow_pmt_dir_t = torch.as_tensor(
            flow_pmt_direction, device=flow_model.device, dtype=flow_model.param_dtype
        ).reshape(1, 3)

        def _flow_context(points, event):
            """(n,3) detector points + one hypothesis event -> (n, context_dim)."""
            pts = (points if torch.is_tensor(points) else torch.as_tensor(points))
            pts = pts.to(device=flow_model.device,
                         dtype=flow_model.param_dtype).reshape(-1, 3)
            n = pts.shape[0]

            def _v3(v):
                t = v if torch.is_tensor(v) else torch.tensor(v)
                return t.reshape(-1)[:3].to(device=flow_model.device,
                                            dtype=flow_model.param_dtype
                                            ).unsqueeze(0).expand(n, 3)

            def _sc(v):
                t = v if torch.is_tensor(v) else torch.tensor(v)
                return t.reshape(-1)[0].to(device=flow_model.device,
                                           dtype=flow_model.param_dtype).expand(n)

            # parquet_pmt_dir_stacked only exists when the parquet block ran AND the
            # model wants PMT directions; fall back to the fixed synthetic direction.
            if (parquet_light_yields is not None
                    and getattr(flow_model, 'add_pmt_direction', False)):
                pmt_dirs = parquet_pmt_dir_stacked.to(device=flow_model.device,
                                                      dtype=flow_model.param_dtype)
            else:
                pmt_dirs = _flow_pmt_dir_t.expand(n, 3)
            return flow_model.build_context(
                pts, _v3(event['position']), _sc(event['energy']),
                pmt_directions=pmt_dirs, directions=_v3(event['direction']),
            )

        if parquet_light_yields is None:
            # No parquet: the flow generates its own observations. Replacing the
            # surrogate here means the existing detector-point selection, the
            # min_detector_response filtering and the true-light-yield bookkeeping
            # all work unchanged downstream.
            # A dedicated generator (rather than torch.manual_seed) keeps this
            # reproducible without disturbing global RNG state for the caller.
            _flow_gen = torch.Generator(device=flow_model.device)
            _flow_gen.manual_seed(int(flow_seed))

            def signal_surrogate_func(opt_point=None, event_params=None, **_kw):
                ctx = _flow_context(opt_point, event_params)
                q = flow_model.sample_light_yield(ctx, n_steps=flow_n_steps,
                                                  generator=_flow_gen)
                return q.reshape(-1)[0].detach()

    progress_print_every_n_points = (
        int(progress_print_every_n_points)
        if progress_print_every_n_points is not None
        else None
    )
    if progress_print_every_n_points is not None and progress_print_every_n_points <= 0:
        progress_print_every_n_points = None

    def _maybe_print_landscape_progress(processed_points, total_points, landscape_name):
        if progress_print_every_n_points is None:
            return
        if processed_points % progress_print_every_n_points != 0 and processed_points != total_points:
            return
        print(
            f"{landscape_name}: processed {processed_points}/{total_points} landscape points"
        )

    def _extract_response_scalar(response_obj):
        """Convert surrogate response to a float for thresholding/filtering."""
        resp = response_obj
        if use_patd and isinstance(resp, dict):
            resp = resp.get('num_photons', 0.0)
        if isinstance(resp, torch.Tensor):
            if resp.numel() == 1:
                return float(resp.item())
            return float(resp.reshape(-1)[0].item())
        try:
            return float(resp)
        except Exception:
            return float('nan')

    def _event_direction_angles(event_data):
        """Return (zenith, azimuth) as floats when available."""
        zen = None
        azi = None

        if event_data.get('zenith') is not None:
            zen = _extract_response_scalar(event_data.get('zenith'))
        if event_data.get('azimuth') is not None:
            azi = _extract_response_scalar(event_data.get('azimuth'))

        if (zen is None or not np.isfinite(zen) or azi is None or not np.isfinite(azi)) and event_data.get('direction') is not None:
            try:
                theta_tmp, phi_tmp = cart_to_sph(event_data['direction'])
                if zen is None or not np.isfinite(zen):
                    zen = _extract_response_scalar(theta_tmp)
                if azi is None or not np.isfinite(azi):
                    azi = _extract_response_scalar(phi_tmp)
            except Exception:
                pass

        if zen is None or not np.isfinite(zen) or azi is None or not np.isfinite(azi):
            return None, None

        azi = float(np.mod(azi, 2 * np.pi))
        return float(zen), azi

    def _opposite_direction_angles(zen, azi):
        """Return opposite direction angles for the same line through detector."""
        if zen is None or azi is None:
            return None, None
        return float(np.pi - zen), float(np.mod(azi + np.pi, 2 * np.pi))

    def _charge_event(event, det_idx):
        """Event dict for prepare_features_charge at detector index det_idx.

        For a parquet event, inject that PMT's own 'pmt_direction' (each hit PMT
        has a different direction) while keeping the varied hypothesis params.
        Otherwise return the event unchanged.
        """
        if parquet_light_yields is None or not getattr(llrnet, 'add_pmt_direction', False):
            return event
        merged = dict(event)
        merged['pmt_direction'] = parquet_pmt_event_data[det_idx]['pmt_direction']
        return merged

    _flow_state = {}

    def _flow_loglik_sum(event):
        """Summed log p(q_i | theta, x_i) over all detector points, via the flow.

        The dequantisation q~ = q + u is drawn once on the first call and cached, so
        every hypothesis in the scan is scored against the SAME observation and the
        landscape is smooth rather than noisy.
        """
        if not _flow_state:
            if parquet_light_yields is not None:
                pts = parquet_points_stacked
                lys = parquet_ly_stacked.reshape(-1)
            else:
                pts = torch.stack([
                    p.reshape(-1)[:3] if torch.is_tensor(p) else torch.as_tensor(p).reshape(-1)[:3]
                    for p in detector_points])
                lys = torch.as_tensor([float(l) for l in true_light_yields])
            pts = pts.to(device=flow_model.device, dtype=flow_model.param_dtype)
            lys = lys.to(device=flow_model.device, dtype=flow_model.param_dtype)
            g = torch.Generator(device='cpu').manual_seed(int(flow_seed) + 1)
            u = torch.rand(lys.shape[0], generator=g).to(lys.device, lys.dtype)
            q_deq = lys + u
            _flow_state['points'] = pts
            _flow_state['z'] = flow_model.to_z(q_deq)
            # theta-independent Jacobian; kept so absolute NLL values are correct.
            _flow_state['logdet'] = float(flow_model.log_det_dz_dq(q_deq).sum().item())

        ctx = _flow_context(_flow_state['points'], event)
        with torch.no_grad():
            lp = flow_model.log_prob_z(_flow_state['z'], ctx, n_steps=flow_n_steps)
        return float(lp.sum().item()) + _flow_state['logdet']

    def _parquet_charge_llr_sum(event):
        """Summed per-PMT log-likelihood term for one hypothesis, in one forward pass.

        Builds features for every detector point in a single batch instead of looping
        per detector. Dispatches to the flow model when one was supplied; otherwise
        the LLRnet parquet charge path (use_rich_features, not PATD).
        """
        if flow_model is not None:
            return _flow_loglik_sum(event)
        feats = llrnet.prepare_features_charge_batched(
            parquet_points_stacked, event, parquet_ly_stacked,
            pmt_directions=parquet_pmt_dir_stacked,
        )  # (n_det, feat_dim)
        with torch.no_grad():
            log_llrs = llrnet.predict_log_likelihood_ratio(feats)  # (n_det,)
        return float(log_llrs.reshape(-1).sum().item())

    # Normalize detector point inputs into a list of tensors.
    def _to_detector_points_list(detector_point_input):
        if isinstance(detector_point_input, list):
            return [
                p.to(llrnet.device) if isinstance(p, torch.Tensor)
                else torch.tensor(p, device=llrnet.device)
                for p in detector_point_input
            ]
        if isinstance(detector_point_input, torch.Tensor):
            if detector_point_input.ndim == 1:
                return [detector_point_input.to(llrnet.device)]
            return [p.to(llrnet.device) for p in detector_point_input]
        return [torch.tensor(detector_point_input, device=llrnet.device)]

    true_detector_responses = None
    if detector_point is None:
        batch_size = max(1, int(num_detector_points))
        min_required = max(1, int(min_detector_points))
        threshold = float(min_detector_response)
        max_attempts = max(1, int(max_detector_resample_attempts))

        selected_points = []
        selected_responses = []
        attempts = 0
        while len(selected_points) < min_required:
            attempts += 1
            sampled_raw = signal_sampler.sample_detector_points(batch_size)
            sampled_points = _to_detector_points_list(sampled_raw)

            batch_effective_points = []
            batch_effective_responses = []

            for p in sampled_points:
                resp_scalar = _extract_response_scalar(
                    signal_surrogate_func(opt_point=p, event_params=true_event)
                )
                if np.isfinite(resp_scalar) and resp_scalar >= threshold:
                    batch_effective_points.append(p)
                    batch_effective_responses.append(resp_scalar)

            if batch_effective_points:
                remaining_needed = min_required - len(selected_points)
                if len(batch_effective_points) <= remaining_needed:
                    selected_points.extend(batch_effective_points)
                    selected_responses.extend(batch_effective_responses)
                else:
                    keep_indices = np.random.choice(
                        len(batch_effective_points),
                        size=remaining_needed,
                        replace=False,
                    )
                    for keep_idx in keep_indices:
                        selected_points.append(batch_effective_points[keep_idx])
                        selected_responses.append(batch_effective_responses[keep_idx])

        # if len(selected_points) < min_required:
        #     raise RuntimeError(
        #         f"Unable to find enough detector points meeting response >= {threshold}. "
        #         f"Found {len(selected_points)} points after {attempts} attempts; "
        #         f"required at least {min_required}."
        #     )

        detector_points = selected_points
        true_detector_responses = selected_responses
    else:
        detector_points = _to_detector_points_list(detector_point)
        # For a parquet event the observed responses are the recorded light
        # yields (used for skip_zero_response / effective-point counting).
        if parquet_light_yields is not None:
            true_detector_responses = [float(l) for l in parquet_light_yields]

    # num_detector_points = len(detector_points)
    
    if true_event.get('azimuth') is not None:
        if true_event['azimuth'] < 0:
            true_event['azimuth'] += 2 * np.pi

    true_zenith, true_azimuth = _event_direction_angles(true_event)
    opp_zenith, opp_azimuth = _opposite_direction_angles(true_zenith, true_azimuth)

    # Get default parameter ranges from sampler if not provided
    if param_ranges is None:
        param_ranges = {}
        for param_name in param_names:
            if param_name == 'energy':
                param_ranges['energy'] = (0.8, 1.0)  # Default energy range
            elif param_name == 'zenith':
                param_ranges['zenith'] = (-np.pi, np.pi)
            elif param_name == 'azimuth':
                param_ranges['azimuth'] = (0, 2*np.pi)
            elif param_name == 'position':
                param_ranges['position'] = (-llrnet.domain_size/2, llrnet.domain_size/2)
            elif param_name in ['x', 'y', 'z']:
                param_ranges[param_name] = (-llrnet.domain_size/2, llrnet.domain_size/2)
            else:
                # For other parameters, try to infer from true event
                if param_name in true_event:
                    val = true_event[param_name]
                    if isinstance(val, torch.Tensor):
                        val = val.item()
                    param_ranges[param_name] = (val * 0.5, val * 2.0)
                else:
                    param_ranges[param_name] = (0.0, 1.0)
    
    # Calculate true detector response for all detector points (fixed for all parameter variations).
    # In PATD mode we also store the full surrogate result so that the same photon times
    # are reused for every hypothesis in the grid — matching the non-PATD behaviour where
    # the true light yield is held fixed while only the hypothesis parameters change.
    true_patd_results = None  # list of raw surrogate dicts, only populated when use_patd=True
    if true_detector_responses is None:
        true_detector_responses = []
        if use_patd:
            true_patd_results = []
        for det_point in detector_points:
            response = signal_surrogate_func(
                opt_point=det_point,
                event_params=true_event
            )
            true_detector_responses.append(_extract_response_scalar(response))
            if use_patd:
                true_patd_results.append(response)  # store full dict for later reuse
    elif use_patd:
        # responses were pre-computed during resampling (scalar only); call surrogate again
        # to get the full PATD dicts.  This is one surrogate call per detector point, done
        # once before the grid loop, which is the same cost as the non-PATD resampling path.
        true_patd_results = []
        for det_point in detector_points:
            true_patd_results.append(
                signal_surrogate_func(opt_point=det_point, event_params=true_event)
            )

    # Count effective detector points (non-zero response)
    num_effective_detector_points = sum(1 for resp in true_detector_responses if resp != 0.0)

    # For PATD rich-feature mode: pre-compute the fixed observation quantities
    # (t_scaled and det_normed) once for all detector points before the grid loop.
    # This avoids recomputing them for every hypothesis value.
    patd_precomputed_obs = None
    if use_patd and use_rich_features and hasattr(llrnet, 'precompute_patd_observations'):
        active_points = [p for p, r in zip(detector_points, true_detector_responses)
                         if not (skip_zero_response and r == 0.0)]
        active_patds = [true_patd_results[i] for i, r in enumerate(true_detector_responses)
                        if not (skip_zero_response and r == 0.0)]
        patd_precomputed_obs = llrnet.precompute_patd_observations(active_points, active_patds)

    # Get true event features for all detector points and sum their log-likelihoods
    true_llr_sum = 0.0
    with torch.no_grad():
        if use_patd and use_rich_features and patd_precomputed_obs is not None:
            true_llr_sum = llrnet.evaluate_patd_likelihood_batched_hypothesis(
                true_event, patd_precomputed_obs
            )
        elif use_patd:
            # In PATD mode, sum likelihoods across all photon hits from all detector points.
            # Pass the pre-computed patd_result so the surrogate is not called again.
            for det_point, true_patd in zip(detector_points, true_patd_results):
                llr_result = llrnet.evaluate_patd_likelihood(
                    point=det_point,
                    event_data=true_event,
                    signal_surrogate_func=signal_surrogate_func,
                    event_labels=event_labels,
                    use_rich_features=use_rich_features,
                    patd_result=true_patd,
                )
                true_llr_sum += llr_result['joint_log_likelihood']
        else:
            # Standard mode using light yield features.
            # Pre-compute true light yields once so the observation is held fixed
            # across the grid (same semantics as the PATD path above). For a
            # parquet event these are the recorded per-PMT counts.
            if parquet_light_yields is not None:
                true_light_yields = list(parquet_light_yields)
            else:
                true_light_yields = []
                for det_point in detector_points:
                    with torch.no_grad():
                        ly = signal_surrogate_func(opt_point=det_point, event_params=true_event)
                    true_light_yields.append(ly)

            if flow_model is not None or (parquet_light_yields is not None
                                          and use_rich_features):
                # Fast batched path: one forward pass over all detector points.
                true_llr_sum = _parquet_charge_llr_sum(true_event)
            else:
                for det_idx, (det_point, true_ly) in enumerate(zip(detector_points, true_light_yields)):
                    if use_rich_features:
                        true_features = llrnet.prepare_features_charge(
                            det_point, _charge_event(true_event, det_idx), true_ly)
                    else:
                        true_features = llrnet.prepare_data_from_raw(
                            point=det_point,
                            event_data=true_event,
                            surrogate_func=signal_surrogate_func,
                            event_labels=event_labels,
                            noise_scale=llrnet.signal_noise_scale,
                        )
                    true_llr_sum += llrnet.predict_log_likelihood_ratio(true_features.unsqueeze(0)).item()
    
    # Create parameter grids
    if len(param_names) == 1:
        # 1D case
        param_name = param_names[0]
        param_min, param_max = param_ranges[param_name]
        # Use log spacing for energy
        if param_name == 'energy':
            param_values = np.logspace(np.log10(param_min), np.log10(param_max), n_points)
        else:
            param_values = np.linspace(param_min, param_max, n_points)
        
        # Calculate NLL for each parameter value (summed across detector points)
        nll_values = []
        processed_landscape_points = 0
        total_landscape_points = len(param_values)
        
        for param_val in param_values:
            # Create modified event with varied parameter
            modified_event = {k: v.clone() if torch.is_tensor(v) else v for k, v in true_event.items()}
            
            # Update direction if varying zenith/azimuth and network trained with direction
            if 'direction' in event_labels and (param_name == 'zenith' or param_name == 'azimuth'):
                theta = true_event['zenith'].item() if 'zenith' in true_event else cart_to_sph(modified_event['direction'])[0].item()
                phi = true_event['azimuth'].item() if 'azimuth' in true_event else cart_to_sph(modified_event['direction'])[1].item()
                
                if param_name == 'zenith':
                    theta = torch.tensor(param_val, dtype=torch.float32)
                elif param_name == 'azimuth':
                    phi = torch.tensor(param_val, dtype=torch.float32)
                modified_event['direction'] = sph_to_cart(theta, phi)
            
            # Set zenith/azimuth in modified_event if they are being varied
            if param_name == 'zenith':
                modified_event['zenith'] = torch.tensor([param_val], dtype=torch.float32)
            elif param_name == 'azimuth':
                modified_event['azimuth'] = torch.tensor([param_val], dtype=torch.float32)
            
            # Update the specific parameter
            if param_name == 'position':
                # Special handling for position (3D vector)
                if isinstance(modified_event[param_name], torch.Tensor):
                    modified_event[param_name] = modified_event[param_name].clone()
                    modified_event[param_name][0] = param_val  # Vary first coordinate
                else:
                    modified_event[param_name][0] = param_val
            elif param_name in ['x', 'y', 'z']:
                # Handle individual position coordinates
                coord_idx = {'x': 0, 'y': 1, 'z': 2}[param_name]
                if 'position' in modified_event:
                    if isinstance(modified_event['position'], torch.Tensor):
                        modified_event['position'] = modified_event['position'].clone()
                        modified_event['position'][0][coord_idx] = param_val
                    else:
                        modified_event['position'][0][coord_idx] = param_val
            elif param_name in event_labels:
                # Only set if parameter is in event_labels
                modified_event[param_name] = torch.tensor([param_val], dtype=torch.float32)
            
            # Sum log-likelihoods across all detector points
            llr_sum = 0.0
            filtered_true_event = {k: v for k, v in true_event.items() if k in event_labels}

            if use_patd and patd_precomputed_obs is not None:
                # Fast batched path: single network forward pass for all detectors.
                with torch.no_grad():
                    llr_sum = llrnet.evaluate_patd_likelihood_batched_hypothesis(
                        modified_event, patd_precomputed_obs
                    )
            elif flow_model is not None or (parquet_light_yields is not None
                                            and use_rich_features and not use_patd):
                # Fast batched charge path: one forward pass over all detector
                # points for this hypothesis.
                llr_sum = _parquet_charge_llr_sum(modified_event)
            else:
                patd_iter = true_patd_results if use_patd else [None] * len(detector_points)
                ly_iter = true_light_yields if (not use_patd) else [None] * len(detector_points)
                for det_idx, (det_point, true_response, true_patd, true_ly) in enumerate(zip(
                    detector_points, true_detector_responses, patd_iter, ly_iter
                )):
                    if skip_zero_response and true_response == 0.0:
                        continue
                    with torch.no_grad():
                        if use_patd:
                            llr_result = llrnet.evaluate_patd_likelihood(
                                point=det_point,
                                event_data=modified_event,
                                signal_surrogate_func=signal_surrogate_func,
                                event_labels=event_labels,
                                use_rich_features=use_rich_features,
                                patd_result=true_patd,
                            )
                            llr_sum += llr_result['joint_log_likelihood']
                        elif use_rich_features:
                            features = llrnet.prepare_features_charge(
                                det_point, _charge_event(modified_event, det_idx), true_ly
                            )
                            llr_sum += llrnet.predict_log_likelihood_ratio(features.unsqueeze(0)).item()
                        else:
                            features = llrnet.prepare_data_from_raw(
                                point=det_point,
                                event_data=modified_event,
                                surrogate_func=signal_surrogate_func,
                                signal_event_data=true_event,
                                event_labels=event_labels,
                                noise_scale=0.0,
                            )
                            llr_sum += llrnet.predict_log_likelihood_ratio(features.unsqueeze(0)).item()

            # Store raw NLL (will normalize later)
            nll = -llr_sum
            nll_values.append(nll)
            processed_landscape_points += 1
            _maybe_print_landscape_progress(
                processed_landscape_points,
                total_landscape_points,
                f"NLL landscape ({param_name})",
            )
        
        nll_values = np.array(nll_values)
        
        # Normalize to minimum NLL value
        min_nll = np.min(nll_values)
        nll_values = nll_values - min_nll
        
        # Find minimum location
        min_idx = np.argmin(nll_values)
        min_param_val = param_values[min_idx]
        
        # Create 1D plot
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(param_values, nll_values, 'b-', linewidth=2)
        
        # Mark minimum NLL value
        ax.plot(min_param_val, 0.0, 'g*', markersize=15, 
               markeredgecolor='black', markeredgewidth=1.5, label='Minimum NLL', zorder=5)
        
        # Mark true parameter value
        if param_name in ['x', 'y', 'z']:
            coord_idx = {'x': 0, 'y': 1, 'z': 2}[param_name]
            true_param_val = true_event['position'][0][coord_idx]
            if isinstance(true_param_val, torch.Tensor):
                true_param_val = true_param_val.item()
        else:
            true_param_val = true_event[param_name]
            if isinstance(true_param_val, torch.Tensor):
                true_param_val = true_param_val.item() if true_param_val.numel() == 1 else true_param_val[0].item()
        true_nll_val = nll_values[np.argmin(np.abs(param_values - true_param_val))]
        label_text = f'True value'
        ax.axvline(true_param_val, color='r', linestyle='--', linewidth=2, label=label_text)
        ax.plot(
            true_param_val,
            true_nll_val,
            'r*',
            markersize=12,
            markeredgecolor='white',
            markeredgewidth=1.0,
            zorder=6,
        )

        if plot_opposite_direction_true_params and param_name in ('zenith', 'azimuth'):
            opp_param_val = None
            if param_name == 'zenith':
                opp_param_val = opp_zenith
            elif param_name == 'azimuth':
                opp_param_val = opp_azimuth

            if opp_param_val is not None and np.isfinite(opp_param_val):
                if not np.isfinite(true_param_val) or abs(float(opp_param_val) - float(true_param_val)) > 1e-12:
                    ax.axvline(
                        opp_param_val,
                        color='magenta',
                        linestyle='--',
                        linewidth=2,
                        label='Opposite-direction true value',
                    )
                    opp_nll_val = nll_values[np.argmin(np.abs(param_values - opp_param_val))]
                    ax.plot(
                        opp_param_val,
                        opp_nll_val,
                        'm*',
                        markersize=11,
                        markeredgecolor='white',
                        markeredgewidth=1.0,
                        zorder=6,
                    )
        
        # Add horizontal lines for contour levels
        for level in contour_levels:
            ax.axhline(level, color='gray', linestyle=':', alpha=0.5, linewidth=1)
            ax.text(param_min + 0.02*(param_max-param_min), level, f'NLL={level}', 
                   fontsize=9, va='bottom', color='gray')
        
        ax.set_xlabel(param_name.capitalize(), fontsize=12)
        ax.set_ylabel('Negative Log-Likelihood', fontsize=12)
        title_suffix = f' ({num_effective_detector_points} effective detector points)'
        ax.set_title(f'NLL Landscape: {param_name}{title_suffix}', fontsize=14)
        if param_name == 'energy':
            ax.set_xscale('log')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        result = {
            'fig': fig,
            'ax': ax,
            'true_event': true_event,
            'true_nll': true_nll_val,
            'detector_points': detector_points,
            'eff_num_detector_points': num_effective_detector_points,
            'param_grid': param_values,
            'nll_grid': nll_values
        }
        
    else:
        # 2D case
        param1_name, param2_name = param_names
        param1_min, param1_max = param_ranges[param1_name]
        param2_min, param2_max = param_ranges[param2_name]
        
        # Check if we should use Mollweide projection
        is_mollweide = (use_mollweide and 
                       set(param_names) == {'zenith', 'azimuth'})
        
        # Use log spacing for energy parameters
        if param1_name == 'energy':
            param1_values = np.logspace(np.log10(param1_min), np.log10(param1_max), n_points)
        else:
            param1_values = np.linspace(param1_min, param1_max, n_points)
        
        if param2_name == 'energy':
            param2_values = np.logspace(np.log10(param2_min), np.log10(param2_max), n_points)
        else:
            param2_values = np.linspace(param2_min, param2_max, n_points)
        
        param1_grid, param2_grid = np.meshgrid(param1_values, param2_values)
        nll_grid = np.zeros_like(param1_grid)
        processed_landscape_points = 0
        total_landscape_points = n_points * n_points
        
        # Calculate NLL for each parameter combination (summed across detector points)
        for i in range(n_points):
            for j in range(n_points):
                # Create modified event
                modified_event = {k: v.clone() if torch.is_tensor(v) else v for k, v in true_event.items()}
                
                # Update direction if varying zenith/azimuth and network trained with direction
                if 'direction' in event_labels:
                    if param1_name == 'zenith' or param2_name == 'zenith' or param1_name == 'azimuth' or param2_name == 'azimuth':
                        theta = true_event['zenith'] if 'zenith' in true_event else cart_to_sph(true_event['direction'])[0]
                        phi = true_event['azimuth'] if 'azimuth' in true_event else cart_to_sph(true_event['direction'])[1]
                        
                        if param1_name == 'zenith':
                            theta = torch.tensor(param1_grid[i, j], dtype=torch.float32)
                        elif param1_name == 'azimuth':
                            phi = torch.tensor(param1_grid[i, j], dtype=torch.float32)
                        if param2_name == 'zenith':
                            theta = torch.tensor(param2_grid[i, j], dtype=torch.float32)
                        elif param2_name == 'azimuth':
                            phi = torch.tensor(param2_grid[i, j], dtype=torch.float32)
                        
                        modified_event['direction'] = sph_to_cart(theta, phi)
                
                # Set zenith/azimuth in modified_event if they are being varied
                if param1_name == 'zenith':
                    modified_event['zenith'] = torch.tensor([param1_grid[i, j]], dtype=torch.float32)
                elif param1_name == 'azimuth':
                    modified_event['azimuth'] = torch.tensor([param1_grid[i, j]], dtype=torch.float32)
                if param2_name == 'zenith':
                    modified_event['zenith'] = torch.tensor([param2_grid[i, j]], dtype=torch.float32)
                elif param2_name == 'azimuth':
                    modified_event['azimuth'] = torch.tensor([param2_grid[i, j]], dtype=torch.float32)
                
                # Update both parameters (only if in event_labels or position-related)
                for param_name, param_val in [(param1_name, param1_grid[i, j]), 
                                               (param2_name, param2_grid[i, j])]:
                    if param_name == 'position':
                        if isinstance(modified_event[param_name], torch.Tensor):
                            modified_event[param_name] = modified_event[param_name].clone()
                            modified_event[param_name][0] = param_val
                        else:
                            modified_event[param_name][0] = param_val
                    elif param_name in ['x', 'y', 'z']:
                        # Handle individual position coordinates
                        coord_idx = {'x': 0, 'y': 1, 'z': 2}[param_name]
                        if 'position' in modified_event:
                            if isinstance(modified_event['position'], torch.Tensor):
                                modified_event['position'] = modified_event['position'].clone()
                                modified_event['position'][0][coord_idx] = param_val
                            else:
                                modified_event['position'][0][coord_idx] = param_val
                    elif param_name in event_labels:
                        # Only set if parameter is in event_labels
                        modified_event[param_name] = torch.tensor([param_val], dtype=torch.float32)
                
                # Sum log-likelihoods across all detector points
                llr_sum = 0.0
                filtered_true_event = {k: v for k, v in true_event.items() if k in event_labels}

                if use_patd and patd_precomputed_obs is not None:
                    with torch.no_grad():
                        llr_sum = llrnet.evaluate_patd_likelihood_batched_hypothesis(
                            modified_event, patd_precomputed_obs
                        )
                elif flow_model is not None or (parquet_light_yields is not None
                                                and use_rich_features and not use_patd):
                    # Fast batched charge path: one forward pass over all detector
                    # points for this hypothesis. (The 2-D grid previously fell
                    # through to the per-detector loop even for parquet events.)
                    llr_sum = _parquet_charge_llr_sum(modified_event)
                else:
                    patd_iter = true_patd_results if use_patd else [None] * len(detector_points)
                    ly_iter = true_light_yields if (not use_patd) else [None] * len(detector_points)
                    for det_point, true_response, true_patd, true_ly in zip(
                        detector_points, true_detector_responses, patd_iter, ly_iter
                    ):
                        if skip_zero_response and true_response == 0.0:
                            continue
                        with torch.no_grad():
                            if use_patd:
                                llr_result = llrnet.evaluate_patd_likelihood(
                                    point=det_point,
                                    event_data=modified_event,
                                    signal_surrogate_func=signal_surrogate_func,
                                    event_labels=event_labels,
                                    use_rich_features=use_rich_features,
                                    patd_result=true_patd,
                                )
                                llr_sum += llr_result['joint_log_likelihood']
                            elif use_rich_features:
                                features = llrnet.prepare_features_charge(
                                    det_point, modified_event, true_ly
                                )
                                llr_sum += llrnet.predict_log_likelihood_ratio(features.unsqueeze(0)).item()
                            else:
                                features = llrnet.prepare_data_from_raw(
                                    point=det_point,
                                    event_data=modified_event,
                                    surrogate_func=signal_surrogate_func,
                                    signal_event_data=filtered_true_event,
                                    event_labels=event_labels,
                                    noise_scale=0.0,
                                )
                                llr_sum += llrnet.predict_log_likelihood_ratio(features.unsqueeze(0)).item()
                
                # Store raw NLL (will normalize later)
                nll_grid[i, j] = -llr_sum
                processed_landscape_points += 1
                _maybe_print_landscape_progress(
                    processed_landscape_points,
                    total_landscape_points,
                    f"NLL landscape ({param1_name} vs {param2_name})",
                )
        
        # Normalize to minimum NLL value
        min_nll = np.min(nll_grid)
        nll_grid = nll_grid - min_nll

        # Optional fixed color scale for contour fill/colorbar consistency across plots.
        nll_grid_for_fill = nll_grid
        fixed_fill_levels = None
        fixed_fill_vmax = None
        if nll_cbar_max is not None:
            try:
                nll_cbar_max = float(nll_cbar_max)
            except Exception:
                nll_cbar_max = None
            if nll_cbar_max is not None and np.isfinite(nll_cbar_max) and nll_cbar_max > 0.0:
                fixed_fill_vmax = float(nll_cbar_max)
                nll_grid_for_fill = np.clip(nll_grid, 0.0, fixed_fill_vmax)
                fixed_fill_levels = np.linspace(0.0, fixed_fill_vmax, 21)
        
        # Find minimum location
        min_idx = np.unravel_index(np.argmin(nll_grid), nll_grid.shape)
        min_param1_val = param1_grid[min_idx]
        min_param2_val = param2_grid[min_idx]
        
        # Create 2D contour plot
        if is_mollweide:
            # For Mollweide projection, we need azimuth in [-pi, pi] and zenith as latitude
            # Convert zenith (0 to pi) to latitude (-pi/2 to pi/2)
            # and azimuth (0 to 2pi) to longitude (-pi to pi)
            
            # Determine which parameter is which
            if param1_name == 'azimuth':
                lon_grid = param1_grid - np.pi  # Convert [0, 2pi] to [-pi, pi]
                lat_grid = np.pi/2 - param2_grid  # Convert zenith [0, pi] to latitude [pi/2, -pi/2]
                lon_values = param1_values - np.pi
                lat_values = np.pi/2 - param2_values
            else:  # param1_name == 'zenith'
                lon_grid = param2_grid - np.pi  # Convert [0, 2pi] to [-pi, pi]
                lat_grid = np.pi/2 - param1_grid  # Convert zenith [0, pi] to latitude [pi/2, -pi/2]
                lon_values = param2_values - np.pi
                lat_values = np.pi/2 - param1_values
            
            fig = plt.figure(figsize=figsize)
            ax = fig.add_subplot(111, projection='mollweide')
            
            # Plot filled contours
            if fixed_fill_levels is not None and fixed_fill_vmax is not None:
                contourf = ax.contourf(
                    lon_grid,
                    lat_grid,
                    nll_grid_for_fill,
                    levels=fixed_fill_levels,
                    vmin=0.0,
                    vmax=fixed_fill_vmax,
                    cmap=cmap,
                    alpha=0.7,
                    extend='max',
                )
            else:
                contourf = ax.contourf(
                    lon_grid,
                    lat_grid,
                    nll_grid_for_fill,
                    levels=20,
                    cmap=cmap,
                    alpha=0.7,
                )
            
            # Plot contour lines at specific levels
            contour = ax.contour(lon_grid, lat_grid, nll_grid, 
                                levels=contour_levels, colors='white', 
                                linewidths=2, alpha=0.8)
            try:
                ax.clabel(contour, inline=True, fontsize=10, fmt='%.0f')
            except (IndexError, ValueError):
                # Skip labeling if contours are invalid or too sparse in Mollweide projection
                pass
            
            # Mark minimum NLL location (convert to lat/lon)
            if param1_name == 'azimuth':
                min_lon = min_param1_val - np.pi
                min_lat = np.pi/2 - min_param2_val
            else:
                min_lon = min_param2_val - np.pi
                min_lat = np.pi/2 - min_param1_val
            
            ax.plot(min_lon, min_lat, 'g*', markersize=20, 
                   markeredgecolor='black', markeredgewidth=2, label='Minimum NLL', zorder=5)
            
            # Mark true parameter values (convert to lat/lon)
            if param1_name in ['x', 'y', 'z']:
                coord_idx = {'x': 0, 'y': 1, 'z': 2}[param1_name]
                true_param1_val = true_event['position'][0][coord_idx]
                if isinstance(true_param1_val, torch.Tensor):
                    true_param1_val = true_param1_val.item()
            else:
                true_param1_val = true_event[param1_name]
                if isinstance(true_param1_val, torch.Tensor):
                    true_param1_val = true_param1_val.item() if true_param1_val.numel() == 1 else true_param1_val[0].item()
            
            if param2_name in ['x', 'y', 'z']:
                coord_idx = {'x': 0, 'y': 1, 'z': 2}[param2_name]
                true_param2_val = true_event['position'][0][coord_idx]
                if isinstance(true_param2_val, torch.Tensor):
                    true_param2_val = true_param2_val.item()
            else:
                true_param2_val = true_event[param2_name]
                if isinstance(true_param2_val, torch.Tensor):
                    true_param2_val = true_param2_val.item() if true_param2_val.numel() == 1 else true_param2_val[0].item()
            
            if param1_name == 'azimuth':
                true_lon = true_param1_val - np.pi
                true_lat = np.pi/2 - true_param2_val
            else:
                true_lon = true_param2_val - np.pi
                true_lat = np.pi/2 - true_param1_val
            
            # Get NLL at true parameter values
            true_idx1 = np.argmin(np.abs(param1_values - true_param1_val))
            true_idx2 = np.argmin(np.abs(param2_values - true_param2_val))
            true_nll_val = nll_grid[true_idx2, true_idx1]
            
            ax.plot(true_lon, true_lat, 'r*', markersize=20, 
                   markeredgecolor='white', markeredgewidth=2, label='True values', zorder=5)

            if plot_opposite_direction_true_params:
                opp_param1_val = true_param1_val
                opp_param2_val = true_param2_val
                if param1_name == 'zenith' and opp_zenith is not None:
                    opp_param1_val = opp_zenith
                elif param1_name == 'azimuth' and opp_azimuth is not None:
                    opp_param1_val = opp_azimuth
                if param2_name == 'zenith' and opp_zenith is not None:
                    opp_param2_val = opp_zenith
                elif param2_name == 'azimuth' and opp_azimuth is not None:
                    opp_param2_val = opp_azimuth

                if np.isfinite(opp_param1_val) and np.isfinite(opp_param2_val):
                    if param1_name == 'azimuth':
                        opp_lon = opp_param1_val - np.pi
                        opp_lat = np.pi/2 - opp_param2_val
                    else:
                        opp_lon = opp_param2_val - np.pi
                        opp_lat = np.pi/2 - opp_param1_val

                    if abs(float(opp_lon) - float(true_lon)) > 1e-12 or abs(float(opp_lat) - float(true_lat)) > 1e-12:
                        ax.plot(
                            opp_lon,
                            opp_lat,
                            'm*',
                            markersize=16,
                            markeredgecolor='white',
                            markeredgewidth=1.5,
                            label='Opposite true direction',
                            zorder=5,
                        )
            
            # Set custom tick labels in degrees
            # Azimuth: convert from [-π, π] to [0°, 360°]
            ax.set_xlabel('Azimuth (degrees)', fontsize=12)
            xticks_rad = ax.get_xticks()
            xticks_deg = [(x + np.pi) * 180 / np.pi for x in xticks_rad]
            ax.set_xticklabels([f'{int(deg)}°' for deg in xticks_deg])
            
            # Zenith: convert from [-π/2, π/2] to [0°, 180°]
            ax.set_ylabel('Zenith (degrees)', fontsize=12)
            yticks_rad = ax.get_yticks()
            yticks_deg = [(np.pi/2 - y) * 180 / np.pi for y in yticks_rad]
            ax.set_yticklabels([f'{int(deg)}°' for deg in yticks_deg])
            
            title_suffix = f' ({num_effective_detector_points} effective detector points)'
            ax.set_title(f'NLL Landscape{title_suffix}', fontsize=14)
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Add colorbar
            cbar = plt.colorbar(contourf, ax=ax, orientation='horizontal', pad=0.07, fraction=0.046)
            cbar.set_label('Negative Log-Likelihood', fontsize=11)
            
        else:
            # Standard Cartesian plot
            fig, ax = plt.subplots(figsize=figsize)
            
            # Plot filled contours
            if fixed_fill_levels is not None and fixed_fill_vmax is not None:
                contourf = ax.contourf(
                    param1_grid,
                    param2_grid,
                    nll_grid_for_fill,
                    levels=fixed_fill_levels,
                    vmin=0.0,
                    vmax=fixed_fill_vmax,
                    cmap=cmap,
                    alpha=0.7,
                    extend='max',
                )
            else:
                contourf = ax.contourf(
                    param1_grid,
                    param2_grid,
                    nll_grid_for_fill,
                    levels=20,
                    cmap=cmap,
                    alpha=0.7,
                )
            
            # Plot contour lines at specific levels
            contour = ax.contour(param1_grid, param2_grid, nll_grid, 
                                levels=contour_levels, colors='white', 
                                linewidths=2, alpha=0.8)
            ax.clabel(contour, inline=True, fontsize=10, fmt='%.0f')
            
            # Mark minimum NLL location
            ax.plot(min_param1_val, min_param2_val, 'g*', markersize=20, 
                   markeredgecolor='black', markeredgewidth=2, label='Minimum NLL', zorder=5)
            
            # Mark true parameter values
            if param1_name in ['x', 'y', 'z']:
                coord_idx = {'x': 0, 'y': 1, 'z': 2}[param1_name]
                true_param1_val = true_event['position'][0][coord_idx]
                if isinstance(true_param1_val, torch.Tensor):
                    true_param1_val = true_param1_val.item()
          
            else:
                true_param1_val = true_event[param1_name]
                if isinstance(true_param1_val, torch.Tensor):
                    true_param1_val = true_param1_val.item() if true_param1_val.numel() == 1 else true_param1_val[0].item()
            
            if param2_name in ['x', 'y', 'z']:
                coord_idx = {'x': 0, 'y': 1, 'z': 2}[param2_name]
                true_param2_val = true_event['position'][0][coord_idx]
                if isinstance(true_param2_val, torch.Tensor):
                    true_param2_val = true_param2_val.item()
            else:
                true_param2_val = true_event[param2_name]
                if isinstance(true_param2_val, torch.Tensor):
                    true_param2_val = true_param2_val.item() if true_param2_val.numel() == 1 else true_param2_val[0].item()
            
            # Get NLL at true parameter values
            true_idx1 = np.argmin(np.abs(param1_values - true_param1_val))
            true_idx2 = np.argmin(np.abs(param2_values - true_param2_val))
            true_nll_val = nll_grid[true_idx2, true_idx1]  # Note: meshgrid uses (y, x) indexing
                
            ax.plot(true_param1_val, true_param2_val, 'r*', markersize=20, 
                   markeredgecolor='white', markeredgewidth=2, label='True values', zorder=5)

            if plot_opposite_direction_true_params:
                opp_param1_val = true_param1_val
                opp_param2_val = true_param2_val
                if param1_name == 'zenith' and opp_zenith is not None:
                    opp_param1_val = opp_zenith
                elif param1_name == 'azimuth' and opp_azimuth is not None:
                    opp_param1_val = opp_azimuth
                if param2_name == 'zenith' and opp_zenith is not None:
                    opp_param2_val = opp_zenith
                elif param2_name == 'azimuth' and opp_azimuth is not None:
                    opp_param2_val = opp_azimuth

                if np.isfinite(opp_param1_val) and np.isfinite(opp_param2_val):
                    if abs(float(opp_param1_val) - float(true_param1_val)) > 1e-12 or abs(float(opp_param2_val) - float(true_param2_val)) > 1e-12:
                        ax.plot(
                            opp_param1_val,
                            opp_param2_val,
                            'm*',
                            markersize=16,
                            markeredgecolor='white',
                            markeredgewidth=1.5,
                            label='Opposite true direction',
                            zorder=5,
                        )
            
            ax.set_xlabel(param1_name.capitalize(), fontsize=12)
            ax.set_ylabel(param2_name.capitalize(), fontsize=12)
            title_suffix = f' ({num_effective_detector_points} effective detector points)'
            ax.set_title(f'NLL Landscape: {param1_name} vs {param2_name}{title_suffix}', fontsize=14)
            if param1_name == 'energy':
                ax.set_xscale('log')
            if param2_name == 'energy':
                ax.set_yscale('log')
            #fix legend to bottom left corner, next to cbar
            fig.legend(ax.get_legend_handles_labels()[0], ax.get_legend_handles_labels()[1], loc='lower left')
            
            # Add colorbar
            cbar = plt.colorbar(contourf, ax=ax)
            cbar.set_label('Negative Log-Likelihood', fontsize=11)
        
        result = {
            'fig': fig,
            'ax': ax,
            'true_event': true_event,
            'true_nll': true_nll_val,
            'min_nll_params': {param1_name: min_param1_val, param2_name: min_param2_val},
            'detector_points': detector_points,
            'eff_num_detector_points': num_effective_detector_points,
            'param_grid': (param1_grid, param2_grid),
            'nll_grid': nll_grid
        }
    
    plt.tight_layout()
    return result

def plot_nll_landscape_compare(
    llrnet, 
    signal_sampler, 
    signal_surrogate_func,
    param_names=None, 
    param_ranges=None, 
    n_points=50,
    event_labels=['position', 'energy', 'zenith', 'azimuth'],
    true_event=None, 
    detector_point=None, 
    figsize=(10, 8),
    contour_levels=[1, 4, 9], 
    cmap='viridis',
    logscale_e = True
):
    """
    Compares the NLL landscape from LLRnet with a true Poisson NLL landscape.

    This function visualizes how the predicted negative log-likelihood from the network
    compares to an analytical NLL derived from a Poisson distribution. It plots contour
    lines for both landscapes on the same axes.
    
    When multiple detector points are provided, the log-likelihoods are summed
    across all points to produce a combined likelihood landscape for both the
    network prediction and the true Poisson likelihood.

    Parameters:
    -----------
    llrnet : LLRnet
        Trained LLRnet instance (must be trained with signal-only approach).
    signal_sampler : ToySampler
        Sampler for generating signal event parameters and detector points.
    signal_surrogate_func : callable
        Function to calculate light yield for signal events (e.g., LightSabre).
    param_names : list of str, optional
        Names of 2 parameters to vary. Defaults to ['energy', 'zenith'].
    param_ranges : dict, optional
        Dictionary mapping parameter names to (min, max) tuples.
    n_points : int
        Number of points to sample along each parameter axis.
    event_labels : list
        List of event parameter keys to include as features.
    true_event : dict, optional
        True event parameters. If None, a new event is sampled.
    detector_point : torch.Tensor or list of torch.Tensor, optional
        Detector point coordinates. Can be a single point or a list/tensor of multiple points.
        If None, a new point is sampled. If multiple points, log-likelihoods are summed.
    figsize : tuple
        Figure size for the plot.
    contour_levels : list
        NLL contour levels to plot (default: [1, 4, 9] for ~1-3 sigma).
    cmap : str
        Colormap for the plot background.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    if not llrnet.is_trained:
        raise RuntimeError("LLRnet must be trained before plotting NLL landscape")

    if param_names is None:
        param_names = ['energy', 'zenith']
    if len(param_names) != 2:
        raise ValueError("This comparison function is designed for 2 parameters.")

    # 1. Setup: Get true event, detector point, and observed light yield
    if true_event is None:
        true_event = signal_sampler.sample_events(1)[0]
    if detector_point is None:
        detector_point = signal_sampler.sample_detector_points(1).squeeze()
    
    # Handle multiple detector points
    if isinstance(detector_point, list):
        detector_points = [p.to(llrnet.device) if isinstance(p, torch.Tensor) else torch.tensor(p, device=llrnet.device) for p in detector_point]
    elif isinstance(detector_point, torch.Tensor):
        if detector_point.ndim == 1:
            detector_points = [detector_point.to(llrnet.device)]
        else:
            detector_points = [p.to(llrnet.device) for p in detector_point]
    else:
        detector_points = [torch.tensor(detector_point, device=llrnet.device)]
    
    num_detector_points = len(detector_points)

    # Get observed light yields for all detector points
    ly_observed_list = []
    with torch.no_grad():
        for det_point in detector_points:
            ly_obs = signal_surrogate_func(opt_point=det_point, event_params=true_event)
            # Ensure observed light yield is non-negative for Poisson likelihood
            ly_obs = torch.clamp(ly_obs, min=0.0)
            ly_observed_list.append(ly_obs)

    # 2. Create parameter grids
    param1_name, param2_name = param_names
    if param_ranges is None:
        param_ranges = {}
        for param_name in param_names:
            true_val = true_event[param_name].item()
            param_ranges[param_name] = (true_val * 0.5, true_val * 1.5)

    param1_min, param1_max = param_ranges[param1_name]
    param2_min, param2_max = param_ranges[param2_name]
    
    # Use log spacing for energy parameters
    if param1_name == 'energy':
        param1_values = np.logspace(np.log10(param1_min), np.log10(param1_max), n_points)
    else:
        param1_values = np.linspace(param1_min, param1_max, n_points)
    
    if param2_name == 'energy':
        param2_values = np.logspace(np.log10(param2_min), np.log10(param2_max), n_points)
    else:
        param2_values = np.linspace(param2_min, param2_max, n_points)
    
    param1_grid, param2_grid = np.meshgrid(param1_values, param2_values)
    
    nll_grid_net = np.zeros_like(param1_grid)
    nll_grid_true = np.zeros_like(param1_grid)

    # 3. Calculate NLL grids for both models (summed across detector points)
    for i in range(n_points):
        for j in range(n_points):
            hypothesis_event = {k: v.clone() if torch.is_tensor(v) else v for k, v in true_event.items()}

            # Update direction if varying zenith/azimuth and network trained with direction
            if 'direction' in event_labels:
                if param1_name == 'zenith' or param2_name == 'zenith' or param1_name == 'azimuth' or param2_name == 'azimuth':
                    # Get current angles from direction
                    theta = true_event['zenith'] if 'zenith' in true_event else cart_to_sph(true_event['direction'])[0]
                    phi = true_event['azimuth'] if 'azimuth' in true_event else cart_to_sph(true_event['direction'])[1]
                    
                    # Update the angle being varied
                    if param1_name == 'zenith':
                        theta = torch.tensor(param1_grid[i, j], dtype=torch.float32)
                    elif param1_name == 'azimuth':
                        phi = torch.tensor(param1_grid[i, j], dtype=torch.float32)
                    if param2_name == 'zenith':
                        theta = torch.tensor(param2_grid[i, j], dtype=torch.float32)
                    elif param2_name == 'azimuth':
                        phi = torch.tensor(param2_grid[i, j], dtype=torch.float32)
                    
                    # Update direction vector
                    hypothesis_event['direction'] = sph_to_cart(theta, phi)
            
            # Set zenith/azimuth explicitly if they are being varied
            if param1_name == 'zenith':
                hypothesis_event['zenith'] = torch.tensor([param1_grid[i, j]], device=llrnet.device, dtype=torch.float32)
            elif param1_name == 'azimuth':
                hypothesis_event['azimuth'] = torch.tensor([param1_grid[i, j]], device=llrnet.device, dtype=torch.float32)
            if param2_name == 'zenith':
                hypothesis_event['zenith'] = torch.tensor([param2_grid[i, j]], device=llrnet.device, dtype=torch.float32)
            elif param2_name == 'azimuth':
                hypothesis_event['azimuth'] = torch.tensor([param2_grid[i, j]], device=llrnet.device, dtype=torch.float32)
            
            # Set parameters if they're in event_labels
            if param1_name in event_labels:
                hypothesis_event[param1_name] = torch.tensor([param1_grid[i, j]], device=llrnet.device, dtype=torch.float32)
            if param2_name in event_labels:
                hypothesis_event[param2_name] = torch.tensor([param2_grid[i, j]], device=llrnet.device, dtype=torch.float32)
            
            # Sum across all detector points for both network and true likelihood
            llr_sum = 0.0
            nll_true_sum = 0.0
            
            for det_point, ly_obs in zip(detector_points, ly_observed_list):
                # a) NLL from LLRnet
                features = llrnet.prepare_data_from_raw(
                    point=det_point,
                    event_data=hypothesis_event,
                    surrogate_func=signal_surrogate_func,
                    signal_event_data=true_event,
                    event_labels=event_labels,
                )
                
                with torch.no_grad():
                    llr = llrnet.predict_log_likelihood_ratio(features.unsqueeze(0)).item()
                    llr_sum += llr
                
                # b) "True" NLL from Poisson Likelihood
                with torch.no_grad():
                    ly_expected = signal_surrogate_func(opt_point=det_point, event_params=hypothesis_event)
                    ly_expected = torch.clamp(ly_expected, min=1e-10)
                    
                    # Poisson log-likelihood: log(P(obs|expected)) = obs*log(expected) - expected - log(obs!)
                    # For NLL we need -log(P(obs|expected))
                    
                    poisson_nll = (ly_expected - ly_obs * torch.log(ly_expected)).sum().item() + torch.lgamma(ly_obs + 1).sum().item()
                    nll_true_sum += poisson_nll
            
            nll_grid_net[i, j] = -llr_sum
            nll_grid_true[i, j] = nll_true_sum

    # 4. Normalize grids and plot
    nll_grid_net -= np.min(nll_grid_net)
    nll_grid_true -= np.min(nll_grid_true)

    fig, ax = plt.subplots(figsize=figsize)

    # Plot contour lines for both NLLs (no filled contours)
    contour_true = ax.contour(param1_grid, param2_grid, nll_grid_true, levels=contour_levels, colors='black', linewidths=2, linestyles='--')
    contour_net = ax.contour(param1_grid, param2_grid, nll_grid_net, levels=contour_levels, colors='red', linewidths=2)
    
    # Add contour labels
    ax.clabel(contour_true, inline=True, fontsize=10, fmt='%.0f')
    ax.clabel(contour_net, inline=True, fontsize=10, fmt='%.0f')
    
    # Create proxy artists for legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='red', lw=2, label='LLRnet Predicted NLL'),
        Line2D([0], [0], color='black', lw=2, linestyle='--', label='Poisson NLL'),
        Line2D([0], [0], color='green', marker='*', markersize=15, label='True Parameters'),
        Line2D([0], [0], color='red', marker='o', markersize=10, label='LLRnet Min NLL', linestyle='None'),
        Line2D([0], [0], color='black', marker='s', markersize=10, label='Poisson Min NLL', linestyle='None')
    ]

    # Mark true parameter values and minimum NLL locations
    true_param1_val = true_event[param1_name].item()
    true_param2_val = true_event[param2_name].item()
    ax.plot(true_param1_val, true_param2_val, 'g*', markersize=15, markeredgecolor='white', label='True Parameters', zorder=10)
    ax.plot(param1_grid[np.unravel_index(np.argmin(nll_grid_net), nll_grid_net.shape)],
            param2_grid[np.unravel_index(np.argmin(nll_grid_net), nll_grid_net.shape)],
            'ro', markersize=10, label='LLRnet Min NLL', zorder=10)
    ax.plot(param1_grid[np.unravel_index(np.argmin(nll_grid_true), nll_grid_true.shape)],
            param2_grid[np.unravel_index(np.argmin(nll_grid_true), nll_grid_true.shape)],
            'ks', markersize=10, label='Poisson Min NLL', zorder=10)

    ax.set_xlabel(param1_name.capitalize(), fontsize=12)
    ax.set_ylabel(param2_name.capitalize(), fontsize=12)
    title_suffix = f' ({num_detector_points} detector points)' if num_detector_points > 1 else ''
    ax.set_title(f'NLL Comparison: {param1_name} vs {param2_name}{title_suffix}', fontsize=14)
    if param1_name == 'energy':
        ax.set_xscale('log')
    if param2_name == 'energy':
        ax.set_yscale('log')
    ax.legend(handles=legend_elements)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return {
        'fig': fig, 'ax': ax, 'true_event': true_event, 'detector_points': detector_points,
        'num_detector_points': num_detector_points,
        'param_grid': (param1_grid, param2_grid), 'nll_grid_net': nll_grid_net, 'nll_grid_true': nll_grid_true
    }


def plot_nll_landscape_with_sampling(
    llrnet, 
    signal_sampler, 
    signal_surrogate_func,
    param_name='energy',
    param_range=None,
    n_param_points=50,
    num_detector_points=10,
    num_iterations=100,
    event_labels=['position', 'energy', 'zenith', 'azimuth'],
    true_event=None,
    figsize=(10, 8),
    contour_percentiles=[2.5, 97.5],  # 95% confidence interval
    cmap='viridis',
    skip_zero_response=False,
    min_detector_points = 1
):
    """
    Plot NLL landscape with uncertainty from random detector point sampling.
    
    This function evaluates the NLL landscape for a single parameter while randomly
    sampling detector points multiple times. For each parameter value, it:
    1. Randomly samples N detector points (num_detector_points times)
    2. Calculates the summed NLL across those points
    3. Repeats this process multiple times (num_iterations)
    4. Plots the median NLL and confidence interval (default 95%)
    
    This provides insight into how the NLL landscape varies with different random
    selections of detector points, showing both the typical behavior (median) and
    the uncertainty (confidence interval).
    
    Parameters:
    -----------
    llrnet : LLRnet
        Trained LLRnet instance (must be trained with signal-only approach)
    signal_sampler : ToySampler
        Sampler instance for generating signal event parameters and detector points
    signal_surrogate_func : callable
        Function to calculate light yield for signal events
    param_name : str
        Name of the parameter to vary. Must be a key in event_labels.
        Examples: 'energy', 'zenith', 'azimuth'
    param_range : tuple, optional
        (min, max) range for the parameter. If None, uses default ranges.
    n_param_points : int
        Number of points to sample along the parameter axis
    num_detector_points : int
        Number of detector points to randomly sample for each iteration
    num_iterations : int
        Number of random sampling iterations to perform at each parameter value
    event_labels : list
        List of event parameter keys to include as features
    true_event : dict, optional
        True event parameters. If None, samples a new event from signal_sampler.
    figsize : tuple
        Figure size (width, height)
    contour_percentiles : list
        Percentiles for confidence interval (default [2.5, 97.5] for 95% CI)
    cmap : str
        Colormap for the plot
    skip_zero_response : bool
        If True, skip detector points with zero response when calculating total LLR
        (effectively adds zero to the sum for those points). The title will show the
        average number of effective detector points used. (default: False)
        
    Returns:
    --------
    dict : Dictionary containing:
        - 'fig': matplotlib figure
        - 'ax': matplotlib axis
        - 'true_event': true event parameters used
        - 'param_values': parameter values tested
        - 'nll_median': median NLL at each parameter value
        - 'nll_lower': lower confidence bound
        - 'nll_upper': upper confidence bound
        - 'nll_all': all NLL values (n_param_points, num_iterations)
        
    Example:
    --------
    >>> # Plot energy landscape with uncertainty
    >>> result = plot_nll_landscape_with_sampling(
    ...     llrnet=trained_model,
    ...     signal_sampler=sampler,
    ...     signal_surrogate_func=signal_func,
    ...     param_name='energy',
    ...     param_range=(1.0, 100.0),
    ...     n_param_points=50,
    ...     num_detector_points=20,
    ...     num_iterations=100
    ... )
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    if not llrnet.is_trained:
        raise RuntimeError("LLRnet must be trained before plotting NLL landscape")
    
    # Sample true event if not provided
    if true_event is None:
        true_event = signal_sampler.sample_events(1)[0]
    
    # Get parameter range
    if param_range is None:
        if param_name == 'energy':
            param_range = (0.8, 1.0)
        elif param_name == 'zenith':
            param_range = (-np.pi, np.pi)
        elif param_name == 'azimuth':
            param_range = (0, 2*np.pi)
        elif param_name in ['x', 'y', 'z']:
            param_range = (-llrnet.domain_size/2, llrnet.domain_size/2)
        else:
            # Try to infer from true event
            if param_name in true_event:
                val = true_event[param_name]
                if isinstance(val, torch.Tensor):
                    val = val.item()
                param_range = (val * 0.5, val * 2.0)
            else:
                param_range = (0.0, 1.0)
    
    param_min, param_max = param_range
    
    # Use log spacing for energy
    if param_name == 'energy':
        param_values = np.logspace(np.log10(param_min), np.log10(param_max), n_param_points)
    else:
        param_values = np.linspace(param_min, param_max, n_param_points)
    
    # Store NLL values for all iterations
    nll_all = np.zeros((n_param_points, num_iterations))
    
    # Track effective detector points (non-zero response) for computing average
    effective_detector_counts = []
    
    # For each parameter value
    for param_idx, param_val in enumerate(param_values):
        # Create modified event with varied parameter
        modified_event = {k: v.clone() if torch.is_tensor(v) else v for k, v in true_event.items()}
        
        # Update direction if varying zenith/azimuth
        if 'direction' in event_labels and (param_name == 'zenith' or param_name == 'azimuth'):
            theta, phi = cart_to_sph(modified_event['direction'])
            if param_name == 'zenith':
                theta = torch.tensor(param_val, dtype=torch.float32)
            elif param_name == 'azimuth':
                phi = torch.tensor(param_val, dtype=torch.float32)
            modified_event['direction'] = sph_to_cart(theta, phi)
        
        # Set zenith/azimuth explicitly
        if param_name == 'zenith':
            modified_event['zenith'] = torch.tensor([param_val], dtype=torch.float32)
        elif param_name == 'azimuth':
            modified_event['azimuth'] = torch.tensor([param_val], dtype=torch.float32)
        
        # Update the specific parameter
        if param_name == 'position':
            if isinstance(modified_event[param_name], torch.Tensor):
                modified_event[param_name] = modified_event[param_name].clone()
                modified_event[param_name][0] = param_val
            else:
                modified_event[param_name][0] = param_val
        elif param_name in ['x', 'y', 'z']:
            coord_idx = {'x': 0, 'y': 1, 'z': 2}[param_name]
            if 'position' in modified_event:
                if isinstance(modified_event['position'], torch.Tensor):
                    modified_event['position'] = modified_event['position'].clone()
                    modified_event['position'][0][coord_idx] = param_val
                else:
                    modified_event['position'][0][coord_idx] = param_val
        elif param_name in event_labels:
            modified_event[param_name] = torch.tensor([param_val], dtype=torch.float32)
        
        # For each iteration, sample random detector points
        iter_idx = 0
        max_resample_attempts = 1000  # Prevent infinite loops
        while iter_idx < num_iterations:
            # Sample random detector points
            detector_points = signal_sampler.sample_detector_points(num_detector_points)
            
            # Get true detector responses for these points
            true_detector_responses = []
            for det_point in detector_points:
                true_detector_responses.append(signal_surrogate_func(
                    opt_point=det_point,
                    event_params=true_event
                ))
            
            # Count effective detector points (non-zero response)
            num_effective = sum(1 for resp in true_detector_responses if resp != 0.0)
            
            # If skip_zero_response is True, resample if no effective points
            if skip_zero_response and num_effective < min_detector_points:
                max_resample_attempts -= 1
                if max_resample_attempts > 0:
                    continue  # Resample detector points
            
            # Valid set of detector points found
            effective_detector_counts.append(num_effective)
            
            # Sum log-likelihoods across all detector points
            llr_sum = 0.0
            # filtered_true_event = {k: v for k, v in true_event.items() if k in event_labels}
            
            for det_point, true_response in zip(detector_points, true_detector_responses):
                # Skip if response is zero and skip_zero_response is True
                if skip_zero_response and true_response == 0.0:
                    continue
                    
                # Create features
                features = llrnet.prepare_data_from_raw(
                    point=det_point,
                    event_data=modified_event,
                    surrogate_func=signal_surrogate_func,
                    signal_event_data=true_event,
                    event_labels=event_labels,
                    noise_scale=0.0,
                )
                
                # Predict LLR and add to sum
                with torch.no_grad():
                    llr = llrnet.predict_log_likelihood_ratio(features.unsqueeze(0)).item()
                    llr_sum += llr
            
            # Store NLL for this iteration
            nll_all[param_idx, iter_idx] = -llr_sum
            iter_idx += 1  # Move to next iteration
    
    # Normalize NLL values for each iteration separately
    for iter_idx in range(num_iterations):
        min_nll = np.min(nll_all[:, iter_idx])
        nll_all[:, iter_idx] = nll_all[:, iter_idx] - min_nll
    
    # Calculate median and percentiles
    nll_median = np.median(nll_all, axis=1)
    nll_lower = np.percentile(nll_all, contour_percentiles[0], axis=1)
    nll_upper = np.percentile(nll_all, contour_percentiles[1], axis=1)
    
    min_nll = np.min(nll_median)
    nll_median = nll_median - min_nll
    nll_lower = nll_lower - min_nll
    nll_upper = nll_upper - min_nll
    
    # Find minimum of median
    min_idx = np.argmin(nll_median)
    min_param_val = param_values[min_idx]
    
    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot median line
    ax.plot(param_values, nll_median, 'b-', linewidth=2, label='Median NLL')
    
    # Plot confidence interval as shaded region
    ci_label = f'{contour_percentiles[1] - contour_percentiles[0]}% CI'
    ax.fill_between(param_values, nll_lower, nll_upper, alpha=0.3, label=ci_label)
    
    # Mark minimum NLL value
    ax.plot(min_param_val, nll_median[min_idx], 'g*', markersize=15,
            markeredgecolor='black', markeredgewidth=1.5, label='Minimum Median NLL', zorder=5)
    
    # Mark true parameter value
    if param_name in ['x', 'y', 'z']:
        coord_idx = {'x': 0, 'y': 1, 'z': 2}[param_name]
        true_param_val = true_event['position'][0][coord_idx]
        if isinstance(true_param_val, torch.Tensor):
            true_param_val = true_param_val.item()
    else:
        true_param_val = true_event[param_name]
        if isinstance(true_param_val, torch.Tensor):
            true_param_val = true_param_val.item() if true_param_val.numel() == 1 else true_param_val[0].item()
    
    ax.axvline(true_param_val, color='r', linestyle='--', linewidth=2,
               label=f'True value')
    
    ax.set_xlabel(param_name.capitalize(), fontsize=12)
    ax.set_ylabel('Negative Log-Likelihood', fontsize=12)
    
    # Calculate average effective detector points and create title
    if skip_zero_response and len(effective_detector_counts) > 0:
        avg_effective = np.mean(effective_detector_counts)
        title = f'NLL Landscape for: {param_name} with avg {avg_effective:.1f}/{num_detector_points} effective detector points'
    else:
        title = f'NLL Landscape for: {param_name} with {num_detector_points} detector points'
    ax.set_title(title, fontsize=14)
    
    if param_name == 'energy':
        ax.set_xscale('log')
    
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    return {
        'fig': fig,
        'ax': ax,
        'true_event': true_event,
        'param_values': param_values,
        'nll_median': nll_median,
        'nll_lower': nll_lower,
        'nll_upper': nll_upper,
        'nll_all': nll_all,
        'num_detector_points': num_detector_points,
        'num_iterations': num_iterations
    }


def plot_corner_compare(sets, variables=None, bins=40, levels=(0.393, 0.865),
                        smooth=1.0, colors=None, range_pct=(0.5, 99.5),
                        ranges=None, weights=None, fill_contours=True,
                        title=None, save_path=None, legend_fontsize=11,
                        show=True, **corner_kwargs):
    """Overlay corner plots of two or more labelled sample sets.

    Parameters
    ----------
    sets : dict
        ``{set name: {variable label: 1-D array}}``, e.g.
        ``{'data': {...}, 'sim': {...}}``. Insertion order sets the draw order.
    variables : list of str, optional
        Which variable labels to plot, in order. Defaults to the keys of the
        first set. Pass a subset to drop panels.
    ranges : list of (lo, hi), optional
        Per-variable axis ranges. By default taken from the ``range_pct``
        percentiles of all sets pooled, so the overlay stays aligned.
    weights : dict, optional
        ``{set name: 1-D array}`` of per-sample weights.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import corner as _corner

    names = list(sets.keys())
    if not names:
        raise ValueError("sets is empty")
    if variables is None:
        variables = list(sets[names[0]].keys())
    variables = list(variables)
    if len(variables) < 2:
        raise ValueError("need at least 2 variables for a corner plot")

    if colors is None:
        colors = ['C0', 'C1', 'C2', 'C3', 'C4'][:len(names)]

    arrs, wts = {}, {}
    for nm in names:
        missing = [v for v in variables if v not in sets[nm]]
        if missing:
            raise KeyError(f"set '{nm}' is missing variables {missing}")
        cols = [np.asarray(sets[nm][v], dtype=float).ravel() for v in variables]
        n = min(len(c) for c in cols)
        a = np.column_stack([c[:n] for c in cols])
        w = None
        if weights is not None and nm in weights and weights[nm] is not None:
            w = np.asarray(weights[nm], dtype=float).ravel()[:n]
        keep = np.isfinite(a).all(axis=1)
        if w is not None:
            keep &= np.isfinite(w)
        arrs[nm] = a[keep]
        wts[nm] = None if w is None else w[keep]
        if len(arrs[nm]) < 10:
            raise ValueError(f"set '{nm}' has only {len(arrs[nm])} finite rows")

    if ranges is None:
        pooled = np.vstack([arrs[nm] for nm in names])
        ranges = []
        for k in range(len(variables)):
            lo, hi = np.percentile(pooled[:, k], range_pct)
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo, hi = float(pooled[:, k].min()), float(pooled[:, k].max())
            if hi <= lo:
                hi = lo + 1e-9
            pad = 0.03 * (hi - lo)
            ranges.append((lo - pad, hi + pad))

    fig = None
    for nm, col in zip(names, colors):
        fig = _corner.corner(
            arrs[nm], labels=variables, range=ranges, bins=bins, levels=levels,
            smooth=smooth, color=col, fig=fig, weights=wts[nm],
            plot_datapoints=False, plot_density=False,
            fill_contours=fill_contours, no_fill_contours=not fill_contours,
            contour_kwargs=dict(linewidths=1.5),
            contourf_kwargs=dict(alpha=0.2),
            hist_kwargs=dict(density=True, lw=1.8),
            label_kwargs=dict(fontsize=11), max_n_ticks=4,
            **corner_kwargs)

    handles = [mpatches.Patch(color=c, label=f'{nm}  (n={len(arrs[nm]):,})')
               for nm, c in zip(names, colors)]
    fig.legend(handles=handles, loc='upper right', frameon=False,
               fontsize=legend_fontsize,
               bbox_to_anchor=(0.98, 0.98) if len(variables) > 2 else (1.0, 1.0))
    if title:
        fig.suptitle(title, fontsize=13, y=1.01)
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches='tight')
    if show:
        plt.show()
    return fig


def animate_flow_transport(model, context, z_range=(-4.5, 4.5), n_z=321,
                           n_steps=64, n_particles=1200, n_traj=21,
                           frame_stride=1, fps=12, save_path=None,
                           z_label='z  (standardised target)', title=None,
                           figsize=(13, 5.2), dens_max=None, verbose=True):
    """Animate a conditional flow transporting N(0,1) into p(z | c).

    The density is tracked in Lagrangian form: a fixed grid of base-space
    quantiles is integrated forward once while accumulating the divergence, so
    ``log p_t(z_t) = log p_0(z_0) - int_0^t div v dt'`` comes out of the same
    single pass that produces the trajectories. That is exact (up to the ODE
    step) and costs one integration for the whole animation rather than one per
    frame.

    Parameters
    ----------
    model : FlowMatchLY | FlowMatchATime | any subclass
        Needs ``_apply_context_norm``, ``_prep``, ``_velocity`` and ``_v_and_div``.
    context : Tensor, shape (context_dim,) or (1, context_dim)
        The single event/PMT context to condition on.
    n_particles : int
        Base-space quantile grid size; sets how smooth the density curve is.
    n_traj : int
        How many of those particles to draw as trajectories on the (z, t) plane.
    save_path : str or None
        Write a GIF here as well as returning the animation.

    Returns
    -------
    matplotlib.animation.FuncAnimation
        Display with ``HTML(anim.to_jshtml())`` for a play/pause control and a
        frame slider.
    """
    import math
    from matplotlib import animation

    # _velocity/_v_and_div want the STANDARDISED context; the public API
    # (log_prob_z, transport_to_base) standardises internally and must be given
    # the raw one. Passing a pre-normalised context to those double-standardises
    # it and silently returns a completely different flow.
    raw = model._prep(context.reshape(1, -1))
    c1 = model._apply_context_norm(raw)
    dt = 1.0 / int(n_steps)

    # ---- base-space quantile grid: deterministic, ordered, smooth ----
    u = (torch.arange(n_particles, dtype=c1.dtype, device=c1.device) + 0.5) / n_particles
    z0 = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
    z = z0.reshape(-1, 1)
    logp = -0.5 * z ** 2 - 0.5 * math.log(2.0 * math.pi)
    cB = c1.expand(z.shape[0], -1)

    Z = [z.reshape(-1).clone()]
    LP = [logp.reshape(-1).clone()]
    for i in range(int(n_steps)):
        tm = torch.full((z.shape[0],), (i + 0.5) * dt, device=c1.device, dtype=c1.dtype)
        v, div = model._v_and_div(z, tm, cB)
        z = z + dt * v
        logp = logp - dt * div
        Z.append(z.reshape(-1).clone())
        LP.append(logp.reshape(-1).clone())
    Z = [a.detach().cpu().numpy() for a in Z]
    P = [np.exp(a.detach().cpu().numpy()) for a in LP]

    if verbose:
        # (i) the tracked density must integrate to 1 at every t -- this checks the
        #     divergence accumulation on its own terms
        ii = [0, len(Z) // 2, len(Z) - 1]
        norms = ' '.join(f'{np.trapezoid(P[j], Z[j]):.4f}' for j in ii)
        print(f'int p_t dz at t = 0, 0.5, 1: {norms}  (want 1; the deficit is the '
              f'quantile grid missing the tails)')
        # (ii) and it must agree with the model's own backward integrator
        with torch.no_grad():
            k = np.linspace(0, n_particles - 1, 9).astype(int)
            zt = torch.as_tensor(Z[-1][k], device=c1.device, dtype=c1.dtype)
            ref = model.log_prob_z(zt, raw.expand(len(k), -1), n_steps=int(n_steps))
        err = np.abs(ref.detach().cpu().numpy() - LP[-1].detach().cpu().numpy()[k]).max()
        print(f'max |log p_1 Lagrangian - log_prob_z| = {err:.2e} nats')

    # ---- velocity field on a fixed (z, t) mesh, for the contour background ----
    zg = torch.linspace(z_range[0], z_range[1], int(n_z), device=c1.device, dtype=c1.dtype)
    tg = torch.linspace(0.0, 1.0, int(n_steps) + 1, device=c1.device, dtype=c1.dtype)
    cZ = c1.expand(int(n_z), -1)
    with torch.no_grad():
        V = torch.stack([
            model._velocity(zg.reshape(-1, 1),
                            torch.full((int(n_z),), float(tv), device=c1.device,
                                       dtype=c1.dtype), cZ).reshape(-1)
            for tv in tg]).detach().cpu().numpy()
    zg_np, tg_np = zg.detach().cpu().numpy(), tg.detach().cpu().numpy()

    frames = list(range(0, int(n_steps) + 1, max(int(frame_stride), 1)))
    if frames[-1] != int(n_steps):
        frames.append(int(n_steps))
    if dens_max is None:
        dens_max = 1.15 * max(float(np.nanmax(p)) for p in P)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=figsize)

    # static reference curves
    axL.plot(Z[0], P[0], color='0.65', lw=1.4, ls=':', label='t = 0  (Gaussian)')
    axL.plot(Z[-1], P[-1], color='0.25', lw=1.4, ls='--', label='t = 1  (learned)')
    (line_d,) = axL.plot([], [], color='C3', lw=2.4, label='p_t(z)')
    fill_d = [axL.fill_between(Z[0], 0, P[0], color='C3', alpha=.15, lw=0)]
    axL.set_xlim(*z_range); axL.set_ylim(0, dens_max)
    axL.set_xlabel(z_label); axL.set_ylabel('density')
    axL.legend(fontsize=8, loc='upper left'); axL.grid(alpha=.3)

    vmax = float(np.nanmax(np.abs(V))) or 1.0
    axR.contourf(zg_np, tg_np, V, levels=25, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    axR.contour(zg_np, tg_np, V, levels=11, colors='k', linewidths=.4, alpha=.35)
    sm = cm.ScalarMappable(norm=Normalize(-vmax, vmax), cmap='RdBu_r')
    fig.colorbar(sm, ax=axR, label='velocity  v(z, t | c)')
    tr_idx = np.linspace(0, n_particles - 1, min(int(n_traj), n_particles)).astype(int)
    traj = np.stack([Z[k][tr_idx] for k in range(len(Z))])        # (n_t, n_traj)
    tr_lines = [axR.plot([], [], color='0.15', lw=.9, alpha=.75)[0]
                for _ in range(len(tr_idx))]
    (pts,) = axR.plot([], [], 'o', color='C3', ms=3.5)
    hline = axR.axhline(0.0, color='C3', lw=1.4, ls='--')
    axR.set_xlim(*z_range); axR.set_ylim(0, 1)
    axR.set_xlabel(z_label); axR.set_ylabel('flow time  t')
    axR.set_title('velocity field and trajectories', fontsize=10)

    def _update(k):
        line_d.set_data(Z[k], P[k])
        fill_d[0].remove()
        fill_d[0] = axL.fill_between(Z[k], 0, P[k], color='C3', alpha=.15, lw=0)
        axL.set_title(f't = {k * dt:.3f}', fontsize=10)
        for j, ln in enumerate(tr_lines):
            ln.set_data(traj[:k + 1, j], tg_np[:k + 1])
        pts.set_data(Z[k][tr_idx], np.full(len(tr_idx), tg_np[k]))
        hline.set_ydata([tg_np[k], tg_np[k]])
        return [line_d, fill_d[0], pts, hline, *tr_lines]

    if title:
        fig.suptitle(title, y=1.0)
    plt.tight_layout()
    anim = animation.FuncAnimation(fig, _update, frames=frames,
                                   interval=1000 / max(fps, 1), blit=False)
    if save_path:
        anim.save(save_path, writer='pillow', fps=fps, dpi=95)
        if verbose:
            print(f'GIF -> {save_path}  ({len(frames)} frames)')
    plt.close(fig)
    return anim


def _nll_axis_values(name, rng, n, true_val):
    """Grid for one scanned parameter; energy is scanned logarithmically."""
    if name == 'energy':
        return np.logspace(np.log10(rng[0]), np.log10(rng[1]), n)
    return np.linspace(rng[0], rng[1], n)


def _draw_nll_landscape(axes, names, NLL, tv, best, title, contour_levels=(0, 1, 4, 9),
                        cmap='viridis', nll_cbar_max=None, fill_scale='auto',
                        use_mollweide=False, plot_opposite=False, figsize=(7, 5)):
    """1-D curve or filled-contour 2-D NLL landscape, in the plot_nll_landscape style."""
    if len(names) == 1:
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(axes[0], NLL, 'o-', lw=1.8, ms=4)
        if tv.get(names[0]) is not None:
            ax.axvline(float(tv[names[0]]), color='red', ls='--', lw=2,
                       label='True value')
        ax.axvline(best[names[0]], color='green', ls=':', lw=2, label='Minimum NLL')
        if names[0] == 'energy':
            ax.set_xscale('log')
        for lv in contour_levels:
            if lv > 0:
                ax.axhline(lv, color='gray', ls=':', alpha=.5, lw=1)
        ax.set_xlabel(f'{names[0].capitalize()}', fontsize=12)
        ax.set_ylabel('Negative Log-Likelihood', fontsize=11)
        ax.set_title(title, fontsize=14)
        ax.legend(); ax.grid(True, alpha=0.3)
    else:
        # filled contours + labelled white level lines, matching plot_nll_landscape.
        # These landscapes routinely span 0 -> 1e4+ nats with the well occupying <1%
        # of the grid, so a linear fill saturates to one colour; 'auto' switches to
        # log-spaced levels once the range makes that a problem.
        hi_fill = (float(nll_cbar_max) if nll_cbar_max is not None
                   else float(np.nanmax(NLL)))
        scale = fill_scale
        if scale == 'auto':
            scale = 'log' if hi_fill > 100.0 else 'linear'
        cbar_ticks = None
        if scale == 'log':
            pos = NLL[NLL > 0]
            lo_fill = min(float(np.nanmin(pos)) if pos.size else 0.1, 1.0)
            lo_fill = max(lo_fill, 1e-2)
            hi_fill = max(hi_fill, lo_fill * 10.0)
            fill_kw = dict(levels=np.logspace(np.log10(lo_fill), np.log10(hi_fill), 21),
                           extend='both')
            cbar_ticks = 10.0 ** np.arange(np.ceil(np.log10(lo_fill)),
                                           np.floor(np.log10(hi_fill)) + 1)
        else:
            fill_kw = dict(levels=np.linspace(0.0, hi_fill, 21), vmin=0.0,
                           vmax=hi_fill,
                           extend='max' if nll_cbar_max is not None else 'neither')
        lines = [lv for lv in contour_levels if np.nanmin(NLL) < lv < np.nanmax(NLL)]

        if use_mollweide and set(names) == {'zenith', 'azimuth'}:
            iz, ia = names.index('zenith'), names.index('azimuth')
            Z = NLL if iz == 0 else NLL.T
            lat = np.pi / 2 - axes[iz]
            lon = axes[ia] - np.pi
            fig = plt.figure(figsize=figsize)
            ax = fig.add_subplot(111, projection='mollweide')
            cf = ax.contourf(lon, lat, Z, cmap=cmap, alpha=.7, **fill_kw)
            if lines:
                cs = ax.contour(lon, lat, Z, levels=lines, colors='white',
                                linewidths=2, alpha=.8)
                try:
                    ax.clabel(cs, inline=True, fontsize=10, fmt='%.0f')
                except (IndexError, ValueError):
                    pass                    # too sparse to label in this projection
            ax.plot(best['azimuth'] - np.pi, np.pi / 2 - best['zenith'], 'g*',
                    markersize=20, markeredgecolor='black', markeredgewidth=2,
                    label='Minimum NLL', zorder=5)
            ax.plot(float(tv['azimuth']) - np.pi, np.pi / 2 - float(tv['zenith']),
                    'r*', markersize=20, markeredgecolor='white', markeredgewidth=2,
                    label='True values', zorder=5)
            if plot_opposite:
                ax.plot((float(tv['azimuth']) + np.pi) % (2 * np.pi) - np.pi,
                        np.pi / 2 - (np.pi - float(tv['zenith'])), 'm*',
                        markersize=16, markeredgecolor='white', markeredgewidth=1.5,
                        label='Opposite true direction', zorder=5)
            # tick labels in degrees, as in plot_nll_landscape
            ax.set_xlabel('Azimuth (degrees)', fontsize=12)
            xt = ax.get_xticks()
            ax.set_xticks(xt)
            ax.set_xticklabels([f'{int(round((x + np.pi) * 180 / np.pi))}°' for x in xt])
            ax.set_ylabel('Zenith (degrees)', fontsize=12)
            yt = ax.get_yticks()
            ax.set_yticks(yt)
            ax.set_yticklabels([f'{int(round((np.pi / 2 - y) * 180 / np.pi))}°' for y in yt])
            ax.set_title(title, fontsize=14)
            ax.legend()
            ax.grid(True, alpha=0.3)
            cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.07,
                                fraction=0.046)
            if cbar_ticks is not None and len(cbar_ticks):
                cbar.set_ticks(list(cbar_ticks))
                cbar.set_ticklabels([f'{t:g}' for t in cbar_ticks])
            cbar.set_label('Negative Log-Likelihood', fontsize=11)
        else:
            fig, ax = plt.subplots(figsize=figsize)
            cf = ax.contourf(axes[1], axes[0], NLL, cmap=cmap, alpha=.7, **fill_kw)
            if lines:
                cs = ax.contour(axes[1], axes[0], NLL, levels=lines,
                                colors='white', linewidths=2, alpha=.8)
                try:
                    ax.clabel(cs, inline=True, fontsize=10, fmt='%.0f')
                except (IndexError, ValueError):
                    pass
            ax.plot(best[names[1]], best[names[0]], 'g*', markersize=20,
                    markeredgecolor='black', markeredgewidth=2,
                    label='Minimum NLL', zorder=5)
            if tv.get(names[0]) is not None and tv.get(names[1]) is not None:
                ax.plot(float(tv[names[1]]), float(tv[names[0]]), 'r*',
                        markersize=20, markeredgecolor='white', markeredgewidth=2,
                        label='True values', zorder=5)
            if names[0] == 'energy':
                ax.set_yscale('log')
            if names[1] == 'energy':
                ax.set_xscale('log')
            ax.set_xlabel(f'{names[1].capitalize()}', fontsize=12)
            ax.set_ylabel(f'{names[0].capitalize()}', fontsize=12)
            ax.set_title(title, fontsize=14)
            ax.legend()
            ax.grid(True, alpha=0.3)
            cbar = plt.colorbar(cf, ax=ax)
            if cbar_ticks is not None and len(cbar_ticks):
                cbar.set_ticks(list(cbar_ticks))
                cbar.set_ticklabels([f'{t:g}' for t in cbar_ticks])
            cbar.set_label('Negative Log-Likelihood', fontsize=11)
    plt.tight_layout(); plt.show()
    return fig


def plot_model_nll_landscape(
        model, kind, true_event, points, pmt_directions,
        hit_mask=None, counts=None, photon_times=None, photon_point_index=None,
        param_names=('zenith', 'azimuth'), param_ranges=None, n_points=25,
        n_steps=32, batch_size=262144, d_max=None, max_photons=None,
        use_mollweide=False, plot_opposite_direction_true_params=False,
        figsize=(7, 5), contour_levels=(0, 1, 4, 9), cmap='viridis',
        nll_cbar_max=None, fill_scale='auto',
        progress_every=None, verbose=True, seed=0):
    """NLL landscape for ONE of the three surrogates, scanned over event parameters.

    Unlike ``plot_nll_landscape`` this does not sample detector points: the caller
    supplies the exact set of PMTs the likelihood runs over, which is what the hit
    term needs (every PMT in the geometry contributes, the unhit ones through
    ``log(1 - pi)``).

    Parameters
    ----------
    kind : {'hit', 'ly', 'atime'}
        'hit'   -> sum_j [ y_j log pi_j + (1 - y_j) log(1 - pi_j) ] over ALL of
                   ``points``; needs ``hit_mask``. The unhit PMTs are what make the
                   landscape close: a wrong hypothesis lights up PMTs that stayed
                   dark, and every one of those costs log(1 - pi).
        'ly'    -> sum_j log p_LY(q_j | theta, x_j) over the hit PMTs; needs ``counts``.
        'atime' -> sum over photons of log p_T(t | theta, x_j); needs
                   ``photon_times`` and ``photon_point_index``.
    points, pmt_directions : (N, 3)
        For 'hit' pass the whole geometry. For 'ly'/'atime' pass only the hit PMTs.
    d_max : float or None
        'hit' only. Skip unhit PMTs further than this from the HYPOTHESIS track and
        treat their log(1 - pi) as 0. Hit PMTs are always evaluated exactly, at any
        distance -- they are what penalises a wrong hypothesis. None evaluates
        everything (exact, but ~10x slower). The neglected term is measured at the
        true event and printed.
    param_names : 1 or 2 names from {'energy','zenith','azimuth','x','y','z'}

    Returns
    -------
    dict with 'axes', 'nll', 'true', 'best', and the raw log-likelihoods.
    """
    dev, dt = model.device, model.param_dtype
    P = torch.as_tensor(np.asarray(points), device=dev, dtype=dt).reshape(-1, 3)
    D = torch.as_tensor(np.asarray(pmt_directions), device=dev, dtype=dt).reshape(-1, 3)
    N = P.shape[0]
    kind = str(kind).lower()
    if kind not in ('hit', 'ly', 'atime'):
        raise ValueError("kind must be 'hit', 'ly' or 'atime'")

    # ---- observed data, as device tensors -----------------------------------
    y = ph_idx = t_obs = cnt = None
    if kind == 'hit':
        if hit_mask is None:
            raise ValueError("kind='hit' needs hit_mask over `points`")
        y = torch.as_tensor(np.asarray(hit_mask).reshape(-1).astype(np.float64),
                            device=dev, dtype=dt)
        if y.shape[0] != N:
            raise ValueError(f"hit_mask has {y.shape[0]} entries for {N} points")
    elif kind == 'ly':
        if counts is None:
            raise ValueError("kind='ly' needs counts over `points`")
        cnt = torch.as_tensor(np.asarray(counts).reshape(-1), device=dev, dtype=dt)
    else:
        if photon_times is None or photon_point_index is None:
            raise ValueError("kind='atime' needs photon_times and photon_point_index")
        t_np = np.asarray(photon_times).reshape(-1)
        i_np = np.asarray(photon_point_index).reshape(-1).astype(np.int64)
        if max_photons is not None and len(t_np) > int(max_photons):
            k = np.random.default_rng(seed).choice(len(t_np), int(max_photons),
                                                   replace=False)
            t_np, i_np = t_np[k], i_np[k]
        t_obs = torch.as_tensor(t_np, device=dev, dtype=dt)
        ph_idx = torch.as_tensor(i_np, device=dev)

    # ---- the hypothesis -> event-parameter mapping --------------------------
    tv = dict(true_event)
    pos0 = np.asarray(tv['position'], dtype=np.float64).reshape(3)

    def _event(vals):
        e = dict(energy=float(tv['energy']), zenith=float(tv['zenith']),
                 azimuth=float(tv['azimuth']), position=pos0.copy())
        for nm, v in vals.items():
            if nm in ('x', 'y', 'z'):
                e['position']['xyz'.index(nm)] = float(v)
            else:
                e[nm] = float(v)
        return e

    # ---- arrival-time residuals are FIXED at the true event ------------------
    # t_res = t_hit - t_geom is computed ONCE, from the true parameters, and then
    # held constant while the hypothesis varies. The hypothesis therefore enters
    # only through the context c(theta, x) -- the same convention LLRnet uses via
    # rel_time. Recomputing t_geom(theta) instead makes the scan measure the bulk
    # time shift a rotation implies, which for a long lever arm swamps everything
    # else: at d_long = 2 km the residuals move ~100 ns per degree, far narrower
    # than any practical grid, so the landscape becomes unreadable. Freezing them
    # asks the question that is actually wanted -- does the conditional density
    # SHAPE prefer the true parameters?
    t_res_fixed = None
    if kind == 'atime':
        with torch.no_grad():
            vt_ = torch.as_tensor(pos0, device=dev, dtype=dt).reshape(1, 3)
            zt_ = torch.tensor(float(tv['zenith']), device=dev, dtype=dt).reshape(1)
            at_ = torch.tensor(float(tv['azimuth']), device=dev, dtype=dt).reshape(1)
            m_ = ph_idx.shape[0]
            t_res_fixed = model.time_residual(
                t_obs, P[ph_idx], vt_.expand(m_, 3),
                zeniths=zt_.expand(m_), azimuths=at_.expand(m_)).detach()
        if verbose:
            tnp = t_res_fixed.cpu().numpy()
            q = np.percentile(tnp, [1, 16, 50, 84, 99])
            print(f'fixed t_res from the true event: p1/p16/p50/p84/p99 = '
                  f'{q[0]:.1f} {q[1]:.1f} {q[2]:.1f} {q[3]:.1f} {q[4]:.1f} ns   '
                  f'frac<0 = {np.mean(tnp < 0):.3f}')

    def _loglik(e, report_far=False):
        vert = torch.as_tensor(e['position'], device=dev, dtype=dt).reshape(1, 3)
        en = torch.tensor(e['energy'], device=dev, dtype=dt).reshape(1)
        zn = torch.tensor(e['zenith'], device=dev, dtype=dt).reshape(1)
        az = torch.tensor(e['azimuth'], device=dev, dtype=dt).reshape(1)

        sel = torch.arange(N, device=dev)
        if kind == 'hit' and d_max is not None:
            # travel direction, mirroring build_context's own convention
            st, ct = math.sin(e['zenith']), math.cos(e['zenith'])
            u = np.array([st * math.cos(e['azimuth']), st * math.sin(e['azimuth']), ct])
            if getattr(model, 'track_dir_is_arrival', False):
                u = -u
            ut = torch.as_tensor(u, device=dev, dtype=dt).reshape(1, 3)
            rel = P - vert
            dl = (rel * ut).sum(1)
            dp = torch.linalg.norm(rel - dl.unsqueeze(1) * ut, dim=1)
            near = dp < float(d_max)
            sel = torch.nonzero(near | (y > 0.5), as_tuple=True)[0]

        tot = 0.0
        far = 0.0
        for s in range(0, sel.shape[0], batch_size):
            g = sel[s:s + batch_size]
            n = g.shape[0]
            c = model.build_context(P[g], vert.expand(n, 3), en.expand(n),
                                    zn.expand(n), az.expand(n),
                                    pmt_directions=D[g])
            if kind == 'hit':
                lp1, lp0 = model.log_prob_hit(c, calibrated=True)
                yy = y[g]
                tot += float((yy * lp1 + (1.0 - yy) * lp0).sum().item())
            elif kind == 'ly':
                tot += float(model.log_prob_light_yield(cnt[g], c,
                                                        n_steps=n_steps).sum().item())
        if kind == 'atime':
            # one context per PHOTON, from its parent PMT
            for s in range(0, ph_idx.shape[0], batch_size):
                g = ph_idx[s:s + batch_size]
                n = g.shape[0]
                c = model.build_context(P[g], vert.expand(n, 3), en.expand(n),
                                        zn.expand(n), az.expand(n),
                                        pmt_directions=D[g])
                tot += float(model.log_prob_time_residual(
                    t_res_fixed[s:s + batch_size], c,
                    n_steps=n_steps).sum().item())
        if report_far and kind == 'hit' and d_max is not None:
            rest = torch.nonzero(~(near | (y > 0.5)), as_tuple=True)[0]
            for s in range(0, rest.shape[0], batch_size):
                g = rest[s:s + batch_size]
                n = g.shape[0]
                c = model.build_context(P[g], vert.expand(n, 3), en.expand(n),
                                        zn.expand(n), az.expand(n),
                                        pmt_directions=D[g])
                _, lp0 = model.log_prob_hit(c, calibrated=True)
                far += float(lp0.sum().item())
        return tot, far

    # ---- scan ---------------------------------------------------------------
    names = list(param_names)
    if not 1 <= len(names) <= 2:
        raise ValueError("param_names must hold 1 or 2 entries")
    pr = dict(param_ranges or {})
    defaults = {'energy': (1e2, 1e6), 'zenith': (0.0, math.pi),
                'azimuth': (0.0, 2 * math.pi)}
    axes = []
    for nm in names:
        if nm not in pr:
            if nm in defaults:
                pr[nm] = defaults[nm]
            else:
                c0 = pos0['xyz'.index(nm)] if nm in 'xyz' else 0.0
                pr[nm] = (c0 - 500.0, c0 + 500.0)
        axes.append(_nll_axis_values(nm, pr[nm], int(n_points), tv.get(nm)))

    with torch.no_grad():
        ll_true, far_true = _loglik(_event({}), report_far=True)
        if verbose:
            extra = (f'   neglected far-PMT log(1-pi) = {far_true:+.3f} nats'
                     if (kind == 'hit' and d_max is not None) else '')
            print(f'kind={kind}  points={N:,}  logL(true) = {ll_true:.3f}{extra}')
            if kind == 'hit':
                nh = int(np.asarray(hit_mask).sum())
                print(f'  {nh:,} hit / {N - nh:,} unhit PMTs contribute')

        if len(names) == 1:
            LL = np.empty(len(axes[0]))
            for i, v in enumerate(axes[0]):
                LL[i], _ = _loglik(_event({names[0]: v}))
                if progress_every and (i + 1) % progress_every == 0:
                    print(f'  {i + 1}/{len(axes[0])}', end='\r')
        else:
            LL = np.empty((len(axes[0]), len(axes[1])))
            tot_pts = LL.size
            done = 0
            for i, a in enumerate(axes[0]):
                for j, b in enumerate(axes[1]):
                    LL[i, j], _ = _loglik(_event({names[0]: a, names[1]: b}))
                    done += 1
                    if progress_every and done % progress_every == 0:
                        print(f'  {done}/{tot_pts}', end='\r')

    # ---- what the residuals actually look like, at the truth and at the minimum --
    def _atime_report(e, label):
        """Mean log-density of the FIXED residuals under this hypothesis' context."""
        with torch.no_grad():
            vert = torch.as_tensor(e['position'], device=dev, dtype=dt).reshape(1, 3)
            zn = torch.tensor(e['zenith'], device=dev, dtype=dt).reshape(1)
            az = torch.tensor(e['azimuth'], device=dev, dtype=dt).reshape(1)
            en = torch.tensor(e['energy'], device=dev, dtype=dt).reshape(1)
            m = min(ph_idx.shape[0], 20000)
            g = ph_idx[:m]
            c = model.build_context(P[g], vert.expand(m, 3), en.expand(m),
                                    zn.expand(m), az.expand(m), pmt_directions=D[g])
            lp = model.log_prob_time_residual(t_res_fixed[:m], c, n_steps=n_steps)
        print(f'  {label:<22} mean log p per photon = {float(lp.mean()):8.4f}'
              f'   total over {m:,} photons = {float(lp.sum()):12.1f}')

    NLL = -LL
    NLL = NLL - np.nanmin(NLL)
    flat = int(np.nanargmin(NLL))
    best = ({names[0]: axes[0][flat]} if len(names) == 1 else
            {names[0]: axes[0][flat // len(axes[1])],
             names[1]: axes[1][flat % len(axes[1])]})

    if verbose and kind == 'atime':
        print('\nresiduals are held fixed; only the context varies:')
        _atime_report(_event({}), 'TRUE event')
        _atime_report(_event(best), 'located minimum')

    # ---- plot ---------------------------------------------------------------
    title = {'hit': 'hit probability', 'ly': 'light yield',
             'atime': 'arrival time'}[kind]
    if kind == 'atime':
        n_obs_label = f'{ph_idx.shape[0]:,} photons'
    elif kind == 'hit':
        n_obs_label = f'{int(np.asarray(hit_mask).sum()):,} hit PMTs'
    else:
        n_obs_label = f'{N:,} PMTs'
    _draw_nll_landscape(axes, names, NLL, tv, best, f'NLL Landscape ({title}, {n_obs_label})',
                        contour_levels, cmap, nll_cbar_max, fill_scale, use_mollweide,
                        plot_opposite_direction_true_params, figsize)

    if verbose:
        for nm in names:
            t = tv.get(nm)
            print(f'  {nm}: true {float(t):.4g}' if t is not None else f'  {nm}:',
                  f'  minimum {best[nm]:.4g}')
    return {'axes': axes, 'param_names': names, 'nll': NLL, 'loglik': LL,
            'true': tv, 'best': best, 'loglik_true': ll_true}


def plot_combined_nll_landscape(
        hit_model, ly_model, atime_model, true_event, points, pmt_directions, hit_mask,
        counts=None, photon_times=None, photon_point_index=None,
        terms=('hit', 'ly', 'atime'), param_names=('zenith', 'azimuth'),
        param_ranges=None, n_points=25, n_steps=32, n_dequant=4, batch_size=262144,
        d_max=None, max_photons=None, freeze_residuals=True, plot_terms=False,
        use_mollweide=False, plot_opposite_direction_true_params=False, figsize=(7, 5),
        contour_levels=(0, 1, 4, 9), cmap='viridis', nll_cbar_max=None,
        fill_scale='auto', progress_every=None, verbose=True, seed=0):
    """NLL landscape of the summed hit + light-yield + arrival-time likelihood.

    The same scan as plot_model_nll_landscape, with every requested term added:
        hit   : sum over ALL ``points`` of y log pi + (1 - y) log(1 - pi)
        ly    : sum over the hit PMTs of log p(q | c)
        atime : sum over photons of log p(t_res | c)
    Each model builds its own contexts, so their feature flags may differ.

    Parameters
    ----------
    points, pmt_directions : (N, 3)
        The whole geometry (the hit term needs every PMT).
    hit_mask : (N,) bool
    counts : (N,) or (n_hit,)
        Photons per PMT; either over the whole geometry or over the hit PMTs in
        np.flatnonzero(hit_mask) order.
    photon_times, photon_point_index : (n_photons,)
        Hit times and the index into ``points`` of each photon's PMT.
    terms : subset of ('hit', 'ly', 'atime')
    n_dequant : int
        Dequantisation draws for log p(q); the same draws are reused at every grid
        point, so the light-yield landscape is not noisy from point to point.
    freeze_residuals : bool
        True holds t_res = t_hit - t_geom at the true event (as plot_model_nll_landscape
        does), so only the contexts move. False recomputes t_geom per hypothesis, the
        physical likelihood, which also penalises the bulk time shift of a rotation.
    plot_terms : bool
        Also plot each term's landscape on its own.

    Returns
    -------
    dict with 'axes', 'nll' (total, minimum at 0), 'loglik' (total), 'loglik_terms',
    'true', 'best', 'loglik_true' and 'loglik_best' (per term).
    """
    terms = tuple(terms)
    bad = [t for t in terms if t not in ('hit', 'ly', 'atime')]
    if bad or not terms:
        raise ValueError(f"terms must be a non-empty subset of ('hit','ly','atime'), got {terms}")
    pts_np = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    dirs_np = np.asarray(pmt_directions, dtype=np.float64).reshape(-1, 3)
    N = pts_np.shape[0]
    y_np = np.asarray(hit_mask).reshape(-1).astype(bool)
    if y_np.shape[0] != N:
        raise ValueError(f"hit_mask has {y_np.shape[0]} entries for {N} points")
    hit_idx = np.flatnonzero(y_np)
    tv = dict(true_event)
    pos0 = np.asarray(tv['position'], dtype=np.float64).reshape(3)

    def _t(model, x):
        return torch.as_tensor(np.asarray(x), device=model.device, dtype=model.param_dtype)

    # ---- observed data, on each model's device -------------------------------
    if 'hit' in terms:
        P_h, D_h = _t(hit_model, pts_np), _t(hit_model, dirs_np)
        y_h = _t(hit_model, y_np.astype(np.float64))
    if 'ly' in terms:
        if counts is None:
            raise ValueError("terms with 'ly' need counts")
        cnt = np.asarray(counts, dtype=np.float64).reshape(-1)
        if cnt.shape[0] == N:
            cnt = cnt[hit_idx]
        elif cnt.shape[0] != hit_idx.shape[0]:
            raise ValueError(f"counts has {cnt.shape[0]} entries; expected {N} or "
                             f"{hit_idx.shape[0]} (the hit PMTs)")
        P_l, D_l, c_l = (_t(ly_model, pts_np[hit_idx]), _t(ly_model, dirs_np[hit_idx]),
                         _t(ly_model, cnt))
    if 'atime' in terms:
        if photon_times is None or photon_point_index is None:
            raise ValueError("terms with 'atime' need photon_times and photon_point_index")
        t_np = np.asarray(photon_times, dtype=np.float64).reshape(-1)
        i_np = np.asarray(photon_point_index).reshape(-1).astype(np.int64)
        if max_photons is not None and len(t_np) > int(max_photons):
            k = np.random.default_rng(seed).choice(len(t_np), int(max_photons), replace=False)
            t_np, i_np = t_np[k], i_np[k]
        P_a, D_a, t_a = (_t(atime_model, pts_np[i_np]), _t(atime_model, dirs_np[i_np]),
                         _t(atime_model, t_np))

    def _event(vals):
        e = dict(energy=float(tv['energy']), zenith=float(tv['zenith']),
                 azimuth=float(tv['azimuth']), position=pos0.copy())
        for nm, v in vals.items():
            if nm in ('x', 'y', 'z'):
                e['position']['xyz'.index(nm)] = float(v)
            else:
                e[nm] = float(v)
        return e

    def _ev_tensors(model, e, n):
        mk = lambda v: torch.tensor(float(v), device=model.device,
                                    dtype=model.param_dtype).reshape(1).expand(n)
        vert = torch.as_tensor(e['position'], device=model.device,
                               dtype=model.param_dtype).reshape(1, 3).expand(n, 3)
        return vert, mk(e['energy']), mk(e['zenith']), mk(e['azimuth'])

    def _ctx(model, P, D, e):
        vert, en, zn, az = _ev_tensors(model, e, P.shape[0])
        return model.build_context(P, vert, en, zn, az, pmt_directions=D)

    def _t_res(e, s, f):
        vert, _, zn, az = _ev_tensors(atime_model, e, f - s)
        return atime_model.time_residual(t_a[s:f], P_a[s:f], vert, zeniths=zn, azimuths=az)

    t_res_true = None
    if 'atime' in terms and freeze_residuals:
        with torch.no_grad():
            t_res_true = torch.cat([_t_res(_event({}), s, min(s + batch_size, len(t_np)))
                                    for s in range(0, len(t_np), batch_size)])

    def _loglik(e):
        """{term: log L} for one hypothesis."""
        out = {}
        if 'hit' in terms:
            sel = torch.arange(N, device=hit_model.device)
            if d_max is not None:
                st, ct = math.sin(e['zenith']), math.cos(e['zenith'])
                u = np.array([st * math.cos(e['azimuth']), st * math.sin(e['azimuth']), ct])
                if getattr(hit_model, 'track_dir_is_arrival', False):   # -> travel
                    u = -u
                ut = _t(hit_model, u).reshape(1, 3)
                rel = P_h - _t(hit_model, e['position']).reshape(1, 3)
                dl = (rel * ut).sum(1)
                dp = torch.linalg.norm(rel - dl.unsqueeze(1) * ut, dim=1)
                sel = torch.nonzero((dp < float(d_max)) | (y_h > 0.5), as_tuple=True)[0]
            tot = 0.0
            for s in range(0, sel.shape[0], batch_size):
                g = sel[s:s + batch_size]
                lp1, lp0 = hit_model.log_prob_hit(_ctx(hit_model, P_h[g], D_h[g], e),
                                                  calibrated=True)
                tot += float((y_h[g] * lp1 + (1.0 - y_h[g]) * lp0).sum())
            out['hit'] = tot
        if 'ly' in terms:
            gen = torch.Generator(device=ly_model.device).manual_seed(int(seed))
            tot = 0.0
            for s in range(0, c_l.shape[0], batch_size):
                f = min(s + batch_size, c_l.shape[0])
                tot += float(ly_model.log_prob_light_yield(
                    c_l[s:f], _ctx(ly_model, P_l[s:f], D_l[s:f], e), n_steps=n_steps,
                    n_dequant=n_dequant, generator=gen).sum())
            out['ly'] = tot
        if 'atime' in terms:
            tot = 0.0
            for s in range(0, t_a.shape[0], batch_size):
                f = min(s + batch_size, t_a.shape[0])
                tr = t_res_true[s:f] if freeze_residuals else _t_res(e, s, f)
                tot += float(atime_model.log_prob_time_residual(
                    tr, _ctx(atime_model, P_a[s:f], D_a[s:f], e), n_steps=n_steps).sum())
            out['atime'] = tot
        return out

    # ---- scan ---------------------------------------------------------------
    names = list(param_names)
    if not 1 <= len(names) <= 2:
        raise ValueError("param_names must hold 1 or 2 entries")
    pr = dict(param_ranges or {})
    defaults = {'energy': (1e2, 1e6), 'zenith': (0.0, math.pi),
                'azimuth': (0.0, 2 * math.pi)}
    axes = []
    for nm in names:
        if nm not in pr:
            if nm in defaults:
                pr[nm] = defaults[nm]
            else:
                pr[nm] = (pos0['xyz'.index(nm)] - 500.0, pos0['xyz'.index(nm)] + 500.0)
        axes.append(_nll_axis_values(nm, pr[nm], int(n_points), tv.get(nm)))

    shape = tuple(len(a) for a in axes)
    LLt = {t: np.empty(shape) for t in terms}
    with torch.no_grad():
        ll_true = _loglik(_event({}))
        if verbose:
            nh = int(y_np.sum())
            n_ph = (f', {t_a.shape[0]:,} photons' if 'atime' in terms else '')
            print(f'terms={"+".join(terms)}  {nh:,} hit / {N:,} PMTs{n_ph}'
                  f'{"" if freeze_residuals or "atime" not in terms else "  (t_res recomputed per hypothesis)"}')
        done, total_pts = 0, int(np.prod(shape))
        for idx in np.ndindex(*shape):
            ll = _loglik(_event({nm: axes[k][idx[k]] for k, nm in enumerate(names)}))
            for t in terms:
                LLt[t][idx] = ll[t]
            done += 1
            if progress_every and done % progress_every == 0:
                print(f'  {done}/{total_pts}', end='\r')

    LL = sum(LLt[t] for t in terms)
    NLL = -LL
    NLL = NLL - np.nanmin(NLL)
    flat = np.unravel_index(int(np.nanargmin(NLL)), shape)
    best = {nm: axes[k][flat[k]] for k, nm in enumerate(names)}
    ll_best = {t: float(LLt[t][flat]) for t in terms}

    if verbose:
        print('\nlog L per term   (located minimum - truth: negative = truth is better)')
        for t in terms:
            print(f'  {t:>6}: truth {ll_true[t]:14.2f}   minimum {ll_best[t]:14.2f}   '
                  f'diff {ll_best[t] - ll_true[t]:+12.2f}')
        lt, lb = sum(ll_true.values()), sum(ll_best.values())
        print(f'  {"total":>6}: truth {lt:14.2f}   minimum {lb:14.2f}   diff {lb - lt:+12.2f}')
        if lt > lb:
            print('  the truth beats every grid point: the minimum lies between nodes '
                  '(zoom the ranges or raise n_points)')

    labels = {'hit': 'hit', 'ly': 'light yield', 'atime': 'arrival time'}
    draw = lambda Z, ttl, b: _draw_nll_landscape(
        axes, names, Z, tv, b, ttl, contour_levels, cmap, nll_cbar_max, fill_scale,
        use_mollweide, plot_opposite_direction_true_params, figsize)
    draw(NLL, f'NLL Landscape ({" + ".join(labels[t] for t in terms)})', best)
    if plot_terms and len(terms) > 1:
        for t in terms:
            Zt = -LLt[t] - np.nanmin(-LLt[t])
            ft = np.unravel_index(int(np.nanargmin(Zt)), shape)
            draw(Zt, f'NLL Landscape ({labels[t]} only)',
                 {nm: axes[k][ft[k]] for k, nm in enumerate(names)})

    if verbose:
        for nm in names:
            t = tv.get(nm)
            print(f'  {nm}: true {float(t):.4g}' if t is not None else f'  {nm}:',
                  f'  minimum {best[nm]:.4g}')
    return {'axes': axes, 'param_names': names, 'nll': NLL, 'loglik': LL,
            'loglik_terms': LLt, 'true': tv, 'best': best,
            'loglik_true': ll_true, 'loglik_best': ll_best}


def _ts_prep(Xa, Xb, standardize=True, max_n=None, seed=0, paired=False):
    """Stack two sample sets, drop non-finite rows, optionally standardise/subsample.

    paired=True keeps row i of A and row i of B together: they are the same PMT,
    so filtering and subsampling must hit both or the matching is lost.
    """
    A = np.asarray(Xa, dtype=np.float64).reshape(len(Xa), -1)
    B = np.asarray(Xb, dtype=np.float64).reshape(len(Xb), -1)
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"feature mismatch: {A.shape[1]} vs {B.shape[1]}")
    rng = np.random.default_rng(seed)
    if paired:
        if len(A) != len(B):
            raise ValueError(f"paired needs equal lengths: {len(A)} vs {len(B)}")
        ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
        A, B = A[ok], B[ok]
        if max_n is not None and len(A) > max_n:
            k = rng.choice(len(A), max_n, replace=False)
            A, B = A[k], B[k]
    else:
        A = A[np.isfinite(A).all(1)]
        B = B[np.isfinite(B).all(1)]
        if max_n is not None:
            if len(A) > max_n:
                A = A[rng.choice(len(A), max_n, replace=False)]
            if len(B) > max_n:
                B = B[rng.choice(len(B), max_n, replace=False)]
    if standardize:
        pool = np.vstack([A, B])
        mu, sd = pool.mean(0), pool.std(0)
        sd[sd < 1e-12] = 1.0
        A, B = (A - mu) / sd, (B - mu) / sd
    return A, B


class _C2STNet(torch.nn.Module):
    """Plain MLP discriminator for the classifier two-sample test."""

    def __init__(self, in_dim, hidden=(256, 256, 128), dropout=0.1):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.LayerNorm(h),
                       torch.nn.GELU(), torch.nn.Dropout(dropout)]
            d = h
        layers += [torch.nn.Linear(d, 1)]
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _fit_mlp_c2st(Xtr, ytr, Xte, hidden=(256, 256, 128), dropout=0.1, lr=1e-3,
                  weight_decay=1e-4, batch_size=256, max_epochs=300, patience=25,
                  val_frac=0.2, seed=0, device=None):
    """Train the MLP discriminator on (Xtr, ytr), return its scores on Xte.

    Early stops on a slice of the TRAINING fold (never the test fold) and restores
    the best weights; without it the net memorises and loses power.
    """
    from sklearn.metrics import roc_auc_score

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)

    n = len(Xtr)
    perm = torch.randperm(n, generator=g).numpy()
    n_val = max(int(val_frac * n), 1)
    vi, ti = perm[:n_val], perm[n_val:]

    Xt = torch.as_tensor(Xtr[ti], dtype=torch.float32, device=device)
    yt = torch.as_tensor(ytr[ti], dtype=torch.float32, device=device)
    Xv = torch.as_tensor(Xtr[vi], dtype=torch.float32, device=device)
    yv = ytr[vi]

    # nugget sets torch's default dtype to float64; the discriminator does not
    # need it and float32 is ~2x faster, so pin it explicitly.
    net = _C2STNet(Xtr.shape[1], hidden, dropout).to(device=device,
                                                     dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    lossf = torch.nn.BCEWithLogitsLoss()

    best, best_state, bad = -np.inf, None, 0
    for _ in range(max_epochs):
        net.train()
        order = torch.randperm(len(Xt), generator=g).to(device)
        for s in range(0, len(Xt), batch_size):
            idx = order[s:s + batch_size]
            opt.zero_grad(set_to_none=True)
            lossf(net(Xt[idx]), yt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            sv = net(Xv).cpu().numpy()
        try:
            auc_v = roc_auc_score(yv, sv)
        except ValueError:                       # one class only in the val slice
            auc_v = 0.5
        if auc_v > best + 1e-4:
            best, bad = auc_v, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        out = net(torch.as_tensor(Xte, dtype=torch.float32,
                                  device=device)).cpu().numpy()
    return out


def c2st_auc(X_data, X_model, n_folds=5, seed=0, clf=None, standardize=True,
             max_n=None, return_proba=False, device=None, paired=True, **net_kw):
    """Classifier two-sample test as one number: the K-fold out-of-fold AUC.

    0.5 = indistinguishable. Null sigma is c2st_null_sigma(n0, n1).

    paired=True (the default) means row i of X_data and row i of X_model are the
    SAME PMT: identical context, observed value versus modelled value. That is the
    comparison you want -- it removes context sampling noise entirely, so the only
    thing left to separate the classes is p(x | c). The two rows are then folded
    TOGETHER, because splitting a matched pair across folds lets the net memorise
    one twin's label and predict it for the other, where it is the wrong label; the
    null drifts to 0.4926 (-2.6 sigma at 20k pairs) if you don't.

    paired=False for two independent sets of rows.

    Discriminator is an MLP; pass `clf` for any sklearn estimator instead, and
    hidden/dropout/lr/max_epochs/patience through to the net.
    """
    import sklearn.base
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

    A, B = _ts_prep(X_data, X_model, standardize, max_n, seed, paired=paired)
    X = np.vstack([A, B])
    y = np.concatenate([np.zeros(len(A)), np.ones(len(B))])

    oof = np.zeros(len(y))
    if paired:
        grp = np.tile(np.arange(len(A)), 2)
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True,
                                        random_state=seed)
        folds = splitter.split(X, y, groups=grp)
    else:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        folds = splitter.split(X, y)
    for k, (tr, te) in enumerate(folds):
        if clf is None:
            oof[te] = _fit_mlp_c2st(X[tr], y[tr], X[te], seed=seed + k,
                                    device=device, **net_kw)
        else:
            c = sklearn.base.clone(clf)
            c.fit(X[tr], y[tr])
            oof[te] = c.predict_proba(X[te])[:, 1]
    auc = float(roc_auc_score(y, oof))
    if return_proba:
        return auc, oof, y
    return auc


def c2st_null_sigma(n0, n1):
    """Standard error of the AUC under the null (Mann-Whitney U variance)."""
    return math.sqrt((n0 + n1 + 1.0) / (12.0 * float(n0) * float(n1)))


def mmd2(X_data, X_model, bandwidth=None, standardize=True, max_n=2000, seed=0,
         paired=True):
    """Unbiased MMD^2 with an RBF kernel (median-heuristic bandwidth), one number.

    Unbiased, so it goes negative about half the time under the null. With paired
    rows the cross term drops its diagonal too: k(x_i, y_i) shares a context and so
    runs systematically high, which would bias MMD^2 negative by O(1/n).
    Memory is O((n+m)^2), hence max_n.
    """
    A, B = _ts_prep(X_data, X_model, standardize, max_n, seed, paired=paired)
    n, m = len(A), len(B)
    Z = np.vstack([A, B])
    sq = (Z ** 2).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0)
    if bandwidth is None:                                   # median heuristic
        med = np.median(d2[np.triu_indices(len(Z), 1)])
        bandwidth = math.sqrt(max(med, 1e-12) / 2.0)
    K = np.exp(-d2 / (2.0 * bandwidth ** 2))
    Kaa, Kbb, Kab = K[:n, :n], K[n:, n:], K[:n, n:]
    cross = ((Kab.sum() - np.trace(Kab)) / (n * (m - 1.0)) if paired
             else Kab.mean())
    return float((Kaa.sum() - np.trace(Kaa)) / (n * (n - 1.0))
                 + (Kbb.sum() - np.trace(Kbb)) / (m * (m - 1.0))
                 - 2.0 * cross)


def energy_distance(X_data, X_model, standardize=True, max_n=3000, seed=0,
                    paired=True):
    """Szekely-Rizzo energy distance 2 E|X-Y| - E|X-X'| - E|Y-Y'|, one number.

    MMD with the distance kernel, so no bandwidth to choose. U-statistic form, so
    unbiased and negative about half the time under the null, like mmd2. With
    paired rows the cross term drops its diagonal for the same reason.
    """
    A, B = _ts_prep(X_data, X_model, standardize, max_n, seed, paired=paired)

    def _md(P, Q, drop_diag=False):
        sp, sq = (P ** 2).sum(1), (Q ** 2).sum(1)
        d = np.sqrt(np.maximum(sp[:, None] + sq[None, :] - 2.0 * (P @ Q.T), 0.0))
        if drop_diag:
            n, m = len(P), len(Q)
            return (d.sum() - np.trace(d)) / (n * (m - 1.0))
        return d.mean()

    return float(2.0 * _md(A, B, paired) - _md(A, A, True) - _md(B, B, True))


def two_sample_numbers(X_data, X_model, X_model2=None, label='', seed=0, n_folds=5,
                       clf=None, c2st_max_n=None, mmd_max_n=3000, paired=True,
                       verbose=True, device=None, **net_kw):
    """C2ST AUC, MMD^2 and energy distance for one batch -- numbers, no plots.

    One row is one PMT: context features plus the observable, with row i the same
    PMT in every array. See c2st_auc for why the folds are grouped.

    X_model2 is a SECOND independent draw from the model at the same contexts. It
    gives a null with exactly the structure of the real test -- the data side
    cannot supply one, since each PMT is measured only once -- so it says what "no
    difference" looks like here. Strongly recommended; cheap to produce.
    """
    kw = dict(n_folds=n_folds, seed=seed, clf=clf, max_n=c2st_max_n,
              paired=paired, device=device, **net_kw)
    out = {'auc': c2st_auc(X_data, X_model, **kw),
           'mmd2': mmd2(X_data, X_model, max_n=mmd_max_n, seed=seed, paired=paired),
           'edist': energy_distance(X_data, X_model, max_n=mmd_max_n, seed=seed,
                                    paired=paired)}
    n0 = min(len(X_data), c2st_max_n or len(X_data))
    n1 = min(len(X_model), c2st_max_n or len(X_model))
    out['auc_sigma'] = c2st_null_sigma(n0, n1)
    out['n_sigma'] = (out['auc'] - 0.5) / out['auc_sigma']
    if X_model2 is not None:
        out['auc_base'] = c2st_auc(X_model, X_model2, **kw)
        out['mmd2_base'] = mmd2(X_model, X_model2, max_n=mmd_max_n, seed=seed,
                                paired=paired)
        out['edist_base'] = energy_distance(X_model, X_model2, max_n=mmd_max_n,
                                            seed=seed, paired=paired)
    has = 'auc_base' in out
    if verbose:
        print(f"{label}")
        b = f"  (null draw {out['auc_base']:.4f})" if has else ''
        print(f"  C2ST AUC   {out['auc']:.4f}   {out['n_sigma']:+6.1f} sigma "
              f"[null 0.5 +- {out['auc_sigma']:.4f}]{b}")
        b = f"  (null draw {out['mmd2_base']:+.3e})" if has else ''
        print(f"  MMD^2      {out['mmd2']:+.4e}{b}")
        b = f"  (null draw {out['edist_base']:+.3e})" if has else ''
        print(f"  energy d.  {out['edist']:+.4e}{b}")
    return out


def classifier_two_sample_test(X_data, X_model, test_frac=0.3, seed=0,
                               max_n=20000, standardize=True, clf=None,
                               n_perm=1000):
    """C2ST: can a classifier tell the model's samples from the data's?

    Under the null (model == data) the held-out AUC is 0.5. Because the feature
    vector carries the CONTEXT alongside the observable, this tests the conditional
    p(x | c), not just the marginal -- a model can match every marginal and still be
    caught here.

    The default classifier is deliberately REGULARISED. An unconstrained booster
    reaches ~0.95 train AUC on pure noise and its test AUC then sits at chance even
    when a real difference exists (measured: a genuine 0.11-sigma shift gave test
    AUC 0.518 unregularised versus 0.544 regularised, against a Bayes limit of
    0.531). Overfitting costs power, it does not create false positives.

    The p-value permutes the TEST labels against the fitted scores, which is exact
    under the null (the scores carry no label information there) and needs no
    normal approximation.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    A, B = _ts_prep(X_data, X_model, standardize, max_n, seed)
    X = np.vstack([A, B])
    y = np.concatenate([np.zeros(len(A)), np.ones(len(B))])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_frac,
                                          random_state=seed, stratify=y)
    if clf is None:
        clf = HistGradientBoostingClassifier(
            max_iter=200, max_leaf_nodes=8, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.2, random_state=seed)
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    auc = float(roc_auc_score(yte, p))
    acc = float(((p > 0.5) == (yte > 0.5)).mean())
    try:
        tr_auc = float(roc_auc_score(ytr, clf.predict_proba(Xtr)[:, 1]))
    except Exception:
        tr_auc = float('nan')

    rng = np.random.default_rng(seed)
    null = np.array([roc_auc_score(rng.permutation(yte), p) for _ in range(n_perm)])
    pval = float((1 + (null >= auc).sum()) / (1 + n_perm))
    return {'auc': auc, 'train_auc': tr_auc, 'accuracy': acc, 'p_value': pval,
            'z': float((auc - null.mean()) / max(null.std(), 1e-300)),
            'n_test': len(yte), 'null_auc': null,
            'proba_data': p[yte == 0], 'proba_model': p[yte == 1]}


def mmd_two_sample_test(X_data, X_model, n_perm=200, seed=0, max_n=1500,
                        standardize=True, bandwidth=None):
    """Unbiased MMD^2 with an RBF kernel and a permutation p-value.

    Bandwidth defaults to the median pairwise distance of the pooled sample. The
    estimator is O(n^2) in memory, hence max_n.
    """
    A, B = _ts_prep(X_data, X_model, standardize, max_n, seed)
    n, m = len(A), len(B)
    Z = np.vstack([A, B])
    d2 = np.maximum(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1), 0.0)
    if bandwidth is None:                       # median heuristic
        iu = np.triu_indices(len(Z), 1)
        med = np.median(d2[iu])
        bandwidth = math.sqrt(max(med, 1e-12) / 2.0)
    K = np.exp(-d2 / (2.0 * bandwidth ** 2))

    def _mmd2(idx_a, idx_b):
        Kaa = K[np.ix_(idx_a, idx_a)]
        Kbb = K[np.ix_(idx_b, idx_b)]
        Kab = K[np.ix_(idx_a, idx_b)]
        na, nb = len(idx_a), len(idx_b)
        return ((Kaa.sum() - np.trace(Kaa)) / (na * (na - 1))
                + (Kbb.sum() - np.trace(Kbb)) / (nb * (nb - 1))
                - 2.0 * Kab.mean())

    ia, ib = np.arange(n), np.arange(n, n + m)
    obs = _mmd2(ia, ib)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    allidx = np.arange(n + m)
    for k in range(n_perm):
        perm = rng.permutation(allidx)
        null[k] = _mmd2(perm[:n], perm[n:])
    p = float((1 + (null >= obs).sum()) / (1 + n_perm))
    return {'mmd2': float(obs), 'null': null, 'p_value': p,
            'bandwidth': float(bandwidth), 'n': n, 'm': m,
            'z': float((obs - null.mean()) / max(null.std(), 1e-300))}


def two_sample_report(X_data, X_model, title='', feature_names=None,
                      seed=0, c2st_max_n=20000, mmd_max_n=1500, n_perm=200,
                      figsize=(11, 3.8), show=True):
    """Run the C2ST and the MMD test, print a summary and plot both diagnostics."""
    c = classifier_two_sample_test(X_data, X_model, seed=seed, max_n=c2st_max_n)
    m = mmd_two_sample_test(X_data, X_model, seed=seed, max_n=mmd_max_n,
                            n_perm=n_perm)
    print(f'{title}')
    print(f'  C2ST : AUC = {c["auc"]:.4f} (chance 0.5, train {c["train_auc"]:.4f}, '
          f'n_test {c["n_test"]:,})   z = {c["z"]:+.1f}   p = {c["p_value"]:.4f}')
    print(f'  MMD  : MMD^2 = {m["mmd2"]:.3e}   permutation p = {m["p_value"]:.4f} '
          f'({n_perm} perms)   z = {m["z"]:+.1f}   bandwidth = {m["bandwidth"]:.3f}')
    if feature_names:
        print(f'  features ({len(feature_names)}): {", ".join(feature_names)}')

    if show:
        fig, ax = plt.subplots(1, 2, figsize=figsize)
        b = np.linspace(0, 1, 41)
        ax[0].hist(c['proba_data'], bins=b, histtype='step', lw=2, density=True,
                   label='data')
        ax[0].hist(c['proba_model'], bins=b, histtype='step', lw=2, density=True,
                   label='model')
        ax[0].axvline(0.5, color='k', ls=':', lw=1)
        ax[0].set_xlabel('classifier P(sample is from the model)')
        ax[0].set_ylabel('density')
        ax[0].set_title(f'C2ST: AUC = {c["auc"]:.3f} (0.5 = indistinguishable)',
                        fontsize=10)
        ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)

        ax[1].hist(m['null'], bins=30, color='C0', alpha=.7,
                   label='permutation null')
        ax[1].axvline(m['mmd2'], color='C3', lw=2.5, label='observed')
        ax[1].set_xlabel('MMD$^2$'); ax[1].set_ylabel('permutations')
        ax[1].set_title(f'MMD: p = {m["p_value"]:.4f}', fontsize=10)
        ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
        if title:
            fig.suptitle(title, y=1.02, fontsize=11)
        plt.tight_layout(); plt.show()
    return {'c2st': c, 'mmd': m}
