import pickle

import numpy as np
import torch

import nugget
from nugget.surrogates.NuSmoothie import NuSmoothie
from nugget.losses.fisher_info_flow import FlowFisherResolutionLoss
from nugget.losses.fisher_info_flow_mc import FlowFisherMCResolutionLoss
from nugget.losses.fisher_info_om_net import resolution_from_fisher
from nugget.losses.fisher_info_string_net import StringFisherNetLoss, StringFisherTargets

DEVICE = 'cuda:2'
HIT_CKPT = './flow_models/best_mc_muon_hit_model_v1rl.pt'
LY_CKPT = './flow_models/best_mc_ly_muon_flow_model_v1rl.pt'
ATIME_CKPT = './flow_models/best_mc_atime_muon_flow_model_v1rlg.pt'

CHECKPOINT = './fisher_models/best_string_muon_fisher_net_v1mc.pt'
HISTORY = './fisher_models/string_muon_fisher_net_v1mc_training_history.pkl'

# Parameters of the Fisher matrix. Any set FlowFisherResolutionLoss can scan works;
# add 'position' for the vertex ('x', 'y', 'z', learned in units of 1000 m).
FISHER_PARAMS = ('energy', 'zenith', 'azimuth', 'position')

# 'exact': train on quadrature Fishers.  'mc': train on single-draw MC Fishers
# (unbiased, noisy, far cheaper); the net learns their expectation. Validation and
# the checks below always use exact targets.
TARGET_MODE = 'mc'

# Exact targets: all three terms, every PMT (no hit sampling), generous quadrature.
FISHER_N_QUAD = 48
FISHER_N_STEPS = 16
FISHER_CHUNK = 8192

# MC targets: one draw per PMT for the light yield and one for the arrival time.
MC_SAMPLES = 8

# Every string: the same vertical line of OMs. Here 20 OMs, 50 m apart, centred on z = 0,
# as NFoldString / DynamicString build them with points_per_string=20, custom_z_spacing=50.
# The trained net only applies to this layout (other geometries get a warning).
POINTS_PER_STRING = 20
Z_SPACING = 50.0
STRING_Z = Z_SPACING * (np.arange(POINTS_PER_STRING) - (POINTS_PER_STRING - 1) / 2.0)

N_STEPS = 2_000            # each step draws EVENTS_PER_STEP fresh events
STRINGS_PER_EVENT = 16      # 90% around the track, 10% uniform in the region
# one string target costs POINTS_PER_STRING per-OM Fishers: 4 x 16 x 20 = 1280 exact and
# 32 x 16 x 20 = 10240 MC per-OM Fishers per step, about what the OM net draws
EVENTS_PER_STEP = 4 if TARGET_MODE == 'exact' else 32

sampler = nugget.samplers.range_sampler.RangeSampler(
    device=DEVICE,
    E_min=1e2,
    E_max=1e6,
    energy_dist='log_uniform',
    injection_radius=1100,
    chunk_size=10000,
)
# For the event population of analysis_example_notebook (inelastic, muons propagated to
# within 100 m of the detector), add: inelasticity=True, muon_propagation=True,
# propagation_radius=100.0, geometry=<geom_dict>, and drop_stopped=True in placement below.

ns = NuSmoothie(device=DEVICE, domain_size=10000, hit_checkpoint=HIT_CKPT,
                ly_checkpoint=LY_CKPT, atime_checkpoint=ATIME_CKPT)
exact = FlowFisherResolutionLoss(
    hit_model=ns.hit_model, ly_model=ns.ly_model, atime_model=ns.atime_model,
    device=DEVICE, fisher_info_params=FISHER_PARAMS, mode='all',
    n_quad=FISHER_N_QUAD, n_steps=FISHER_N_STEPS, sample_hits=False)
# hit_sample_seed stays None: every call must draw fresh MC noise
mc = FlowFisherMCResolutionLoss(
    hit_model=ns.hit_model, ly_model=ns.ly_model, atime_model=ns.atime_model,
    device=DEVICE, fisher_info_params=FISHER_PARAMS, mode='all',
    n_steps=FISHER_N_STEPS, sample_hits=False,
    n_samples_ly=MC_SAMPLES, n_samples_t=MC_SAMPLES)

placement = dict(
    string_z=STRING_Z,
    strings_per_event=STRINGS_PER_EVENT,
    d_perp_range=(1.0, 400.0),      # log-uniform horizontal offset from the track [m]
    # strings in the disk they can occupy, not around the vertex: ranged vertices lie up
    # to ~10 km from the detector. The strings' z-range is its height. None: anchored at
    # the vertex instead
    region=dict(center=(0.0, 0.0), radius=1000.0),
    d_long_range=(-200.0, 1500.0),  # along the track from the vertex [m] (no region)
    uniform_frac=0.1,               # uniform in the disk (no region: in a square about the vertex)
    uniform_half_size=2000,         # that square's half-size (no region)
    drop_stopped=False,
    chunk=FISHER_CHUNK,
)
exact_targets = StringFisherTargets(exact, sampler, seed=0, **placement)
targets = (exact_targets if TARGET_MODE == 'exact'
           else StringFisherTargets(mc, sampler, seed=1, **placement))

string_loss = StringFisherNetLoss(
    device=DEVICE,
    fisher_params=FISHER_PARAMS,
    resolution_type='angular',
    string_z=STRING_Z,

    # --- context features (per (event, string) row) ---
    domain_size=20000,
    rotate_to_track=True,       # track azimuth = 0; the vertex x, y block is rotated back exactly
    add_log_distances=True,     # log10 horizontal, OM-track and OM-vertex distances
    add_dist_long=True,         # along-track position of the string's OMs closest to the track
    softmin_scale=10.0,         # [m], soft minima over the string's OMs
    ly_eps=1e-6,

    # --- network ---
    width=256,
    depth=10,
    dropout=0.0,
    net_dtype=torch.float32,

    # --- optimisation ---
    learning_rate=1e-3,
    lr_schedule='onecycle',
    warmup_frac=0.05,
    weight_decay=1e-5,

    # --- target / loss ---
    target_mode=TARGET_MODE,
    eps_floor=1e-6,             # added to F' before the Cholesky factor
    weight_tau='median',        # 'exact': dark-string down-weighting; 'mc': error floor
    geometry_grads='chunked',
    # vertex block learned along / across the track ('global': x, y, z); outputs are x, y, z either way
    vertex_frame='track' if 'position' in FISHER_PARAMS else 'global',
)

history = string_loss.fit_online(
    targets,
    n_steps=N_STEPS,
    events_per_step=EVENTS_PER_STEP,
    updates_per_step=4,         # MLP steps per fresh draw
    batch_size=4096,
    buffer_size=100_000,        # replay buffer of (event, string) rows
    warmup_events=64,           # normalisers + initial buffer (64 x 16 strings)
    n_val_events=96,            # fixed validation draw (96 x 16 strings)
    val_every=20,
    early_stopping_patience=50, # in validations
    save_every=5,               # in validations (every new best is saved anyway)
    checkpoint_path=CHECKPOINT,
    val_targets=exact_targets,  # exact validation: the true error, not error + noise
    grad_clip=None,                  # no gradient clipping (the net is stable)
)
pickle.dump(history, open(HISTORY, 'wb'))


# ---------------------------------------------------------------------------
# Check 1: per-event resolution on fresh events. Sum each event's strings (exact vs
# predicted Fisher) and compare the resolutions.
# ---------------------------------------------------------------------------
names = string_loss.fisher_params      # one per Fisher row ('position' -> x, y, z)
checks = [r for r, need in (('angular', {'zenith', 'azimuth'}), ('energy', {'energy'}),
                            ('vertex', {'x', 'y', 'z'})) if need <= set(names)]
if checks:
    P = len(names)
    test = exact_targets(128)
    zen, azi = test['zenith'], test['azimuth']
    u = torch.stack([torch.sin(zen) * torch.cos(azi), torch.sin(zen) * torch.sin(azi),
                     torch.cos(zen)], dim=1)
    with torch.no_grad():
        F_pred = string_loss.predict_fisher(test['string_xy'], test['vertex'], test['energy'], u)
    F_true_ev = test['F'].reshape(-1, STRINGS_PER_EVENT, P, P).sum(1)
    F_pred_ev = F_pred.reshape(-1, STRINGS_PER_EVENT, P, P).sum(1)
    E_ev = test['energy'].reshape(-1, STRINGS_PER_EVENT)[:, 0]
    z_ev = zen.reshape(-1, STRINGS_PER_EVENT)[:, 0]
    for rtype in checks:
        r_true = resolution_from_fisher(F_true_ev, names, E_ev, z_ev, rtype)
        r_pred = resolution_from_fisher(F_pred_ev, names, E_ev, z_ev, rtype)
        ok = torch.isfinite(r_true) & torch.isfinite(r_pred) & (r_true > 0)
        ratio = (r_pred[ok] / r_true[ok]).cpu().numpy()
        print(f'\nper-event {rtype} resolution, net / exact ({int(ok.sum())} events):')
        print(f'  p16 / p50 / p84 = {np.percentile(ratio, [16, 50, 84]).round(3)}   '
              f'mean |log ratio| = {np.mean(np.abs(np.log(ratio))):.3f}')


# ---------------------------------------------------------------------------
# Check 2: as a loss on a real string geometry, against the exact Fisher loss.
# ---------------------------------------------------------------------------
COMPARE_ON_GEOMETRY = True
if COMPARE_ON_GEOMETRY and 'zenith' in FISHER_PARAMS and 'azimuth' in FISHER_PARAMS:
    geometry = nugget.geometries.DynamicString.DynamicString(
        device=DEVICE, hex_type='hexagonal', domain_size=1200, dim=3,
        n_strings=50, points_per_string=POINTS_PER_STRING, custom_z_spacing=Z_SPACING)
    gd = geometry.initialize_points()
    evs = sampler.sample_events(20)
    r_net = string_loss(gd, signal_event_params=evs,
                        fisher_res_metric='mean')['angular_resolution_per_event']
    r_ex = exact(gd, signal_event_params=evs, fisher_res_metric='mean',
                 fisher_info_chunk_size=FISHER_CHUNK,
                 fisher_info_events_per_batch=4)['angular_resolution_per_event']
    q = (r_net / r_ex).detach().cpu().numpy()
    print(f'\ngeometry check (50 strings x {POINTS_PER_STRING} OMs, 20 events): net / exact '
          f'resolution p16 / p50 / p84 = {np.percentile(q, [16, 50, 84]).round(3)}')
