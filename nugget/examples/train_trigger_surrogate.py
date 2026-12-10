import os
import pickle

import nugget
from nugget.surrogates.FlowMatchReco import DetectorGeometry
from nugget.utils.parquet_io import split_events

GEOM = '../other/800_40_40_geom.csv'
TRAIN_PARQUET = 'big_mu_accepted.parquet'
TAG = 'v1'
os.makedirs('./trigger_models', exist_ok=True)
CHECKPOINT = f'./trigger_models/best_trigger_surrogate_{TAG}.pt'

DEVICE = "cuda:0"
EPOCHS = 300

sur = nugget.losses.trigger_surrogate.TriggerSurrogate(
    device=DEVICE,
    # energy the event context carries: 'neutrino' or 'muon' (must match the sampler's
    # 'energy' during optimisation)
    energy_type='neutrino',
    # --- OM tokens: attention within each string, then across strings ---
    d_model=64,
    om_depth=4,
    string_depth=4,
    n_heads=4,
    ffn_dim=256,
    dropout=0.0,
    length_scale=500.0,

    # --- adaLN MLP head conditioned on (log10 E, cos zenith); output log E[M] ---
    cond_dim=128,
    head_width=256,
    head_depth=4,
    mlp_ratio=2,
    head_dropout=0.0,

    # --- optimisation ---
    learning_rate=3e-4,
    weight_decay=1e-5,
    lr_schedule='warmup_cosine',
    warmup_steps=1000,
    min_lr=1e-5,
    amp=True,
)

# held-out events for validation; one geometry shared by both datasets
train_events, val_events = split_events(TRAIN_PARQUET, test_frac=0.05, seed=0)
geometry = DetectorGeometry.from_csv(GEOM)

data_kw = dict(
    geometry_csv_path=geometry,
    # per batch: this many random strings of the dense grid, different ones for each event
    # (should cover the detector sizes you optimise; peak memory grows with the upper end)
    n_strings_range=(10, 300),
    om_drop_prob=0.5,
    om_drop_range=(0.0, 0.5),
    # photon -> pulse simulation (None = thesis Table 5.3 defaults)
    pulse_params=None,
    # L1/L2/causality settings (None = TRIGGER_DEFAULTS); max_multiplicity caps M
    trigger_params=None,
    # flat in (log10 E, cos zen), so every region is learned equally well
    uniform_energy_zenith=True,
    batch_size=128,
    num_workers=8,
)

train_dataloader = sur.create_dataloader(
    TRAIN_PARQUET,
    num_events_per_epoch=200_000,
    shuffle=True,
    event_filter=train_events,
    **data_kw,
)

val_dataloader = sur.create_val_dataloader(
    TRAIN_PARQUET,
    num_events_per_epoch=20_000,
    event_filter=val_events,
    **data_kw,
)

history = sur.train_with_dataloader(
    train_dataloader=train_dataloader,
    val_dataloader=val_dataloader,
    epochs=EPOCHS,
    grad_clip=None,
    early_stopping_patience=30,
    save_every_n_epochs=5,
    checkpoint_path=CHECKPOINT,
)

pickle.dump(history, open(f'./trigger_models/trigger_surrogate_{TAG}_training_history.pkl', 'wb'))


# ---------------------------------------------------------------------------
# Post-training check: mean E[M] vs mean simulated M, all OMs, a few sizes.
# ---------------------------------------------------------------------------
eval_kw = {**data_kw, 'num_workers': 0, 'om_drop_prob': 0.0}
for n_str in (50, 150, 300, 500):
    loader = sur.create_val_dataloader(
        TRAIN_PARQUET, num_events_per_epoch=5_000, event_filter=val_events,
        **{**eval_kw, 'n_strings_range': (n_str, n_str)})
    m = sur.evaluate(loader)
    print(f"{n_str:4d} strings  mean E[M] {m['mean_pred']:.3f} (simulated {m['mean_target']:.3f})"
          f"  r2 {m['r2']:.4f}  calib {m['calib']:.4f}  nll {m['nll']:.4f}"
          f"  P(M=0) {m['frac_zero']:.3f}")
