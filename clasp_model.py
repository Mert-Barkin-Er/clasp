"""Lean CLASP v2: Fused 2-Call Numba-Accelerated Cluster-Structured Label Activation.

Both ``CLASP_v2`` and matched ``BR_AdaNorm`` execute on the exact same
Numba LLVM-compiled 2-call packed-state engine (``clasp_kernels.py``):
  - Dense streams use cluster-contiguous row-major ``V_R`` ``(L, d_psi)``.
  - Sparse streams use cluster-contiguous col-major ``V_T`` ``(d_psi, L)``.
  - Offline graph partitioning uses Numba CSR Louvain + Numba k-means++.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import math
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from clasp_components import (
    BatchEBMonitor,
    EBQuantileGateWidth,
    LazyHistogramCalibrator,
    LazySparseCooccurrence,
    SparseRMSScalerV2,
    inverted_index_aligned_bucketing,
    local_louvain_split_csr,
    positive_label_mask,
    sigmoid,
    sparse_warm_louvain_from_csr,
    validate_feature_vector,
)
from clasp_kernels import (
    AB_ADM, AB_COMM, AB_PICK, AB_POSC, ADW_CAP,
    AF_ADM, AF_ALPHA, AF_ASTEP, AF_G, AF_HLW, AF_LW, AF_MSIZE, AF_MW1, AF_MW2, AF_MWV,
    AF_PI, AF_STRN, AF_UDEB, AF_UGAT, AF_WPOS, AF_XI, AF_Z,
    AI_ADMS, AI_AGE, AI_MOBS, AI_POSS,
    DF_ABS, DF_ABT, DF_ABV, DF_EF, DF_ES, DF_WTOT, DF_WVAR,
    DI_ABN, DI_DEN, DI_FIDX, DI_NA, DI_NB, DI_PCNT, DI_TCH, DI_TCUT, DI_TP, DI_WWID,
    FL_ACT_POSW, FL_ADM_ONLY_S1, FL_CHECK_DQ, FL_COUPLED, FL_DENSE, FL_DENSE_PAIRS,
    FL_DIAG_QUAD, FL_DO_CAL, FL_DO_COOC, FL_DO_EB, FL_DO_EMA_MON, FL_DO_MISS_MON,
    FL_DO_SCALER, FL_DO_STRUCT, FL_FAST_UPD, FL_GATED, FL_MECH_A1, FL_MULTI_DORM,
    FL_TRACK_PAIRS, FL_USE_TAUG, FL_USE_TOPR,
    FP_BETA, FP_DLTDRF, FP_DLTLOC, FP_DLTMAR, FP_EPS, FP_L2, FP_LRA, FP_LRL, FP_LTAUG, FP_MONG, FP_MONG2, FP_MUSH,
    IP_BURN, IP_DRIFT, IP_FLAGS, IP_GBINS, IP_LOSS, IP_OPT, IP_RCUR, IP_SEND, IP_SSTART,
    LB_AWAK, LB_DORM, LB_YHAT,
    LF_ALPHA, LF_ASH, LF_B, LF_DOTS, LF_G, LF_GSCORE, LF_GSH, LF_NTILDE, LF_PRAW, LF_STEP, LF_THETA, LF_Z, LF_ZLIN,
    LI_INVPERM, LI_L2ORD, LI_L2SLOT, LI_PERM, LI_POS, LI_PRED, LI_RPOS,
    N_AB, N_AF, N_AI, N_DF, N_DI, N_FP, N_IP, N_LB, N_LF, N_LI, N_SF, N_SI,
    SF_CAL_G, SF_CAL_Z, SF_COOC_G, SF_COOC_W, SF_COOC_Z, SF_DENS_EMA, SF_EB_G, SF_EB_LT, SF_EB_Q,
    SF_EB_W1, SF_EB_W2, SF_EB_Z, SF_SCAL_CL, SF_SCAL_FL, SF_SCAL_G, SF_SCAL_Z,
    SI_ADM_TICK, SI_CHK_INT, SI_EB_CAP, SI_EB_KAP, SI_EB_NM, SI_EB_OBS, SI_EB_RT,
    SI_NAW, SI_NDORM, SI_NK, SI_NPOSK, SI_NPRED, SI_RHEAD, SI_RLEN, SI_TIDX,
    fm_apply_nb,
    fm_update_full_nb,
    ht_insert_pairs_nb,
    scaler_update_nb,
    single_cluster_replay_nb,
    step_learn_nb,
    step_predict_nb,
    step_update_only_nb,
    transform_and_psi_nb,
    warmup_all_kernels,
)

# Warm up cached LLVM kernels once at module import (outside timed benchmark loops)
warmup_all_kernels()


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


@dataclass(frozen=True)
class CLASPConfig:
    """Locked Lean CLASP v2 hyperparameters and ablation toggles."""

    # Partition & control
    partition_mode: str = "adaptive"  # "adaptive", "frozen", "flat"
    random_label_clusters: bool = False

    # Pillar 1: Mech A1 (Community Activator-Logit Sharing)
    use_mech_a1: bool = True
    mu_sh: float = 0.005

    # Pillar 2: Mech A2 (Self-Gated Cluster_QuadFM)
    use_mech_a2: bool = True
    fm_rank: Optional[int] = None
    use_fm_gate: bool = True
    tau_rel_fm: float = 0.03
    fm_probe_steps: int = 200
    mu_q: float = 0.02
    mu_p: float = 0.002
    diag_quad_mode: str = "auto"  # "auto", "on", "off"
    diag_quad_detect_steps: int = 50
    diag_quad_max_features: int = 256
    diag_quad_cont_threshold: float = 0.05

    # Pillar 3: Dormant Pool, Bucketing, Gating Guard, Base Learner
    use_dormant: bool = True
    b_init: float = -1.0
    bucketing_mode: str = "aligned"  # "aligned", "freq_v1", "none"
    tau_sim: float = 0.25
    buck_scan_order: str = "asc_pi"  # "asc_pi", "desc_N"
    bucket_max: int = 16
    buck_k_top: int = 16
    buck_p_max: int = 32
    use_cost_gate: bool = True
    L_gate: int = 24
    eta_on: float = 0.70
    eta_off: float = 0.80
    opt_mode: str = "adagrad_norm"  # "adagrad_norm", "adagrad", "sgd"
    lr_lbl: float = 0.14
    lr_act: float = 0.14
    l2: float = 0.001
    beta_opt: float = 0.995
    eps_opt: float = 0.25
    loss_mode: str = "bce"  # "bce", "cb_bce", "asl_lite"
    act_pos_weight: bool = True

    # Shared Feature Scaling
    scaler_decay: float = 1e-4
    scaler_floor: float = 0.01
    scaler_clip: float = 10.0

    # Co-occurrence Graph & Structural Adaptation
    lambda_co: float = 1.0 / 1000.0
    eta_A: float = 5.0
    n_c: float = 5.0
    m_max: int = 16
    louvain_resolution: float = 1.0
    n_init: int = 200
    T_init: int = 500
    T_R: int = 2000
    Q_min: float = 0.05
    delta_Q_min: float = 0.03
    delta_Q_drift: float = 0.025
    rho_keep: float = 0.75

    # Gating & Scale-Invariant EB-CDF r_t
    tau_g: float = 0.12
    burn_in: int = 50
    use_eb_rt: bool = True
    use_top_r: bool = True
    use_tau_g: bool = True
    q_quantile: float = 0.75
    coupled_scores: bool = False
    admitted_only_stage1: bool = False
    use_transfer: bool = True

    # Calibration
    cal_mode: str = "v2_flat"  # "v2_flat", "v2_hier", "none"
    lambda_cal: float = 1.0 / 500.0
    cal_period: int = 100
    beta_f: float = 0.65
    eta_hl: float = 0.02
    rho_min_cal: float = 0.90
    n_min_pos_cal: float = 10.0
    default_theta: float = 0.50

    # Two-Tier Cluster-Local Drift Recovery
    drift_mode: str = "local_f1"  # "local_f1", "global_f1", "none"
    delta_drift: float = 0.002
    delta_drift_margin: float = 0.12
    tau_loc_gap: float = 0.08
    adwin_clock: int = 32
    R_max: int = 500
    R_cap: int = 300

    # Reproducibility & Logging
    random_state: int = 42
    event_history_size: int = 100

    def __post_init__(self) -> None:
        valid = {
            "partition_mode": {"adaptive", "frozen", "flat"},
            "diag_quad_mode": {"auto", "on", "off"},
            "opt_mode": {"adagrad_norm", "adagrad", "sgd"},
            "loss_mode": {"bce", "cb_bce", "asl_lite"},
            "cal_mode": {"v2_flat", "v2_hier", "none"},
            "drift_mode": {"local_f1", "global_f1", "none"},
            "bucketing_mode": {"aligned", "freq_v1", "none"},
            "buck_scan_order": {"asc_pi", "desc_N"},
        }
        for name, choices in valid.items():
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {sorted(choices)}")
        if self.m_max < 2:
            raise ValueError("m_max must be >= 2")
        if self.event_history_size < 1:
            raise ValueError("event_history_size must be >= 1")


def flat_br_config(**overrides: Any) -> CLASPConfig:
    """Return a confounder-free unclustered BR_AdaNorm control config."""
    defaults: Dict[str, Any] = {
        "partition_mode": "flat",
        "use_mech_a1": False,
        "use_mech_a2": False,
    }
    defaults.update(overrides)
    return CLASPConfig(**defaults)


class PredictionTrace:
    """Read-only snapshot of one prequential prediction step."""

    __slots__ = (
        "sample_index",
        "partition_version",
        "partition",
        "features",
        "_s1_raw",
        "combined_scores",
        "prediction",
        "_adm_raw",
        "_ct",
    )

    def __init__(
        self,
        sample_index: int,
        partition_version: int,
        partition: Tuple[Tuple[int, ...], ...],
        features: np.ndarray,
        stage1_scores: Any,
        combined_scores: np.ndarray,
        prediction: np.ndarray,
        _adm_raw: Any = (),
        _ct: Optional[Tuple[Any, ...]] = None,
    ) -> None:
        self.sample_index = sample_index
        self.partition_version = partition_version
        self.partition = partition
        self.features = features
        self._s1_raw = stage1_scores
        self.combined_scores = combined_scores
        self.prediction = prediction
        self._adm_raw = _adm_raw
        self._ct = _ct

    @property
    def stage1_scores(self) -> np.ndarray:
        raw = self._s1_raw
        if isinstance(raw, bytes):
            return np.frombuffer(raw, dtype=np.float64).copy()
        return raw

    @property
    def _cache(self) -> Optional[Dict[str, Any]]:
        tc = self._ct
        if tc is None:
            return None
        return {
            "uninitialized": tc[0],
            "trace_seq": tc[1],
            "ungated": tc[2],
            "n_nz_phi": tc[3],
            "n_nz_psi": tc[4],
            "dq_cont": tc[5],
            "is_d_phi": tc[6],
            "is_d_psi": tc[7],
            "pi_hat": tc[8],
            "act_scored_count": tc[9],
            "admitted_labels": tc[10],
            "n_pred": tc[11],
            "unique_topr": tc[12],
            "n_awake_fm": tc[13],
            "sing_end_pred": tc[14],
        }

    @property
    def admitted_clusters(self) -> Tuple[int, ...]:
        raw = self._adm_raw
        if isinstance(raw, tuple) and len(raw) == 2:
            head = raw[0]
            if isinstance(head, bytes):
                return tuple(np.frombuffer(head, dtype=np.int64).tolist()) + raw[1]
            if isinstance(head, np.ndarray):
                return tuple(head.tolist()) + raw[1]
        return raw


class CLASP:
    """Lean CLASP v2 streaming multi-label classifier."""

    ARCHITECTURE_VERSION = "clasp_v2_lean"
    _SPARSE_RATIO = 0.35

    def __init__(
        self,
        n_labels: int,
        config: Optional[CLASPConfig | Dict[str, Any]] = None,
        **overrides: Any,
    ) -> None:
        L = int(n_labels)
        if L < 1 or L != n_labels:
            raise ValueError("n_labels must be a positive integer")
        self.L = self.n_labels = L

        if config is None:
            cfg = CLASPConfig(**overrides)
        elif isinstance(config, CLASPConfig):
            cfg = replace(config, **overrides) if overrides else config
        elif isinstance(config, dict):
            merged = dict(config)
            merged.update(overrides)
            cfg = CLASPConfig(**merged)
        else:
            raise TypeError("config must be CLASPConfig, dict, or None")

        self.config = cfg
        self.rng = np.random.default_rng(cfg.random_state)
        self.clustering_enabled = cfg.partition_mode != "flat"
        self.adaptive = cfg.partition_mode == "adaptive"
        self._can_ever_gate = (not cfg.use_cost_gate) or (L >= cfg.L_gate)
        self._T_R_periodic = max(cfg.T_R, 2 * L) if L > 512 else (2 * cfg.T_R if not self._can_ever_gate else cfg.T_R)
        self._dorm_drop_thresh = max(16, int(0.15 * L))
        self._dorm_per_lim = min(cfg.T_R, max(1000, L))
        self._n_multi = 0
        self.random_groups = bool(cfg.random_label_clusters)
        self.bucketing_mode = "none" if self.random_groups else cfg.bucketing_mode
        self.use_mech_a1 = bool(cfg.use_mech_a1 and self.clustering_enabled)
        self.use_mech_a2 = bool(cfg.use_mech_a2)
        self._opt_id = 0 if cfg.opt_mode == "adagrad_norm" else (1 if cfg.opt_mode == "sgd" else 2)
        self._loss_id = 0 if cfg.loss_mode == "bce" else (1 if cfg.loss_mode == "cb_bce" else 2)
        self._drift_id = 0 if cfg.drift_mode == "none" else (1 if cfg.drift_mode == "local_f1" else 2)
        self._logit_tau_g = math.log(max(1e-6, cfg.tau_g) / max(1e-6, 1.0 - cfg.tau_g))

        # Stream dimensions & online diag_quad detection
        self._initialized = False
        self.n_features: Optional[int] = None
        self.d_raw = 0
        self.d_psi = 0
        self.samples_seen = 0
        self._trace_seq = 0
        self.use_diag_quad = cfg.diag_quad_mode == "on"
        self._dq_decided = cfg.diag_quad_mode != "auto"
        self._dq_nz_count = 0
        self._dq_cont_count = 0
        self.scaler: Optional[SparseRMSScalerV2] = None

        # Cluster-contiguous dual layout: "R" (L, d_psi) dense / "T" (d_psi, L) sparse
        self._layout = "T"
        self._V_R: Optional[np.ndarray] = None
        self._V_T: Optional[np.ndarray] = None
        self._empty_2d = np.zeros((0, 0), dtype=np.float64)
        self._empty_f = np.empty(0, dtype=np.float64)
        self._empty_i = np.empty(0, dtype=np.int64)
        self._empty_H = np.zeros((0, 0), dtype=np.float64)
        self._arange_L = np.arange(L, dtype=np.int64)

        # Packed 2D label state with zero-copy 1D views (never rebind views!)
        self._lbl_f = np.zeros((N_LF, L), dtype=np.float64)
        self._lbl_f[LF_ALPHA] = 1.0
        self._lbl_f[LF_Z] = 1.0
        self._lbl_f[LF_B] = cfg.b_init
        self._lbl_f[LF_THETA] = cfg.default_theta
        self.alpha_v = self._lbl_f[LF_ALPHA]
        self.Z_v = self._lbl_f[LF_Z]
        self._G_v_1d = self._lbl_f[LF_G]
        self.G_v: Optional[np.ndarray] = self._G_v_1d if cfg.opt_mode == "adagrad_norm" else None
        self.b_lbl = self._lbl_f[LF_B]
        self.alpha_sh = self._lbl_f[LF_ASH]
        self.G_sh = self._lbl_f[LF_GSH]
        self._dots_buf = self._lbl_f[LF_DOTS]
        self._z_lin_buf = self._lbl_f[LF_ZLIN]
        self._p_raw_buf = self._lbl_f[LF_PRAW]
        self._g_buf = self._lbl_f[LF_GSCORE]
        self._step_buf = self._lbl_f[LF_STEP]

        self._lbl_i = np.zeros((N_LI, L), dtype=np.int64)
        self._lbl_i[LI_PERM] = self._arange_L
        self._lbl_i[LI_INVPERM] = self._arange_L
        self._lbl_i[LI_L2SLOT] = -1
        self._perm = self._lbl_i[LI_PERM]
        self.label_to_ord = self._lbl_i[LI_L2ORD]
        self._pred_buf = self._lbl_i[LI_PRED]
        self._pos_buf = self._lbl_i[LI_POS]
        self.label_to_slot = self._lbl_i[LI_L2SLOT]
        self._inv_perm = self._lbl_i[LI_INVPERM]
        self._perm_is_identity = True

        self._lbl_b = np.zeros((N_LB, L), dtype=np.int8)
        self._lbl_b[LB_DORM] = 1 if cfg.use_dormant else 0
        self.dormant_mask = self._lbl_b[LB_DORM].view(np.bool_)
        self._yh_buf = self._lbl_b[LB_YHAT]
        self._awakening_mask = self._lbl_b[LB_AWAK].view(np.bool_)
        self._n_dormant = L if cfg.use_dormant else 0

        # Shared FM trunk (Mech A2) + flat slot-indexed gate arrays
        self.fm_rank = 0
        self.fm_P_T: Optional[np.ndarray] = None
        self.fm_alpha_P = 1.0
        self.fm_Z_P = 1.0
        self.fm_G_P: Optional[np.ndarray] = None
        self.fm_Q = np.zeros((L, 0), dtype=np.float64)
        self.fm_G_Q = np.zeros((L, 0), dtype=np.float64)
        self._fm_s1 = self._fm_fraw = self._fm_fclip = self._empty_f
        self._fm_delta = np.zeros(L, dtype=np.float64)
        self._fm_Ll = np.zeros(L + 1, dtype=np.float64)
        self._fm_Lf = np.zeros(L + 1, dtype=np.float64)
        self._fm_beta = np.zeros(L + 1, dtype=np.float64)
        self._fm_steps = np.zeros(L + 1, dtype=np.int64)
        self._fm_sleep = np.zeros(L + 1, dtype=np.int64)
        self._fm_smult = np.ones(L + 1, dtype=np.int64)
        self._fm_awake_buf = np.zeros(L + 1, dtype=np.int64)
        self._fm_slots_count = 1 if L >= 2 else 0
        self._fm_next_wake = 0

        # Partition & activator state
        self._next_cid = 0
        init_cid = self._alloc_cid()
        init_members = list(range(L))
        self.cluster_members: Dict[int, List[int]] = {init_cid: init_members}
        self.cluster_arr: Dict[int, np.ndarray] = {init_cid: self._arange_L.copy()}
        self.cluster_kind: Dict[int, str] = {init_cid: "community" if L >= 2 else "singleton"}
        self.label_to_cid = np.full(L, init_cid, dtype=np.int64)
        self._ordered_cids: List[int] = [init_cid]
        self._cid_to_ord: Dict[int, int] = {init_cid: 0}
        self._single_cids: List[int] = [init_cid] if L == 1 else []
        self._single_labels_arr = np.array([0], dtype=np.int64) if L == 1 else np.empty(0, dtype=np.int64)
        self._multi_cids: List[int] = []
        self._cid_to_slot: Dict[int, int] = {}
        self._single_ord_tuple: Tuple[int, ...] = (0,) if L == 1 else ()
        self._all_ord_tuple: Tuple[int, ...] = (0,)
        self._partition_tuple: Tuple[Tuple[int, ...], ...] = (tuple(init_members),)
        self._cl_offsets = np.array([0, L], dtype=np.int64) if L >= 2 else np.zeros(1, dtype=np.int64)
        self._sing_start = 0
        self._n_active_sing = 0
        self._multi_has_dormant = False
        self._local_noop_until: Dict[int, int] = {}

        # Packed 2D activator state & admission monitor
        self._act_W_R_arr: Optional[np.ndarray] = None
        self._act_W_T_arr: Optional[np.ndarray] = None
        self._act_G_2d: Optional[np.ndarray] = None
        self._adm_mon = BatchEBMonitor(0, check_period=cfg.adwin_clock)
        self._alloc_act_state(0)
        self._stage1_buf = np.ones(1, dtype=np.float64)
        self._ones_stage1 = np.ones(1, dtype=np.float64)
        self._ones_stage1.setflags(write=False)
        self._all_warm = False

        self.has_partitioned = False
        self._init_attempted = False
        self.gating_enabled = False
        self.partition_version = 0
        self.t_last_full = 0
        self.t_last_q_snap = -100000
        self._last_part_dormant = self._n_dormant
        self._last_part_nV = 0
        self.followup_recheck_step: Optional[int] = None
        self.n_multi_obs = 0
        self.kappa_adm = 1.5
        self.score_ratio_ema = 1.0
        self._sr_warm_init = False

        # Co-occurrence (bound zero-copy into _lbl_f[LF_NTILDE] and _lbl_i[LI_RPOS]), gate width, calibration
        lambda_co_eff = cfg.lambda_co if L <= 512 else min(cfg.lambda_co, 1.0 / (2.0 * L))
        self.cooc = LazySparseCooccurrence(
            L=L, lambda_co=lambda_co_eff, eta_A=cfg.eta_A, n_c=cfg.n_c, track_pairs=self.clustering_enabled
        )
        self.cooc.N_tilde = self._lbl_f[LF_NTILDE]
        self.cooc.raw_pos_counts = self._lbl_i[LI_RPOS]
        self.eb_gate = EBQuantileGateWidth(q=cfg.q_quantile)
        self.v1_r_t = 1
        self.v1_fw = self.v1_fwf = 0.0

        self.cal: Optional[LazyHistogramCalibrator] = (
            None
            if cfg.cal_mode == "none"
            else LazyHistogramCalibrator(
                L=L, lambda_cal=cfg.lambda_cal, cal_period=cfg.cal_period, beta_f=cfg.beta_f,
                eta_hl=cfg.eta_hl, rho_min=cfg.rho_min_cal, n_min_pos=cfg.n_min_pos_cal,
                default_theta=cfg.default_theta, hierarchical=(cfg.cal_mode == "v2_hier"),
            )
        )
        if self.cal is not None:
            self.cal.thetas = self._lbl_f[LF_THETA]

        # In-kernel ADWIN bucket store & drift state (cols: 0..L-1 adwin_c, L adwin_glob, L+1 struct, L+2..2L+1 miss_c)
        self._adw_b = np.zeros((2 * L + 2, ADW_CAP, 4), dtype=np.float64)
        self._drift_f = np.zeros((N_DF, 2 * L + 2), dtype=np.float64)
        self._drift_i = np.zeros((N_DI, 2 * L + 2), dtype=np.int64)
        self.last_reset_step: Dict[int, int] = {init_cid: -100000}

        # Packed scalar parameter & state arrays for 2-call Numba dispatch
        self._base_flags = (
            (FL_USE_TAUG if cfg.use_tau_g else 0)
            | (FL_USE_TOPR if cfg.use_top_r else 0)
            | (FL_ACT_POSW if cfg.act_pos_weight else 0)
            | (FL_MECH_A1 if self.use_mech_a1 else 0)
            | (FL_COUPLED if cfg.coupled_scores else 0)
            | (FL_ADM_ONLY_S1 if cfg.admitted_only_stage1 else 0)
            | (FL_DENSE_PAIRS if self.cooc.use_dense_pairs else 0)
            | (FL_TRACK_PAIRS if self.cooc.track_pairs else 0)
        )
        self._fparams = np.array(
            [cfg.lr_act, cfg.lr_lbl, cfg.l2, cfg.beta_opt, cfg.eps_opt, cfg.mu_sh,
             self._logit_tau_g, self._adm_mon.gamma, self._adm_mon.g2, 0.002,
             cfg.delta_drift, cfg.delta_drift_margin],
            dtype=np.float64,
        )
        self._iparams = np.array(
            [self._opt_id, self._loss_id, cfg.burn_in, 1, 0, 0, self._base_flags,
             self.cal.G if self.cal is not None else 0, self._drift_id],
            dtype=np.int64,
        )
        self._state_f = np.zeros(N_SF, dtype=np.float64)
        self._state_f[SF_SCAL_Z] = 1.0
        self._state_f[SF_SCAL_G] = 2.0 ** (-cfg.scaler_decay) if cfg.scaler_decay > 0.0 else 1.0
        self._state_f[SF_SCAL_FL] = cfg.scaler_floor
        self._state_f[SF_SCAL_CL] = cfg.scaler_clip
        self._state_f[SF_CAL_Z] = 1.0
        self._state_f[SF_CAL_G] = self.cal.gamma if self.cal is not None else 1.0
        self._state_f[SF_COOC_Z] = 1.0
        self._state_f[SF_COOC_G] = self.cooc.gamma
        self._state_f[SF_COOC_W] = 0.0
        self._state_f[SF_DENS_EMA] = -1.0
        self._state_i = np.zeros(N_SI, dtype=np.int64)
        self._state_i[SI_CHK_INT] = cfg.adwin_clock
        self._state_i[SI_NK] = 1
        self._state_i[SI_NDORM] = self._n_dormant
        self._sync_eb_to_state()

        self._ring_f = np.zeros((0, 0), dtype=np.float64)
        self._ring_i = np.zeros((0, 0), dtype=np.int64)
        self._ring_cap_fi = 0
        self._ring_x_over: Dict[int, np.ndarray] = {}
        self._ring_y_over: Dict[int, np.ndarray] = {}
        self.Q_rep: Dict[int, deque] = {}
        self.global_replay_active = False
        self.U_rep = 16 * L
        self._next_adapt_t = (cfg.T_init - 1) if self.clustering_enabled else (1 << 60)

        self._scaler_f = np.zeros((3, 0), dtype=np.float64)
        self._feat_f = np.zeros((4, 0), dtype=np.float64)
        self._feat_i = np.zeros((2, 0), dtype=np.int64)
        self._xr_buf = np.empty(0, dtype=np.float64)
        self._yr_buf = np.zeros(L, dtype=np.int8)
        self._phi_buf = self._psi_buf = self._phi_nz_buf = self._psi_nz_buf = self._empty_f
        self._nz_phi_buf = self._nz_psi_buf = self._empty_i

        # Diagnostics counters
        self._partition_changes = self._structural_drifts = self._drift_events = 0
        self._local_drift_resets = self._global_drift_resets = self._drift_clusters_reset_total = 0
        self._last_drift_sample: Optional[int] = None
        self._last_replay_size = 0
        self._t_init: Optional[int] = None
        self._partitioned_steps = self._gated_steps = self._unique_topr_admissions = 0
        self._metric_samples = self._true_label_count = self._true_cluster_count = 0
        self._missed_labels = self._activation_missed_labels = self._br_missed_labels = 0
        self._activation_missed_clusters = self._false_positive_activated_clusters = 0
        self._live_activators_scored = self._live_labels_scored = 0
        self._live_activators_trained = self._live_labels_trained = 0
        self._replayed_samples = self._replayed_activators_scored = self._replayed_labels_scored = 0
        self._replayed_activator_updates = self._replayed_label_updates = 0
        self._step_times_ms: List[float] = []
        self._event_history: deque = deque(maxlen=cfg.event_history_size)
        self._adwin_history: deque = deque(maxlen=cfg.event_history_size)
        self._trigger_fire_history: deque = deque(maxlen=cfg.event_history_size)
        self._trigger_fire_counts = {k: 0 for k in ("initial", "global", "followup", "periodic", "local")}
        self._noop_recluster_counts = {k: 0 for k in ("initial", "global", "followup", "periodic", "local")}
        self._trigger_watch_start: Optional[int] = None
        self._trigger_watch_first: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # State Packing & Dual-Layout Helpers
    # ------------------------------------------------------------------
    def _alloc_act_state(self, n_m: int) -> None:
        self._act_f = np.zeros((N_AF, n_m), dtype=np.float64)
        self._act_i = np.zeros((N_AI, n_m), dtype=np.int64)
        self._act_b = np.zeros((N_AB, n_m), dtype=np.int8)
        self._act_alpha = self._act_f[AF_ALPHA]
        self._act_Z = self._act_f[AF_Z]
        self._act_G: Optional[np.ndarray] = (
            self._act_G_2d if self.config.opt_mode == "adagrad"
            else (self._act_f[AF_G] if self.config.opt_mode == "adagrad_norm" else None)
        )
        self._act_xi = self._act_f[AF_XI]
        self._act_w_pos = self._act_f[AF_WPOS]
        self._act_log_w_pos = self._act_f[AF_LW]
        self._act_half_log_w_pos = self._act_f[AF_HLW]
        self._act_pi_ema = self._act_f[AF_PI]
        self._act_adm_ema = self._act_f[AF_ADM]
        self._s_train_buf = self._act_f[AF_STRN]
        self._u_deb_buf = self._act_f[AF_UDEB]
        self._multi_sizes = self._act_f[AF_MSIZE]
        self._adm_mon.w1 = self._act_f[AF_MW1]
        self._adm_mon.w2 = self._act_f[AF_MW2]
        self._adm_mon.wv = self._act_f[AF_MWV]
        self._act_age = self._act_i[AI_AGE]
        self._adm_mon.obs = self._act_i[AI_MOBS]
        self._adm_slots_buf = self._act_i[AI_ADMS]
        self._pos_slots_buf = self._act_i[AI_POSS]
        self._act_is_comm = self._act_b[AB_COMM].view(np.bool_)
        self._adm_buf = self._act_b[AB_ADM]

    def _sync_eb_to_state(self) -> None:
        eb = self.eb_gate
        sf, si = self._state_f, self._state_i
        sf[SF_EB_Z], sf[SF_EB_W1], sf[SF_EB_W2], sf[SF_EB_G], sf[SF_EB_Q], sf[SF_EB_LT] = (
            eb.Z, eb.w1, eb.w2, eb.gamma, eb.q, eb._lt
        )
        si[SI_EB_NM], si[SI_EB_CAP], si[SI_EB_OBS], si[SI_EB_RT], si[SI_EB_KAP] = (
            eb.n_multi, eb.cap, eb._obs, eb.r_t, eb.kappa
        )

    def _sync_cooc_from_state(self) -> None:
        self.cooc.Z = float(self._state_f[SF_COOC_Z])
        self.cooc.W_tilde = float(self._state_f[SF_COOC_W])

    def _sync_state_from_cooc(self) -> None:
        self._state_f[SF_COOC_Z] = self.cooc.Z
        self._state_f[SF_COOC_W] = self.cooc.W_tilde

    def _clear_adwin_col(self, col: int) -> None:
        self._drift_i[DI_ABN, col] = self._drift_i[DI_NB, col] = self._drift_i[DI_WWID, col] = 0
        self._drift_f[DF_ABS, col] = self._drift_f[DF_ABV, col] = self._drift_f[DF_ABT, col] = 0.0
        self._drift_f[DF_WTOT, col] = self._drift_f[DF_WVAR, col] = 0.0

    @property
    def V_tilde_T(self) -> Optional[np.ndarray]:
        if not self._initialized:
            return None
        if self._layout == "T":
            assert self._V_T is not None
            return self._V_T if self._perm_is_identity else np.ascontiguousarray(self._V_T[:, self._inv_perm])
        assert self._V_R is not None
        return np.ascontiguousarray(self._V_R[self._inv_perm].T)

    @property
    def _act_W_T(self) -> Optional[np.ndarray]:
        if self._act_W_T_arr is not None:
            return self._act_W_T_arr
        return self._act_W_R_arr.T if self._act_W_R_arr is not None else None

    @property
    def partition(self) -> Tuple[Tuple[int, ...], ...]:
        return self._partition_tuple

    @property
    def partition_change_count(self) -> int:
        return self._partition_changes

    @property
    def drift_count(self) -> int:
        return self._drift_events

    @property
    def adwin_drift_count(self) -> int:
        return self._drift_events

    def watch_trigger_fires_from(self, sample_index: int) -> None:
        sample = int(sample_index)
        if sample < 1 or sample != sample_index:
            raise ValueError("sample_index must be a positive integer")
        self._trigger_watch_start = sample
        self._trigger_watch_first = None

    def _alloc_cid(self) -> int:
        cid = self._next_cid
        self._next_cid += 1
        return cid

    def _set_layout(self, target: str) -> None:
        if target == self._layout or not self._initialized:
            return
        if target == "R":
            assert self._V_T is not None
            self._V_R = np.ascontiguousarray(self._V_T.T)
            self._V_T = None
            if self._act_W_T_arr is not None:
                self._act_W_R_arr = np.ascontiguousarray(self._act_W_T_arr.T)
                self._act_W_T_arr = None
        else:
            assert self._V_R is not None
            self._V_T = np.ascontiguousarray(self._V_R.T)
            self._V_R = None
            if self._act_W_R_arr is not None:
                self._act_W_T_arr = np.ascontiguousarray(self._act_W_R_arr.T)
                self._act_W_R_arr = None
        self._layout = target

    def _ensure_initialized(self, d: int) -> None:
        if self._initialized:
            return
        cfg = self.config
        self.n_features = self.d_raw = int(d)
        if cfg.diag_quad_mode == "auto" and self.d_raw > cfg.diag_quad_max_features:
            self.use_diag_quad = False
            self._dq_decided = True
        self.d_psi = 2 * self.d_raw if self.use_diag_quad else self.d_raw
        self.scaler = SparseRMSScalerV2(d=self.d_raw, decay_rate=cfg.scaler_decay, floor=cfg.scaler_floor, clip=cfg.scaler_clip)
        self._scaler_f = np.zeros((3, self.d_raw), dtype=np.float64)
        self._scaler_f[0] = 1.0
        self.scaler.inv_rms = self._scaler_f[0]
        self.scaler.c_tilde = self._scaler_f[1]
        self.scaler.v_tilde = self._scaler_f[2]
        self._V_T = np.zeros((self.d_psi, self.L), dtype=np.float64)
        self._layout = "T"
        if cfg.opt_mode == "adagrad":
            self.G_v = np.zeros((self.d_psi, self.L), dtype=np.float64)
        self._alloc_feature_buffers()
        r_max = max(1, cfg.R_max)
        cap_y = min(self.L, 64)
        if self.d_raw <= 512:
            self._ring_cap_fi = 0
            self._ring_f = np.empty((r_max, self.d_raw), dtype=np.float64)
            self._ring_i = np.zeros((r_max, 3 + cap_y), dtype=np.int64)
        else:
            self._ring_cap_fi = 256
            self._ring_f = np.empty((r_max, 256), dtype=np.float64)
            self._ring_i = np.zeros((r_max, 3 + 256 + cap_y), dtype=np.int64)
        self._ring_x_over.clear()
        self._ring_y_over.clear()
        if self.use_mech_a2 and self.d_raw <= cfg.diag_quad_max_features:
            self._init_shared_fm_trunk()
            if self.L >= 2:
                self._init_fm_slot(0)
        self._initialized = True

    def _alloc_feature_buffers(self) -> None:
        self._xr_buf = np.zeros(self.d_raw, dtype=np.float64)
        self._feat_f = np.zeros((4, self.d_psi), dtype=np.float64)
        self._feat_i = np.zeros((2, self.d_psi), dtype=np.int64)
        self._phi_buf = self._feat_f[0, : self.d_raw]
        self._psi_buf = self._feat_f[1]
        self._phi_nz_buf = self._feat_f[2, : self.d_raw]
        self._psi_nz_buf = self._feat_f[3]
        self._nz_phi_buf = self._feat_i[0, : self.d_raw]
        self._nz_psi_buf = self._feat_i[1]

    def _init_shared_fm_trunk(self) -> None:
        cfg = self.config
        self.fm_rank = int(cfg.fm_rank) if cfg.fm_rank is not None else (8 if self.use_diag_quad else 4)
        sigma_p = min(0.15, 0.90 / math.sqrt(max(1.0, float(self.d_raw))))
        self.fm_P_T = np.random.default_rng(cfg.random_state + 7919).normal(0.0, sigma_p, size=(self.d_raw, self.fm_rank))
        self.fm_alpha_P = self.fm_Z_P = 1.0
        self.fm_G_P = (
            np.zeros((self.d_raw, self.fm_rank), dtype=np.float64) if cfg.opt_mode == "adagrad"
            else (np.zeros(self.fm_rank, dtype=np.float64) if cfg.opt_mode == "adagrad_norm" else None)
        )
        if self.fm_Q.shape[1] != self.fm_rank:
            self.fm_Q = np.zeros((self.L, self.fm_rank), dtype=np.float64)
            self.fm_G_Q = np.zeros((self.L, self.fm_rank), dtype=np.float64)
        self._fm_s1 = np.zeros(self.fm_rank, dtype=np.float64)
        self._fm_fraw = np.zeros(self.fm_rank, dtype=np.float64)
        self._fm_fclip = np.zeros(self.fm_rank, dtype=np.float64)

    def _init_fm_slot(self, sl: int) -> None:
        self._fm_Ll[sl] = self._fm_Lf[sl] = 0.0
        self._fm_beta[sl] = 1.0 if not self.config.use_fm_gate else 0.0
        self._fm_steps[sl] = self._fm_sleep[sl] = 0
        self._fm_smult[sl] = 1
        self._fm_next_wake = 0

    def _refresh_act_w_pos_cache(self) -> None:
        n_m = self._act_pi_ema.size
        if n_m == 0:
            return
        if not self.config.act_pos_weight:
            self._act_w_pos[:] = 1.0
            self._act_log_w_pos[:] = 0.0
            self._act_half_log_w_pos[:] = 0.0
            return
        pi_c = np.minimum(0.99, np.maximum(1e-4, self._act_pi_ema))
        w = np.minimum(5.0, np.maximum(1.0, (1.0 - pi_c) / pi_c))
        lw = np.log(w)
        self._act_w_pos[:] = w
        self._act_log_w_pos[:] = lw
        self._act_half_log_w_pos[:] = 0.5 * lw

    def _act_w_pos_slot(self, slot: int) -> float:
        if not self.config.act_pos_weight:
            return 1.0
        p = min(0.99, max(1e-4, float(self._act_pi_ema[slot])))
        return min(5.0, max(1.0, (1.0 - p) / p))

    def _enable_diag_quad_online(self) -> None:
        if self.use_diag_quad or not self._initialized:
            return
        prev = self._layout
        self._set_layout("T")
        assert self._V_T is not None
        self.use_diag_quad = True
        self.d_psi = 2 * self.d_raw
        self._V_T = np.ascontiguousarray(np.vstack([self._V_T, np.zeros((self.d_raw, self.L), dtype=np.float64)]))
        if self.config.opt_mode == "adagrad" and self.G_v is not None:
            self.G_v = np.ascontiguousarray(np.vstack([self.G_v, np.zeros((self.d_raw, self.L), dtype=np.float64)]))
        self._alloc_feature_buffers()
        if prev == "R":
            self._set_layout("R")
        if self.use_mech_a2 and self.config.fm_rank is None and self.fm_rank < 8 and self.d_raw <= self.config.diag_quad_max_features:
            self._init_shared_fm_trunk()
            for sl in range(self._fm_slots_count):
                self._init_fm_slot(sl)

    def _materialize_rows(self, indices: Sequence[int]) -> np.ndarray:
        idx = np.asarray(indices, dtype=np.int64)
        p_idx = self._inv_perm[idx]
        if self._layout == "R":
            assert self._V_R is not None
            return self.alpha_v[idx, None] * self._V_R[p_idx, : self.d_raw]
        assert self._V_T is not None
        return (self.alpha_v[None, idx] * self._V_T[: self.d_raw, p_idx]).T

    def _compute_softmax_transfer(
        self, members: List[int], pi_hat: np.ndarray, V_R_raw: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, float]:
        if not self.config.use_transfer or not members:
            return np.zeros(self.d_raw, dtype=np.float64), -1.0
        idx = np.asarray(members, dtype=np.int64)
        pi_c = min(0.99, max(1e-4, float(np.sum(pi_hat[idx]))))
        w_m = np.maximum(pi_hat[idx], 1e-4)
        w_m /= float(w_m.sum())
        wt = w_m * self.alpha_v[idx]
        p_idx = self._inv_perm[idx]
        if V_R_raw is not None:
            a_tr = wt @ V_R_raw[p_idx]
        elif self._layout == "R":
            assert self._V_R is not None
            a_tr = wt @ self._V_R[p_idx, : self.d_raw]
        else:
            assert self._V_T is not None
            a_tr = self._V_T[: self.d_raw, p_idx] @ wt
        w_ap = min(5.0, max(1.0, (1.0 - pi_c) / pi_c)) if self.config.act_pos_weight else 1.0
        xi_deb = max(-2.5, math.log(pi_c / (1.0 - pi_c)))
        return a_tr, xi_deb + math.log(w_ap)

    # ------------------------------------------------------------------
    # Rare Fallbacks: Coordinate AdaGrad & Partial Live During Local Replay
    # ------------------------------------------------------------------
    def _update_subset_numpy(self, idx: np.ndarray, g1: np.ndarray, n_nz_psi: int, is_dense_psi: bool) -> None:
        cfg = self.config
        lr = cfg.lr_lbl
        self.b_lbl[idx] -= lr * g1
        if n_nz_psi == 0:
            return
        psi = self._psi_buf if self.use_diag_quad else self._phi_buf
        nz = self._nz_psi_buf[:n_nz_psi] if self.use_diag_quad else self._nz_phi_buf[:n_nz_psi]
        psi_nz = self._psi_nz_buf[:n_nz_psi] if self.use_diag_quad else self._phi_nz_buf[:n_nz_psi]
        p_idx = self._inv_perm[idx]

        if cfg.opt_mode == "adagrad":
            self._set_layout("T")
            assert self._V_T is not None and self.G_v is not None
            self.alpha_v[idx] *= 1.0 - lr * cfg.l2
            self.Z_v[idx] /= cfg.beta_opt
            if float(self.Z_v[idx].max()) > 1e12:
                bi = idx[self.Z_v[idx] > 1e12]
                self.G_v[:, bi] /= self.Z_v[None, bi]
                self.Z_v[bi] = 1.0
            z_row = self.Z_v[None, idx]
            g_mat = (psi_nz[:, None] * g1) if not is_dense_psi else (psi[:, None] * g1)
            if not is_dense_psi:
                ix_g, ix_v = np.ix_(nz, idx), np.ix_(nz, p_idx)
                gn = self.G_v[ix_g] + z_row * (g_mat * g_mat)
                self.G_v[ix_g] = gn
                self._V_T[ix_v] -= (lr / (self.alpha_v[None, idx] * np.sqrt(gn / z_row + cfg.eps_opt))) * g_mat
            else:
                gn = self.G_v[:, idx] + z_row * (g_mat * g_mat)
                self.G_v[:, idx] = gn
                self._V_T[:, p_idx] -= (lr / (self.alpha_v[None, idx] * np.sqrt(gn / z_row + cfg.eps_opt))) * g_mat
            if float(self.alpha_v[idx].min()) < 1e-4:
                si = idx[self.alpha_v[idx] < 1e-4]
                self._V_T[:, self._inv_perm[si]] *= self.alpha_v[None, si]
                self.alpha_v[si] = 1.0
            return

        mean_sq = float(np.dot(psi_nz, psi_nz)) / max(1, n_nz_psi) if not is_dense_psi else float(np.dot(psi, psi)) / max(1, self.d_psi)
        al = self.alpha_v[idx] * (1.0 - lr * cfg.l2)
        self.alpha_v[idx] = al
        if cfg.opt_mode == "adagrad_norm":
            zi = self.Z_v[idx] / cfg.beta_opt
            gi = self._G_v_1d[idx]
            if float(zi.max()) > 1e12:
                big = zi > 1e12
                gi = np.where(big, gi / zi, gi)
                zi = np.where(big, 1.0, zi)
            gi = gi + zi * (g1 * g1 * mean_sq)
            self.Z_v[idx], self._G_v_1d[idx] = zi, gi
            step = (lr / (al * np.sqrt(gi / zi + cfg.eps_opt))) * g1
        else:
            step = (lr / al) * g1
        if self._layout == "R":
            assert self._V_R is not None
            self._V_R[p_idx] -= step[:, None] * psi
        else:
            assert self._V_T is not None
            if not is_dense_psi:
                self._V_T[np.ix_(nz, p_idx)] -= psi_nz[:, None] * step
            else:
                self._V_T[:, p_idx] -= psi[:, None] * step

    def _update_missed_or_new_numpy(self, idx: np.ndarray, y_t: np.ndarray, n_nz_psi: int, is_dense_psi: bool, pi_hat: np.ndarray) -> None:
        if idx.size == 0:
            return
        psi = self._psi_buf if self.use_diag_quad else self._phi_buf
        nz = self._nz_psi_buf[:n_nz_psi] if self.use_diag_quad else self._nz_phi_buf[:n_nz_psi]
        psi_nz = self._psi_nz_buf[:n_nz_psi] if self.use_diag_quad else self._phi_nz_buf[:n_nz_psi]
        p_idx = self._inv_perm[idx]
        if n_nz_psi == 0:
            dots = np.zeros(idx.size, dtype=np.float64)
        elif self._layout == "R":
            assert self._V_R is not None
            dots = self._V_R[p_idx] @ psi
        else:
            assert self._V_T is not None
            dots = (psi_nz @ self._V_T[nz][:, p_idx]) if not is_dense_psi else (psi @ self._V_T[:, p_idx])
        p_raw = sigmoid(self.alpha_v[idx] * dots + self.b_lbl[idx])
        y_sub = y_t[idx]
        if self._loss_id == 0:
            g1 = p_raw - y_sub
        elif self._loss_id == 1:
            pi_c = np.minimum(0.99, np.maximum(1e-4, pi_hat[idx]))
            w_pos = np.minimum(10.0, np.maximum(1.0, (1.0 - pi_c) / pi_c))
            g1 = np.where(y_sub == 1, w_pos * (p_raw - 1.0), p_raw)
        else:
            g1 = np.where(y_sub == 1, p_raw - 1.0, (p_raw * p_raw) * p_raw)
        self._update_subset_numpy(idx, g1, n_nz_psi, is_dense_psi)

    def _update_activators_numpy(self, slots: np.ndarray, err_a: np.ndarray, n_nz_phi: int, is_dense_phi: bool) -> None:
        cfg = self.config
        lr = cfg.lr_act
        self._act_xi[slots] -= lr * err_a
        if n_nz_phi > 0:
            self._set_layout("T")
            assert self._act_W_T_arr is not None
            phi = self._phi_buf
            nz, phi_nz = self._nz_phi_buf[:n_nz_phi], self._phi_nz_buf[:n_nz_phi]
            if cfg.opt_mode == "adagrad" and self._act_G_2d is not None:
                self._act_alpha[slots] *= 1.0 - lr * cfg.l2
                self._act_Z[slots] /= cfg.beta_opt
                if float(self._act_Z[slots].max()) > 1e12:
                    bs = slots[self._act_Z[slots] > 1e12]
                    self._act_G_2d[:, bs] /= self._act_Z[None, bs]
                    self._act_Z[bs] = 1.0
                z_row = self._act_Z[None, slots]
                g_mat = (phi_nz[:, None] * err_a) if not is_dense_phi else (phi[:, None] * err_a)
                if not is_dense_phi:
                    ix = np.ix_(nz, slots)
                    gn = self._act_G_2d[ix] + z_row * (g_mat * g_mat)
                    self._act_G_2d[ix] = gn
                    self._act_W_T_arr[ix] -= (lr / (self._act_alpha[None, slots] * np.sqrt(gn / z_row + cfg.eps_opt))) * g_mat
                else:
                    gn = self._act_G_2d[:, slots] + z_row * (g_mat * g_mat)
                    self._act_G_2d[:, slots] = gn
                    self._act_W_T_arr[:, slots] -= (lr / (self._act_alpha[None, slots] * np.sqrt(gn / z_row + cfg.eps_opt))) * g_mat
            else:
                mean_sq = float(np.dot(phi_nz, phi_nz)) / max(1, n_nz_phi) if not is_dense_phi else float(np.dot(phi, phi)) / max(1, self.d_raw)
                al = self._act_alpha[slots] * (1.0 - lr * cfg.l2)
                self._act_alpha[slots] = al
                if cfg.opt_mode == "adagrad_norm":
                    zi = self._act_Z[slots] / cfg.beta_opt
                    gi = self._act_f[AF_G, slots] + zi * (err_a * err_a * mean_sq)
                    self._act_Z[slots], self._act_f[AF_G, slots] = zi, gi
                    step = (lr / (al * np.sqrt(gi / zi + cfg.eps_opt))) * err_a
                else:
                    step = (lr / al) * err_a
                if not is_dense_phi:
                    self._act_W_T_arr[np.ix_(nz, slots)] -= phi_nz[:, None] * step
                else:
                    self._act_W_T_arr[:, slots] -= phi[:, None] * step
        self._act_age[slots] += 1

    # ------------------------------------------------------------------
    # Drift Resets, Mech A1 Folding, Gating Guard & Partition Install
    # ------------------------------------------------------------------
    def _reset_clusters(self, cids: Set[int], global_reset: bool) -> None:
        assert self.scaler is not None
        prev = self._layout
        self._set_layout("T")
        assert self._V_T is not None
        if global_reset:
            self.scaler.reset()
            self._state_f[SF_SCAL_Z] = 1.0
            self.eb_gate.reset(n_multi=len(self._multi_cids))
            self._sync_eb_to_state()
            self.v1_fw = self.v1_fwf = 0.0

        lbls = [ell for cid in cids for ell in self.cluster_members.get(cid, [])]
        if lbls:
            arr = np.asarray(lbls, dtype=np.int64)
            self._V_T[:, self._inv_perm[arr]] = 0.0
            self.alpha_v[arr] = 1.0
            self.b_lbl[arr] = self.config.b_init
            self.Z_v[arr] = 1.0
            if self.config.opt_mode == "adagrad" and self.G_v is not None:
                self.G_v[:, arr] = 0.0
            elif self.config.opt_mode == "adagrad_norm":
                self._G_v_1d[arr] = 0.0
            self.alpha_sh[arr] = self.G_sh[arr] = 0.0
            self.fm_Q[arr] = self.fm_G_Q[arr] = 0.0
            if self.cal is not None:
                if global_reset:
                    self.cal.reset_all(count_reset=True)
                    self._state_f[SF_CAL_Z] = 1.0
                else:
                    self.cal.reset_labels(lbls)
        if global_reset and self.fm_P_T is not None:
            self._init_shared_fm_trunk()
            for sl in range(self._fm_slots_count):
                if int(self._fm_sleep[sl]) > self.samples_seen:
                    self._fm_Ll[sl] = self._fm_Lf[sl] = self._fm_beta[sl] = 0.0
                else:
                    self._init_fm_slot(sl)
            if self._fm_slots_count > 0:
                self._fm_next_wake = int(self._fm_sleep[: self._fm_slots_count].min())

        for cid in cids:
            slot = self._cid_to_slot.get(cid)
            if slot is not None and self._act_W_T_arr is not None:
                self._act_W_T_arr[:, slot] = 0.0
                self._act_alpha[slot] = 1.0
                self._act_xi[slot] = -1.0
                self._act_Z[slot] = 1.0
                if self.config.opt_mode == "adagrad" and self._act_G_2d is not None:
                    self._act_G_2d[:, slot] = 0.0
                elif self.config.opt_mode == "adagrad_norm":
                    self._act_f[AF_G, slot] = 0.0
                self._act_age[slot] = 0
                self._all_warm = False
                self._adm_mon.reset_slots(np.array([slot], dtype=np.int64))
                self._clear_adwin_col(self.L + 2 + slot)
            if (not global_reset) and self.fm_P_T is not None:
                fm_sl = slot if slot is not None else (0 if (not self.has_partitioned and self._fm_slots_count == 1) else -1)
                if 0 <= fm_sl < self._fm_slots_count:
                    if int(self._fm_sleep[fm_sl]) > self.samples_seen:
                        self._fm_Ll[fm_sl] = self._fm_Lf[fm_sl] = self._fm_beta[fm_sl] = 0.0
                    else:
                        self._init_fm_slot(fm_sl)
            oi = self._cid_to_ord.get(cid)
            if oi is not None:
                self._drift_f[DF_EF, oi] = self._drift_f[DF_ES, oi] = 0.0
                self._drift_i[DI_NA, oi] = 0
                self._clear_adwin_col(oi)
        if prev == "R":
            self._set_layout("R")

    def _fold_mech_a1_all(self) -> None:
        if not self.use_mech_a1 or self._act_W_T is None or not self._initialized:
            return
        prev = self._layout
        self._set_layout("T")
        assert self._V_T is not None and self._act_W_T_arr is not None
        for slot, cid in enumerate(self._multi_cids):
            if not self._act_is_comm[slot]:
                continue
            m_arr = self.cluster_arr[cid]
            sel = m_arr[self.alpha_sh[m_arr] != 0.0]
            if sel.size == 0:
                continue
            a_eff = self._act_alpha[slot] * self._act_W_T_arr[:, slot]
            xi_deb = float(self._act_xi[slot]) - math.log(self._act_w_pos_slot(slot))
            self._V_T[: self.d_raw, self._inv_perm[sel]] += a_eff[:, None] * (self.alpha_sh[sel] / self.alpha_v[sel])
            self.b_lbl[sel] += self.alpha_sh[sel] * xi_deb
            self.alpha_sh[sel] = self.G_sh[sel] = 0.0
        if prev == "R":
            self._set_layout("R")

    def _update_gating_guard(self, pi_hat: np.ndarray, periodic_live_check: bool = False) -> None:
        cfg = self.config
        if (not self.clustering_enabled) or (not self.has_partitioned) or len(self._ordered_cids) <= 1:
            self.gating_enabled = False
            return
        if not cfg.use_cost_gate:
            self.gating_enabled = True
            return
        L_act = self.L - self._n_dormant
        if L_act < cfg.L_gate:
            if self.gating_enabled:
                self._fold_mech_a1_all()
            self.gating_enabled = False
            return
        if self.gating_enabled:
            if periodic_live_check and self._sr_warm_init and self._all_warm and self.score_ratio_ema >= cfg.eta_off:
                self._fold_mech_a1_all()
                self.gating_enabled = False
        else:
            n_m = len(self._multi_cids)
            if n_m == 0:
                return
            exp_eval = float(np.sum(self._multi_sizes * np.minimum(1.0, self.kappa_adm * self._act_pi_ema)))
            eval_ratio = (n_m + self._n_active_sing + exp_eval) / max(1, L_act)
            if eval_ratio < cfg.eta_on:
                self.gating_enabled = True
                self.score_ratio_ema = eval_ratio
                self._sr_warm_init = False

    def _install_partition(self, new_clusters: List[List[int]], new_kinds: List[str], pi_hat: np.ndarray) -> bool:
        paired = sorted(
            zip([sorted(c) for c in new_clusters], new_kinds),
            key=lambda p: (0 if len(p[0]) >= 2 else 1, p[0][0]),
        )
        new_clusters = [p[0] for p in paired]
        new_kinds = [p[1] for p in paired]

        old_sets = {cid: set(m) for cid, m in self.cluster_members.items()}
        if self.has_partitioned and len(old_sets) == len(new_clusters):
            if {frozenset(s) for s in old_sets.values()} == {frozenset(c) for c in new_clusters}:
                self._update_gating_guard(pi_hat)
                return False

        cfg = self.config
        prev_layout = self._layout
        can_gate = self._can_ever_gate
        act_W_old = self._act_W_T if can_gate else None

        # O(L) exact Jaccard overlap discovery
        old_sizes = {cid: len(m) for cid, m in self.cluster_members.items()}
        cand_pairs: List[Tuple[float, int, int]] = []
        best_overlap: Dict[int, int] = {}
        for ni, members in enumerate(new_clusters):
            counts: Dict[int, int] = {}
            for ell in members:
                ocid = int(self.label_to_cid[ell])
                counts[ocid] = counts.get(ocid, 0) + 1
            best_inter, best_ocid = 0, -1
            n_sz = len(members)
            for ocid, inter in counts.items():
                cand_pairs.append((inter / float(n_sz + old_sizes[ocid] - inter), ni, ocid))
                if inter > best_inter or (inter == best_inter and ocid < best_ocid):
                    best_inter, best_ocid = inter, ocid
            if best_ocid >= 0:
                best_overlap[ni] = best_ocid
        cand_pairs.sort(key=lambda x: (-x[0], x[1], x[2]))

        used_old: Set[int] = set()
        matched_new: Set[int] = set()
        new_to_old: Dict[int, Tuple[int, float]] = {}
        for j_val, ni, ocid in cand_pairs:
            if j_val < cfg.rho_keep:
                break
            if ni not in matched_new and ocid not in used_old:
                new_to_old[ni] = (ocid, j_val)
                matched_new.add(ni)
                used_old.add(ocid)

        # Exact Mech A1 folding for labels leaving their community (in-place on active layout)
        if self.use_mech_a1 and self.has_partitioned and self.gating_enabled and act_W_old is not None:
            kept: Set[int] = set()
            for ni, (members, kind) in enumerate(zip(new_clusters, new_kinds)):
                if kind == "community" and ni in new_to_old:
                    ocid, j_val = new_to_old[ni]
                    if self.cluster_kind.get(ocid) == "community" and j_val >= cfg.rho_keep:
                        kept.update(set(members).intersection(old_sets[ocid]))
            for slot, cid in enumerate(self._multi_cids):
                if not self._act_is_comm[slot]:
                    continue
                a_eff = self._act_alpha[slot] * act_W_old[:, slot]
                xi_deb = float(self._act_xi[slot]) - math.log(self._act_w_pos_slot(slot))
                for ell in self.cluster_members[cid]:
                    if ell not in kept and self.alpha_sh[ell] != 0.0:
                        p_old = int(self._inv_perm[ell])
                        scale = self.alpha_sh[ell] / self.alpha_v[ell]
                        if prev_layout == "R":
                            assert self._V_R is not None
                            self._V_R[p_old, : self.d_raw] += scale * a_eff
                        else:
                            assert self._V_T is not None
                            self._V_T[: self.d_raw, p_old] += scale * a_eff
                        self.b_lbl[ell] += self.alpha_sh[ell] * xi_deb
                        self.alpha_sh[ell] = self.G_sh[ell] = 0.0

        # Snapshot old per-ord, per-slot, and FM arrays before overwrite
        old_multi_count = len(self._multi_cids)
        old_slot_map = dict(self._cid_to_slot)
        old_cid_to_ord = dict(self._cid_to_ord)
        old_n_k = len(self._ordered_cids)
        old_had_part = self.has_partitioned
        old_df = self._drift_f[:, :old_n_k].copy()
        old_di = self._drift_i[:, :old_n_k].copy()
        old_adw_c = self._adw_b[:old_n_k].copy() if old_n_k > 1 else None
        old_miss_df = self._drift_f[:, self.L + 2 : self.L + 2 + old_multi_count].copy() if (can_gate and old_multi_count > 0) else None
        old_miss_di = self._drift_i[:, self.L + 2 : self.L + 2 + old_multi_count].copy() if (can_gate and old_multi_count > 0) else None
        old_adw_miss = self._adw_b[self.L + 2 : self.L + 2 + old_multi_count].copy() if (can_gate and old_multi_count > 0) else None
        self._drift_f[:, : self.L] = 0.0
        self._drift_i[:, : self.L] = 0
        self._drift_f[:, self.L + 1 :] = 0.0
        self._drift_i[:, self.L + 1 :] = 0

        old_fm_n = self._fm_slots_count
        old_fm_Ll = self._fm_Ll[:old_fm_n].copy()
        old_fm_Lf = self._fm_Lf[:old_fm_n].copy()
        old_fm_b = self._fm_beta[:old_fm_n].copy()
        old_fm_st = self._fm_steps[:old_fm_n].copy()
        old_fm_sl = self._fm_sleep[:old_fm_n].copy()
        old_fm_sm = self._fm_smult[:old_fm_n].copy()
        fm_all_inactive_sleep = 0
        fm_max_smult = 2
        if old_fm_n > 0 and float(old_fm_b.max()) <= 0.0:
            msl = int(old_fm_sl.max())
            if msl > self.samples_seen:
                fm_all_inactive_sleep = msl
                fm_max_smult = int(old_fm_sm.max())
        old_act_f = self._act_f.copy() if can_gate else None
        old_act_i = self._act_i.copy() if can_gate else None
        old_act_G_2d = self._act_G_2d if can_gate else None

        new_members: Dict[int, List[int]] = {}
        new_arrs: Dict[int, np.ndarray] = {}
        new_kind_map: Dict[int, str] = {}
        new_l2c = np.empty(self.L, dtype=np.int64)
        new_l2ord = np.empty(self.L, dtype=np.int64)
        new_l2slot = np.full(self.L, -1, dtype=np.int64)
        new_ordered_cids: List[int] = []
        new_single_cids: List[int] = []
        new_multi_cids: List[int] = []
        single_ord_list: List[int] = []
        w_cols, alpha_l, xi_l, g_cols, z_l, age_l, pi_l, adm_l, comm_l = [], [], [], [], [], [], [], [], []
        adm_copy_pairs: List[Tuple[int, int]] = []
        new_lr: Dict[int, int] = {}
        preserved_multi = 0
        V_R_raw: Optional[np.ndarray] = None
        if can_gate and cfg.use_transfer and prev_layout == "T" and self._V_T is not None:
            n_new_multi = sum(
                1 for ni, c in enumerate(new_clusters)
                if len(c) >= 2 and not (ni in new_to_old and new_to_old[ni][1] == 1.0 and new_to_old[ni][0] in old_slot_map)
            )
            if n_new_multi > 16:
                V_R_raw = np.ascontiguousarray(self._V_T[: self.d_raw, :].T)

        for ni, (members, kind) in enumerate(zip(new_clusters, new_kinds)):
            is_multi = len(members) >= 2
            cid, j_val = new_to_old[ni] if ni in new_to_old else (self._alloc_cid(), 0.0)
            m_arr = np.asarray(members, dtype=np.int64)
            ord_idx = len(new_ordered_cids)
            new_ordered_cids.append(cid)
            new_members[cid], new_arrs[cid], new_kind_map[cid] = members, m_arr, (kind if is_multi else "singleton")
            new_l2c[m_arr] = cid
            new_l2ord[m_arr] = ord_idx

            if cfg.drift_mode == "local_f1":
                if j_val >= cfg.rho_keep and cid in old_cid_to_ord and old_adw_c is not None:
                    old_oi = old_cid_to_ord[cid]
                    self._drift_f[:, ord_idx] = old_df[:, old_oi]
                    self._drift_i[:, ord_idx] = old_di[:, old_oi]
                    nb_old = int(old_di[DI_NB, old_oi])
                    if nb_old > 0:
                        self._adw_b[ord_idx, :nb_old] = old_adw_c[old_oi, :nb_old]
                    new_lr[cid] = self.last_reset_step.get(cid, -100000)
                else:
                    new_lr[cid] = -100000

            if not is_multi:
                new_single_cids.append(cid)
                single_ord_list.append(ord_idx)
                continue

            slot_new = len(new_multi_cids)
            new_multi_cids.append(cid)
            new_l2slot[m_arr] = slot_new
            comm_l.append(kind == "community")

            if self.fm_P_T is not None:
                src_cid = cid if (j_val >= cfg.rho_keep and cid in old_slot_map) else best_overlap.get(ni, -1)
                src_fm_sl = old_slot_map.get(src_cid, 0 if (not old_had_part and old_fm_n == 1) else -1)
                if 0 <= src_fm_sl < old_fm_n:
                    self._fm_Ll[slot_new], self._fm_Lf[slot_new], self._fm_beta[slot_new] = (
                        old_fm_Ll[src_fm_sl], old_fm_Lf[src_fm_sl], old_fm_b[src_fm_sl]
                    )
                    self._fm_steps[slot_new], self._fm_sleep[slot_new], self._fm_smult[slot_new] = (
                        old_fm_st[src_fm_sl], old_fm_sl[src_fm_sl], old_fm_sm[src_fm_sl]
                    )
                    old_m = old_sets.get(src_cid, set())
                    for ell in members:
                        if ell not in old_m:
                            self.fm_Q[ell] = self.fm_G_Q[ell] = 0.0
                else:
                    self._fm_Ll[slot_new] = self._fm_Lf[slot_new] = 0.0
                    self._fm_beta[slot_new] = 1.0 if not cfg.use_fm_gate else 0.0
                    if fm_all_inactive_sleep > self.samples_seen:
                        self._fm_steps[slot_new], self._fm_sleep[slot_new], self._fm_smult[slot_new] = (
                            cfg.fm_probe_steps, fm_all_inactive_sleep, fm_max_smult
                        )
                    else:
                        self._fm_steps[slot_new] = self._fm_sleep[slot_new] = 0
                        self._fm_smult[slot_new] = 1
                    self.fm_Q[m_arr] = self.fm_G_Q[m_arr] = 0.0

            if not can_gate:
                continue

            old_slot = old_slot_map.get(cid)
            if j_val >= cfg.rho_keep and old_slot is not None and act_W_old is not None:
                assert old_act_f is not None and old_act_i is not None and old_miss_df is not None and old_miss_di is not None and old_adw_miss is not None
                preserved_multi += 1
                if j_val == 1.0:
                    w_cols.append(act_W_old[:, old_slot].copy())
                    alpha_l.append(float(old_act_f[AF_ALPHA, old_slot]))
                    xi_l.append(float(old_act_f[AF_XI, old_slot]))
                    age_l.append(int(old_act_i[AI_AGE, old_slot]))
                else:
                    a_tr, xi_tr = self._compute_softmax_transfer(members, pi_hat, V_R_raw)
                    w_cols.append(j_val * (old_act_f[AF_ALPHA, old_slot] * act_W_old[:, old_slot]) + (1.0 - j_val) * a_tr)
                    alpha_l.append(1.0)
                    xi_l.append(j_val * float(old_act_f[AF_XI, old_slot]) + (1.0 - j_val) * xi_tr)
                    age_l.append(int(math.floor(j_val * cfg.burn_in)))
                if cfg.opt_mode == "adagrad" and old_act_G_2d is not None:
                    g_cols.append(old_act_G_2d[:, old_slot].copy())
                elif cfg.opt_mode == "adagrad_norm":
                    g_cols.append(float(old_act_f[AF_G, old_slot]))
                z_l.append(float(old_act_f[AF_Z, old_slot]))
                pi_l.append(float(old_act_f[AF_PI, old_slot]))
                adm_l.append(float(old_act_f[AF_ADM, old_slot]))
                adm_copy_pairs.append((slot_new, old_slot))
                self._drift_f[:, self.L + 2 + slot_new] = old_miss_df[:, old_slot]
                self._drift_i[:, self.L + 2 + slot_new] = old_miss_di[:, old_slot]
                nb_m = int(old_miss_di[DI_NB, old_slot])
                if nb_m > 0:
                    self._adw_b[self.L + 2 + slot_new, :nb_m] = old_adw_miss[old_slot, :nb_m]
            else:
                a_tr, xi_tr = self._compute_softmax_transfer(members, pi_hat, V_R_raw)
                w_cols.append(a_tr)
                alpha_l.append(1.0)
                xi_l.append(xi_tr)
                if cfg.opt_mode == "adagrad":
                    g_cols.append(np.zeros(self.d_raw, dtype=np.float64))
                elif cfg.opt_mode == "adagrad_norm":
                    g_cols.append(0.0)
                z_l.append(1.0)
                age_l.append(0)
                pi_est = min(1.0, float(np.sum(pi_hat[m_arr])))
                pi_l.append(pi_est)
                adm_l.append(min(1.0, self.kappa_adm * pi_est))

        # Refine initial cluster firing rates pi_l for newly formed clusters from circular ring (exact union rate)
        rlen_now = int(self._state_i[SI_RLEN])
        if can_gate and len(new_multi_cids) > 0 and rlen_now >= 20:
            n_m_tmp = len(new_multi_cids)
            pres_set = {dst_s for dst_s, _ in adm_copy_pairs}
            if len(pres_set) < n_m_tmp:
                n_rec = min(200, rlen_now)
                rcap = self._ring_i.shape[0]
                rhead = int(self._state_i[SI_RHEAD])
                y_off = 3 + self._ring_cap_fi
                hits = [0] * n_m_tmp
                seen = [-1] * n_m_tmp
                l2s_list = new_l2slot.tolist()
                ring_i = self._ring_i
                for ri in range(n_rec):
                    slot = (rhead - n_rec + ri) % rcap
                    yc = int(ring_i[slot, 2])
                    if yc > 0:
                        for j in range(yc):
                            sl = l2s_list[int(ring_i[slot, y_off + j])]
                            if sl >= 0 and seen[sl] != ri:
                                seen[sl] = ri
                                hits[sl] += 1
                    elif yc < 0:
                        for ell in self._ring_y_over[slot].tolist():
                            sl = l2s_list[ell]
                            if sl >= 0 and seen[sl] != ri:
                                seen[sl] = ri
                                hits[sl] += 1
                inv_rec = 1.0 / float(n_rec)
                for s_idx in range(n_m_tmp):
                    if s_idx not in pres_set:
                        emp_pi = hits[s_idx] * inv_rec
                        if emp_pi < pi_l[s_idx]:
                            pi_l[s_idx] = emp_pi
                            adm_l[s_idx] = min(1.0, self.kappa_adm * emp_pi)

        self.cluster_members, self.cluster_arr, self.cluster_kind = new_members, new_arrs, new_kind_map
        self.label_to_cid = new_l2c
        self.label_to_slot[:] = new_l2slot
        self.label_to_ord[:] = new_l2ord
        self._ordered_cids, self._single_cids = new_ordered_cids, new_single_cids
        self._cid_to_ord = {cid: oi for oi, cid in enumerate(new_ordered_cids)}
        self._single_labels_arr = np.asarray([new_members[c][0] for c in new_single_cids], dtype=np.int64)
        self._multi_cids = new_multi_cids
        self._n_multi = len(new_multi_cids)
        self._cid_to_slot = {cid: s for s, cid in enumerate(new_multi_cids)}
        self._single_ord_tuple = tuple(single_ord_list)
        self._all_ord_tuple = tuple(range(len(new_ordered_cids)))
        self._partition_tuple = tuple(tuple(new_members[c]) for c in new_ordered_cids)
        self._state_i[SI_NK] = len(new_ordered_cids)

        # Build cluster-contiguous permutation: [multi..., active_singletons..., dormant_singletons...]
        n_m = len(new_multi_cids)
        cl_off = np.zeros(n_m + 1, dtype=np.int64)
        perm_parts = []
        off = 0
        for s, c in enumerate(new_multi_cids):
            arr = new_arrs[c]
            perm_parts.append(arr)
            off += arr.size
            cl_off[s + 1] = off
        self._cl_offsets = cl_off
        self._sing_start = off
        self._iparams[IP_SSTART] = off
        if self._single_labels_arr.size > 0:
            if self._n_dormant > 0:
                s_act = self._single_labels_arr[~self.dormant_mask[self._single_labels_arr]]
                s_dorm = self._single_labels_arr[self.dormant_mask[self._single_labels_arr]]
                if s_act.size > 0:
                    perm_parts.append(s_act)
                if s_dorm.size > 0:
                    perm_parts.append(s_dorm)
                self._n_active_sing = int(s_act.size)
            else:
                perm_parts.append(self._single_labels_arr)
                self._n_active_sing = int(self._single_labels_arr.size)
        else:
            self._n_active_sing = 0
        new_perm = np.concatenate(perm_parts) if perm_parts else self._arange_L
        if not np.array_equal(new_perm, self._perm):
            old_pos = self._inv_perm[new_perm]
            if prev_layout == "R":
                assert self._V_R is not None
                self._V_R = np.ascontiguousarray(self._V_R[old_pos])
            else:
                assert self._V_T is not None
                self._V_T = np.ascontiguousarray(self._V_T[:, old_pos])
            self._perm[:] = new_perm
            self._inv_perm[self._perm] = self._arange_L
            self._perm_is_identity = bool(np.array_equal(self._perm, self._arange_L))
        self._multi_has_dormant = bool(self._n_dormant > 0 and any(self.dormant_mask[new_arrs[c]].any() for c in new_multi_cids))
        self._local_noop_until = {c: u for c, u in self._local_noop_until.items() if c in new_members}

        self._stage1_buf = np.ones(len(new_ordered_cids), dtype=np.float64)
        self._ones_stage1 = np.ones(len(new_ordered_cids), dtype=np.float64)
        self._ones_stage1.setflags(write=False)
        if can_gate:
            self._adm_mon = BatchEBMonitor(n_m, check_period=cfg.adwin_clock)
            self._state_i[SI_ADM_TICK] = 0
            self._act_G_2d = np.ascontiguousarray(np.column_stack(g_cols), dtype=np.float64) if (cfg.opt_mode == "adagrad" and n_m > 0) else None
            self._alloc_act_state(n_m)
            self._fparams[FP_DLTLOC] = 0.002 / max(1, n_m)
            if n_m > 0:
                assert old_act_f is not None and old_act_i is not None
                W_act_T = np.ascontiguousarray(np.column_stack(w_cols), dtype=np.float64)
                if prev_layout == "R":
                    self._act_W_R_arr, self._act_W_T_arr = np.ascontiguousarray(W_act_T.T), None
                else:
                    self._act_W_T_arr, self._act_W_R_arr = W_act_T, None
                self._act_alpha[:] = alpha_l
                self._act_xi[:] = xi_l
                if cfg.opt_mode == "adagrad_norm":
                    self._act_f[AF_G, :] = g_cols
                self._act_Z[:] = z_l
                self._act_age[:] = age_l
                self._act_pi_ema[:] = pi_l
                self._act_adm_ema[:] = adm_l
                self._act_is_comm[:] = comm_l
                self._multi_sizes[:] = [len(new_members[c]) for c in new_multi_cids]
                for dst_s, src_s in adm_copy_pairs:
                    self._act_f[AF_MW1, dst_s] = old_act_f[AF_MW1, src_s]
                    self._act_f[AF_MW2, dst_s] = old_act_f[AF_MW2, src_s]
                    self._act_f[AF_MWV, dst_s] = old_act_f[AF_MWV, src_s]
                    self._act_i[AI_MOBS, dst_s] = old_act_i[AI_MOBS, src_s]
            else:
                self._act_W_T_arr = np.zeros((self.d_raw, 0), dtype=np.float64)
                self._act_W_R_arr = None
            self._all_warm = n_m > 0 and bool((self._act_age >= cfg.burn_in).all())
            self._refresh_act_w_pos_cache()
        else:
            self._act_W_T_arr = None
            self._act_W_R_arr = None
            self._act_G_2d = None
            self._all_warm = False

        self._fm_slots_count = n_m
        self._fm_next_wake = int(self._fm_sleep[:n_m].min()) if (self.fm_P_T is not None and n_m > 0) else 0

        if cfg.drift_mode == "local_f1":
            self.last_reset_step = new_lr

        self.has_partitioned = len(self._ordered_cids) > 1
        self.partition_version += 1
        self._partition_changes += 1
        self._clear_adwin_col(self.L + 1)
        if can_gate and not (n_m == old_multi_count and old_multi_count > 0 and preserved_multi >= 0.80 * old_multi_count):
            self.eb_gate.reset(n_multi=n_m, keep_r=int(self._state_i[SI_EB_RT]) if int(self._state_i[SI_EB_RT]) > 0 else None)
            self._sync_eb_to_state()
            self.v1_r_t = min(n_m, max(1, self.v1_r_t)) if n_m > 0 else 0
            self.v1_fw = self.v1_fwf = 0.0
        self._update_gating_guard(pi_hat)
        self._refresh_next_adapt_t()
        return True

    def _bucket_singletons(
        self, singletons: List[int], N_t: np.ndarray, pi_hat: np.ndarray
    ) -> Tuple[List[List[int]], List[str]]:
        cfg = self.config
        if (not self._can_ever_gate) or self.bucketing_mode == "none" or len(singletons) < 2:
            return [[ell] for ell in sorted(singletons)], ["singleton"] * len(singletons)
        if self.bucketing_mode == "aligned":
            W_sub = self._materialize_rows(singletons)
            row_map = {ell: i for i, ell in enumerate(singletons)}
            out = inverted_index_aligned_bucketing(
                singletons=singletons, N_t=N_t, pi_hat=pi_hat, W_eff=W_sub, kappa_adm=self.kappa_adm,
                m_buck=cfg.bucket_max, tau_sim=cfg.tau_sim, scan_order=cfg.buck_scan_order,
                k_top=cfg.buck_k_top, p_max=cfg.buck_p_max, label_row_map=row_map,
            )
            multi_b = [c for c in out if len(c) >= 2]
            rem_s = [c[0] for c in out if len(c) == 1]
            rare_s = [e for e in rem_s if pi_hat[e] <= 0.015]
            if len(rare_s) >= 8 and self.L >= cfg.L_gate:
                rare_set = set(rare_s)
                keep_s = [[e] for e in rem_s if e not in rare_set]
                rare_s.sort(key=lambda e: (float(pi_hat[e]), e))
                cur: List[int] = []
                cur_pi = 0.0
                for e in rare_s:
                    pe = float(pi_hat[e])
                    if cur and (len(cur) >= cfg.bucket_max or self.kappa_adm * (cur_pi + pe) >= 0.20):
                        multi_b.append(sorted(cur))
                        cur, cur_pi = [e], pe
                    else:
                        cur.append(e)
                        cur_pi += pe
                if cur:
                    (multi_b if len(cur) >= 2 else keep_s).append(sorted(cur))
                out = sorted(multi_b + keep_s, key=lambda c: c[0])
            return out, ["bucket" if len(c) >= 2 else "singleton" for c in out]
        s_sorted = sorted(singletons, key=lambda e: (float(pi_hat[e]), e))
        buckets, cur_B, cur_Pi = [], [s_sorted[0]], float(pi_hat[s_sorted[0]])
        for ell in s_sorted[1:]:
            p_l = float(pi_hat[ell])
            can_add = len(cur_B) < cfg.bucket_max and ((2.0 * (cur_Pi + p_l) < 1.0) if len(cur_B) == 1 else ((cur_Pi + (len(cur_B) + 1) * p_l) < 1.0))
            if can_add:
                cur_B.append(ell)
                cur_Pi += p_l
            else:
                buckets.append(sorted(cur_B))
                cur_B, cur_Pi = [ell], p_l
        if cur_B:
            buckets.append(sorted(cur_B))
        return buckets, ["bucket" if len(c) >= 2 else "singleton" for c in buckets]

    # ------------------------------------------------------------------
    # Compact Circular Replay Ring Readers & O(1) Adapt Scheduler
    # ------------------------------------------------------------------
    def _refresh_next_adapt_t(self) -> None:
        if not self.clustering_enabled:
            self._next_adapt_t = 1 << 60
            return
        cfg = self.config
        if not self.has_partitioned:
            if not self._init_attempted:
                self._next_adapt_t = self.samples_seen if self.n_multi_obs >= cfg.n_init else (cfg.T_init - 1)
            else:
                self._next_adapt_t = (self.t_last_full + cfg.T_R) if self.adaptive else (1 << 60)
            return
        if not self.adaptive:
            self._next_adapt_t = 1 << 60
            return
        per_lim = (
            self._dorm_per_lim
            if (self._last_part_dormant - self._n_dormant) >= self._dorm_drop_thresh
            else self._T_R_periodic
        )
        nxt = self.t_last_full + per_lim
        if self.followup_recheck_step is not None and self.followup_recheck_step < nxt:
            nxt = self.followup_recheck_step
        self._next_adapt_t = nxt

    def _ring_pack_slot(self, slot: int) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray, int]:
        ring_i = self._ring_i
        t_step = int(ring_i[slot, 0])
        fc = int(ring_i[slot, 1])
        yc = int(ring_i[slot, 2])
        y_off = 3 + self._ring_cap_fi
        pos_c = self._ring_y_over[slot].copy() if yc < 0 else ring_i[slot, y_off : y_off + yc].copy()
        if fc == -2:
            return None, self._ring_f[slot].copy(), pos_c, t_step
        if fc >= 0:
            return ring_i[slot, 3 : 3 + fc].copy(), self._ring_f[slot, :fc].copy(), pos_c, t_step
        return None, self._ring_x_over[slot].copy(), pos_c, t_step

    def _ring_slice_from(self, min_t: int) -> List[Tuple[Optional[np.ndarray], np.ndarray, np.ndarray, int]]:
        rlen = int(self._state_i[SI_RLEN])
        if rlen == 0:
            return []
        rcap = self._ring_i.shape[0]
        rhead = int(self._state_i[SI_RHEAD])
        start = (rhead - rlen) % rcap
        ring_i = self._ring_i
        out: List[Tuple[Optional[np.ndarray], np.ndarray, np.ndarray, int]] = []
        for k in range(rlen):
            slot = (start + k) % rcap
            if int(ring_i[slot, 0]) >= min_t:
                out.append(self._ring_pack_slot(slot))
        if not out:
            out.append(self._ring_pack_slot((rhead - 1) % rcap))
        return out

    def _ring_post_cut_labels(self, min_t: int) -> List[Tuple[np.ndarray, int]]:
        rlen = int(self._state_i[SI_RLEN])
        if rlen == 0:
            return []
        rcap = self._ring_i.shape[0]
        rhead = int(self._state_i[SI_RHEAD])
        start = (rhead - rlen) % rcap
        ring_i = self._ring_i
        y_off = 3 + self._ring_cap_fi
        out: List[Tuple[np.ndarray, int]] = []
        for k in range(rlen):
            slot = (start + k) % rcap
            ts = int(ring_i[slot, 0])
            if ts >= min_t:
                yc = int(ring_i[slot, 2])
                yr_s = np.zeros(self.L, dtype=np.int8)
                if yc > 0:
                    yr_s[ring_i[slot, y_off : y_off + yc]] = 1
                elif yc < 0:
                    yr_s[self._ring_y_over[slot]] = 1
                out.append((yr_s, ts))
        return out

    def _unpack_replay_into_bufs(self, item: Tuple[Optional[np.ndarray], np.ndarray, np.ndarray, int]) -> Tuple[np.ndarray, np.ndarray]:
        nz_x, vals, pos_y, _ = item
        if nz_x is None:
            xr = vals
        else:
            xr = self._xr_buf
            xr[:] = 0.0
            if nz_x.size > 0:
                xr[nz_x] = vals
        yr = self._yr_buf
        yr[:] = 0
        if pos_y.size > 0:
            yr[pos_y] = 1
        return xr, yr

    # ------------------------------------------------------------------
    # Public Prequential API: 2-Call Fused Predict & Learn
    # ------------------------------------------------------------------
    def _run_predict_kernel(
        self, x: np.ndarray, pi_hat: np.ndarray, step_index: int, check_dq: bool = False
    ) -> Tuple[int, int, int, bool, bool, int, int, int, int, int, int]:
        cfg = self.config
        is_gated = self.clustering_enabled and self.has_partitioned and self.gating_enabled
        ip = self._iparams
        ip[IP_RCUR] = int(self._state_i[SI_EB_RT]) if cfg.use_eb_rt else self.v1_r_t
        ip[IP_SSTART] = self._sing_start
        ip[IP_SEND] = self._sing_start + self._n_active_sing

        for _ in range(2):
            is_d_now = self._layout == "R"
            ip[IP_FLAGS] = (
                self._base_flags
                | (FL_DIAG_QUAD if self.use_diag_quad else 0)
                | (FL_CHECK_DQ if check_dq else 0)
                | (FL_GATED if is_gated else 0)
                | (FL_DENSE if is_d_now else 0)
                | (FL_MULTI_DORM if self._multi_has_dormant else 0)
            )
            V_R = self._V_R if is_d_now else self._empty_2d
            V_T = self._V_T if not is_d_now else self._empty_2d
            act_W_R = self._act_W_R_arr if (is_d_now and self._act_W_R_arr is not None) else self._empty_2d
            act_W_T = self._act_W_T_arr if ((not is_d_now) and self._act_W_T_arr is not None) else self._empty_2d
            n_nz_phi, n_nz_psi, dq_cont, n_scored, n_pred, unique_topr, n_adm = step_predict_nb(
                x, self._scaler_f, self._feat_f, self._feat_i,
                V_R, V_T, act_W_R, act_W_T,
                self._lbl_f, self._lbl_i, self._lbl_b, self._act_f, self._act_i, self._act_b,
                self._cl_offsets, self._stage1_buf, pi_hat, self._fparams, ip, self._state_f, self._state_i,
            )
            if n_nz_phi < 0:
                raise ValueError("x must contain only finite values")
            if n_scored == -2:
                self._set_layout("T" if is_d_now else "R")
                continue
            break

        is_dense_phi = n_nz_phi >= self._SPARSE_RATIO * self.d_raw
        is_d_now = self._layout == "R"
        n_awake_fm = 0
        if (
            self.fm_P_T is not None
            and (self.use_diag_quad or cfg.diag_quad_mode == "off")
            and step_index >= self._fm_next_wake
            and self._fm_slots_count > 0
        ):
            sl_arr = self._fm_sleep
            aw_buf = self._fm_awake_buf
            if not is_gated:
                for s in range(self._fm_slots_count):
                    if step_index >= int(sl_arr[s]):
                        aw_buf[n_awake_fm] = s
                        n_awake_fm += 1
            else:
                for i in range(n_adm):
                    s = int(self._adm_slots_buf[i])
                    if step_index >= int(sl_arr[s]):
                        aw_buf[n_awake_fm] = s
                        n_awake_fm += 1
            if n_awake_fm > 0:
                new_np, applied = fm_apply_nb(
                    self.fm_P_T, self.fm_alpha_P, self.fm_Q,
                    self._feat_f, self._feat_i, n_nz_phi, is_dense_phi,
                    self._lbl_f, self._lbl_i, self._lbl_b,
                    self._cl_offsets, self._stage1_buf, pi_hat,
                    self._fm_s1, self._fm_fraw, self._fm_fclip, self._fm_delta,
                    self._fm_beta, aw_buf, n_awake_fm,
                    is_gated, cfg.coupled_scores, cfg.use_fm_gate, self._loss_id, self._n_dormant,
                )
                if applied:
                    n_pred = new_np
            elif not is_gated:
                self._fm_next_wake = int(self._fm_sleep[: self._fm_slots_count].min())

        act_sc = self._n_multi if is_gated else 0
        return n_nz_phi, n_nz_psi, dq_cont, is_dense_phi, is_d_now, act_sc, n_scored, n_pred, unique_topr, n_adm, n_awake_fm

    def predict_detailed(self, x: Sequence[float]) -> PredictionTrace:
        """Read-only prequential prediction returning a reusable PredictionTrace."""
        next_sample = self.samples_seen + 1
        if not self._initialized:
            features = validate_feature_vector(x, self.n_features)
            if self.config.use_dormant:
                g_t, y_hat, adm_l = np.zeros(self.L, dtype=np.float64), np.zeros(self.L, dtype=np.int8), 0
            else:
                p0 = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, self.config.b_init))))
                g_t = np.full(self.L, p0, dtype=np.float64)
                y_hat = (g_t >= self.config.default_theta).astype(np.int8)
                adm_l = self.L
            return PredictionTrace(
                sample_index=next_sample, partition_version=self.partition_version, partition=self._partition_tuple,
                features=features.copy(), stage1_scores=np.ones(len(self._ordered_cids), dtype=np.float64),
                combined_scores=g_t, prediction=y_hat, _adm_raw=self._all_ord_tuple,
                _ct=(True, 0, True, 0, 0, 0, False, False, self._empty_f, 0, adm_l, 0, 0, 0, 0),
            )

        if isinstance(x, np.ndarray) and x.dtype == np.float64 and x.ndim == 1 and x.size == self.d_raw:
            features = x
        else:
            features = validate_feature_vector(x, self.n_features)

        if self._loss_id == 1:
            self._sync_cooc_from_state()
            pi_hat = self.cooc.marginals()[2]
        else:
            pi_hat = self._empty_f

        n_nz_phi, n_nz_psi, dq_cont, is_d_phi, is_d_psi, act_sc, adm_lbls, n_pred, unique_topr, n_adm, n_awake_fm = self._run_predict_kernel(
            features, pi_hat, next_sample, check_dq=(not self._dq_decided)
        )
        self._trace_seq += 1
        ungated = (not self.clustering_enabled) or (not self.has_partitioned) or (not self.gating_enabled)
        if ungated:
            adm_raw: Any = self._all_ord_tuple
            s1_out: Any = self._ones_stage1
        else:
            adm_raw = (self._adm_slots_buf[:n_adm].tobytes(), self._single_ord_tuple)
            s1_out = self._stage1_buf.tobytes()

        return PredictionTrace(
            next_sample, self.partition_version, self._partition_tuple,
            features, s1_out, self._g_buf.copy(), self._yh_buf.copy(), adm_raw,
            (
                False, self._trace_seq, ungated, n_nz_phi, n_nz_psi, dq_cont,
                is_d_phi, is_d_psi, pi_hat, act_sc, adm_lbls, n_pred, unique_topr,
                n_awake_fm, self._sing_start + self._n_active_sing,
            ),
        )

    def predict(self, x: Sequence[float]) -> np.ndarray:
        return self.predict_detailed(x).prediction

    def predict_proba(self, x: Sequence[float]) -> np.ndarray:
        return self.predict_detailed(x).combined_scores

    def _trace_matches(self, trace: Optional[PredictionTrace], x: Any) -> bool:
        if trace is None or not isinstance(trace, PredictionTrace):
            return False
        tc = trace._ct
        if tc is None or trace.sample_index != self.samples_seen + 1 or trace.partition_version != self.partition_version:
            return False
        if (not tc[0]) and tc[1] != self._trace_seq:
            return False
        if trace.features is x:
            return True
        return isinstance(x, np.ndarray) and trace.features.shape == x.shape and bool(np.array_equal(trace.features, x))

    def _record_trigger_event(self, sample_index: int, reason: str, changed: bool) -> None:
        self._trigger_fire_counts[reason] = self._trigger_fire_counts.get(reason, 0) + 1
        if not changed:
            self._noop_recluster_counts[reason] = self._noop_recluster_counts.get(reason, 0) + 1
        entry = {"sample_index": int(sample_index), "reason": reason, "changed": bool(changed)}
        self._trigger_fire_history.append(entry)
        if changed:
            self._event_history.append({"sample_index": int(sample_index), "reason": reason})
            if reason != "initial":
                self._structural_drifts += 1
        if self._trigger_watch_start is not None and self._trigger_watch_first is None and sample_index >= self._trigger_watch_start:
            self._trigger_watch_first = dict(entry)

    def _build_phase2_flags(self, ungated: bool, do_cal: bool, do_ema_mon: bool, do_scaler: bool, do_cooc: bool, fast_upd: bool) -> int:
        cfg = self.config
        fl = (
            self._base_flags
            | (FL_DIAG_QUAD if self.use_diag_quad else 0)
            | (FL_DENSE if self._layout == "R" else 0)
            | (0 if ungated else FL_GATED)
            | (FL_DO_CAL if do_cal else 0)
            | (FL_MULTI_DORM if self._multi_has_dormant else 0)
            | (FL_DO_EMA_MON if do_ema_mon else 0)
            | (FL_DO_SCALER if do_scaler else 0)
            | (FL_DO_COOC if do_cooc else 0)
            | (FL_FAST_UPD if fast_upd else 0)
        )
        if self.has_partitioned and self.gating_enabled and cfg.use_eb_rt and (not self.global_replay_active):
            fl |= FL_DO_EB
        if self.clustering_enabled and (not self.Q_rep) and self.has_partitioned and self.adaptive:
            fl |= FL_DO_STRUCT
            if self.gating_enabled and len(self._multi_cids) > 0:
                fl |= FL_DO_MISS_MON
        return fl

    def _update_fm_step(self, n_awake_fm: int, y_t: np.ndarray, n_nz_phi: int, is_dense_phi: bool, pi_hat: np.ndarray, sample_index: int) -> None:
        cfg = self.config
        assert self.fm_P_T is not None
        probe_limit = cfg.fm_probe_steps if self.use_diag_quad else min(cfg.fm_probe_steps, 150)
        fm_G_P_1d = self.fm_G_P if (self._opt_id == 0 and self.fm_G_P is not None) else self._empty_f
        self.fm_alpha_P, self.fm_Z_P, any_slept = fm_update_full_nb(
            self.fm_Q, self.fm_G_Q, self.fm_P_T, fm_G_P_1d,
            self.fm_alpha_P, self.fm_Z_P,
            self._feat_f, self._feat_i, n_nz_phi, is_dense_phi,
            self._lbl_f, self._lbl_i, self._lbl_b, self._cl_offsets, y_t, pi_hat,
            self._fm_s1, self._fm_fraw, self._fm_fclip, self._fm_delta,
            self._fm_Ll, self._fm_Lf, self._fm_beta, self._fm_steps, self._fm_sleep, self._fm_smult,
            self._fm_awake_buf, n_awake_fm, self._n_dormant,
            cfg.use_fm_gate, probe_limit, sample_index, cfg.T_R, cfg.tau_rel_fm,
            cfg.lr_lbl, cfg.mu_q, cfg.mu_p, cfg.beta_opt, cfg.eps_opt, self._opt_id, self._loss_id,
        )
        if any_slept and self._fm_slots_count > 0:
            self._fm_next_wake = int(self._fm_sleep[: self._fm_slots_count].min())

    def learn_one(
        self,
        x: Sequence[float],
        y: Sequence[int],
        prediction_trace: Optional[PredictionTrace] = None,
        record_metrics: bool = True,
    ) -> "CLASP":
        """Perform one strictly causal prequential learning update."""
        t0 = perf_counter()
        cfg = self.config
        if self._initialized and isinstance(y, np.ndarray) and y.dtype == np.int8 and y.ndim == 1 and y.size == self.L:
            y_t = y
        else:
            y_t = positive_label_mask(y, self.L)

        if self._trace_matches(prediction_trace, x):
            trace = prediction_trace
            assert trace is not None
            features = trace.features
        else:
            features = x if (self._initialized and isinstance(x, np.ndarray) and x.dtype == np.float64 and x.ndim == 1 and x.size == self.d_raw) else validate_feature_vector(x, self.n_features)
            trace = self.predict_detailed(features)
        assert trace._ct is not None

        t_idx = self.samples_seen
        sample_index = t_idx + 1
        tr_c = trace._ct

        if not self._initialized:
            self._ensure_initialized(features.size)
            pi_hat = self.cooc.marginals()[2] if self._loss_id == 1 else self._empty_f
            n_nz_phi, n_nz_psi, dq_cont, is_d_phi, is_d_psi, act_sc, adm_lbls, n_pred, unique_topr, _, n_awake_fm = self._run_predict_kernel(
                features, pi_hat, sample_index, check_dq=(not self._dq_decided)
            )
            ungated = True
            sing_end_pred = self._sing_start + self._n_active_sing
            self._yh_buf[:] = trace.prediction
            pl0 = trace.prediction.nonzero()[0]
            n_pred = int(pl0.size)
            if n_pred > 0:
                self._pred_buf[:n_pred] = pl0
        else:
            (
                _, _, ungated, n_nz_phi, n_nz_psi, dq_cont,
                is_d_phi, is_d_psi, pi_hat, act_sc, adm_lbls, n_pred,
                unique_topr, n_awake_fm, sing_end_pred,
            ) = tr_c

        # --- Fused Numba Step Learn (99.9% of steps finish BOTH Phase 1 + Phase 2 in ONE call!) ---
        ip = self._iparams
        si = self._state_i
        si[SI_TIDX] = t_idx
        si[SI_NPRED] = n_pred
        si[SI_NDORM] = self._n_dormant
        ip[IP_SSTART] = self._sing_start
        ip[IP_SEND] = sing_end_pred
        fast_upd = (not self.Q_rep) and (not self.global_replay_active) and (self._opt_id != 2)
        is_d_now = self._layout == "R"
        fl = (
            self._base_flags
            | (FL_DIAG_QUAD if self.use_diag_quad else 0)
            | (FL_DENSE if is_d_now else 0)
            | (0 if ungated else FL_GATED)
            | (FL_DO_CAL if (self.cal is not None and fast_upd) else 0)
            | (FL_MULTI_DORM if self._multi_has_dormant else 0)
            | FL_DO_EMA_MON
            | FL_DO_SCALER
            | FL_DO_COOC
            | (FL_FAST_UPD if fast_upd else 0)
        )
        if self.has_partitioned:
            if self.gating_enabled and cfg.use_eb_rt and (not self.global_replay_active):
                fl |= FL_DO_EB
            if self._can_ever_gate and self.clustering_enabled and (not self.Q_rep) and self.adaptive:
                fl |= FL_DO_STRUCT
                if self.gating_enabled and self._multi_cids:
                    fl |= FL_DO_MISS_MON
        ip[IP_FLAGS] = fl
        V_R = self._V_R if is_d_now else self._empty_2d
        V_T = self._V_T if not is_d_now else self._empty_2d
        act_W_R = self._act_W_R_arr if (is_d_now and self._act_W_R_arr is not None) else self._empty_2d
        act_W_T = self._act_W_T_arr if ((not is_d_now) and self._act_W_T_arr is not None) else self._empty_2d
        H_pos = self.cal.H_pos if self.cal is not None else self._empty_H
        H_neg = self.cal.H_neg if self.cal is not None else self._empty_H

        c_t, tp_tot, missed_cnt, q_t, act_u, lbl_u, n_pos_m, n_hit, n_adm, act_miss_lbl, all_warm_i, n_alarm_drift, n_alarm_struct, n_bad_adm, did_update, ring_ovf = step_learn_nb(
            features, y_t, self._scaler_f, self._feat_f, self._feat_i,
            V_R, V_T, act_W_R, act_W_T,
            self._lbl_f, self._lbl_i, self._lbl_b, self._act_f, self._act_i, self._act_b,
            self._adw_b, self._drift_f, self._drift_i, self._cl_offsets, pi_hat,
            H_pos, H_neg, self.cooc.D_mat, self.eb_gate.pmf,
            self._fparams, ip, self._state_f, si, self._ring_f, self._ring_i, self._ring_cap_fi, n_nz_phi, n_nz_psi,
        )
        if c_t < 0:
            y_t = positive_label_mask(y, self.L)
            c_t, tp_tot, missed_cnt, q_t, act_u, lbl_u, n_pos_m, n_hit, n_adm, act_miss_lbl, all_warm_i, n_alarm_drift, n_alarm_struct, n_bad_adm, did_update, ring_ovf = step_learn_nb(
                features, y_t, self._scaler_f, self._feat_f, self._feat_i,
                V_R, V_T, act_W_R, act_W_T,
                self._lbl_f, self._lbl_i, self._lbl_b, self._act_f, self._act_i, self._act_b,
                self._adw_b, self._drift_f, self._drift_i, self._cl_offsets, pi_hat,
                H_pos, H_neg, self.cooc.D_mat, self.eb_gate.pmf,
                self._fparams, ip, self._state_f, si, self._ring_f, self._ring_i, self._ring_cap_fi, n_nz_phi, n_nz_psi,
            )

        pos_labels = self._pos_buf[:c_t]
        if ring_ovf != 0:
            last_slot = (int(si[SI_RHEAD]) - 1) % self._ring_i.shape[0]
            if ring_ovf & 1:
                self._ring_x_over[last_slot] = features.copy()
            if ring_ovf & 2:
                self._ring_y_over[last_slot] = pos_labels.copy()

        if record_metrics:
            self._metric_samples += 1
            self._live_activators_scored += act_sc
            self._live_labels_scored += adm_lbls
            self._true_label_count += c_t
            self._missed_labels += missed_cnt
            if self.has_partitioned:
                self._partitioned_steps += 1
                if self.gating_enabled:
                    self._gated_steps += 1
                    self._unique_topr_admissions += unique_topr
                    if self._all_warm:
                        l_act = self.L - self._n_dormant
                        ratio = (act_sc + adm_lbls) / (l_act if l_act > 0 else 1)
                        if not self._sr_warm_init:
                            self.score_ratio_ema, self._sr_warm_init = ratio, True
                        else:
                            self.score_ratio_ema = 0.98 * self.score_ratio_ema + 0.02 * ratio
            if ungated:
                self._br_missed_labels += missed_cnt
                if c_t > 0:
                    self._true_cluster_count += int(si[SI_NPOSK])

        if did_update:
            if n_awake_fm > 0:
                self._update_fm_step(n_awake_fm, y_t, n_nz_phi, is_d_phi, pi_hat, sample_index)
            self._live_activators_trained += act_u
            self._live_labels_trained += lbl_u
            if not ungated:
                self._all_warm = bool(all_warm_i) and self._n_multi > 0
                if record_metrics:
                    self._activation_missed_labels += act_miss_lbl
                    d_br = missed_cnt - act_miss_lbl
                    if d_br > 0:
                        self._br_missed_labels += d_br
                    self._true_cluster_count += n_pos_m
                    self._activation_missed_clusters += n_pos_m - n_hit
                    self._false_positive_activated_clusters += n_adm - n_hit
        else:
            n_pos_m, n_alarm_struct, n_bad_adm = self._learn_slow_path(
                features, y_t, pos_labels, c_t, missed_cnt, q_t, n_alarm_drift,
                ungated, n_nz_phi, n_nz_psi, is_d_phi, is_d_psi, pi_hat, n_awake_fm,
                sing_end_pred, t_idx, sample_index, record_metrics,
            )

        # Sparse Numba hash-table pair insert (only when L > 512)
        if (not self.cooc.use_dense_pairs) and self.cooc.track_pairs:
            if float(self._state_f[SF_COOC_Z]) > 1e100:
                self._sync_cooc_from_state()
                self.cooc._rescale_if_needed()
                self._sync_state_from_cooc()
            if c_t >= 2 and self.cooc.ht_keys.size > 0:
                if self.cooc.ht_count + (c_t * (c_t - 1)) // 2 > self.cooc.e_max:
                    self._sync_cooc_from_state()
                    self.cooc.prune()
                self.cooc.ht_count = int(
                    ht_insert_pairs_nb(
                        pos_labels, c_t, float(self._state_f[SF_COOC_Z]),
                        self.cooc.ht_keys, self.cooc.ht_vals, self.cooc.ht_count,
                    )
                )
        if c_t >= 2:
            self.n_multi_obs += 1
            if self.clustering_enabled and (not self._init_attempted) and self.n_multi_obs == cfg.n_init:
                self._next_adapt_t = t_idx

        # Legacy v1 gate width ablation (only when use_eb_rt=False)
        if (not cfg.use_eb_rt) and self.has_partitioned and self.gating_enabled and (not self.global_replay_active) and len(self._multi_cids) > 0:
            n_m = len(self._multi_cids)
            self.v1_fw += 1.0
            self.v1_fwf += n_pos_m / n_m
            a_hat = n_m * (self.v1_fwf / self.v1_fw)
            if abs(a_hat - self.v1_r_t) > n_m * math.sqrt(math.log(500.0) / (2.0 * self.v1_fw)):
                self.v1_r_t = max(1, min(n_m, int(round(a_hat))))

        # Causal online continuous-feature detection for auto diag_quad
        if not self._dq_decided:
            self._dq_nz_count += n_nz_phi
            self._dq_cont_count += dq_cont
            if sample_index >= cfg.diag_quad_detect_steps:
                self._dq_decided = True
                if (self._dq_cont_count / max(1, self._dq_nz_count)) > cfg.diag_quad_cont_threshold:
                    self._enable_diag_quad_online()

        # Periodic calibration & gating guard check
        cal_per = self.cal.cal_period if self.cal is not None else cfg.cal_period
        if sample_index % cal_per == 0:
            self._sync_cooc_from_state()
            if self.cal is not None:
                self.cal.Z = float(self._state_f[SF_CAL_Z])
                self.cal.calibrate_fast(self.label_to_ord, len(self._ordered_cids))
            self._update_gating_guard(self.cooc.marginals()[2], periodic_live_check=True)

        if self._can_ever_gate and self.has_partitioned and self._multi_cids and (sample_index & 63) == 0:
            self._refresh_act_w_pos_cache()
            if self.gating_enabled:
                if self._all_warm:
                    den_act = float(self._act_pi_ema.sum())
                    if den_act > 1e-4:
                        self.kappa_adm = min(4.0, max(1.0, float(self._act_adm_ema.sum()) / den_act))
                else:
                    warm = self._act_age >= cfg.burn_in
                    if warm.any():
                        den_act = float(self._act_pi_ema[warm].sum())
                        if den_act > 1e-4:
                            self.kappa_adm = min(4.0, max(1.0, float(self._act_adm_ema[warm].sum()) / den_act))

        # Structural adaptation check (O(1) single-int fast skip on 99.98% of steps!)
        if (t_idx >= self._next_adapt_t or n_alarm_struct > 0 or n_bad_adm > 0) and (not self.Q_rep):
            self._maybe_adapt_partition(n_alarm_struct, n_bad_adm, t_idx, sample_index)

        self.samples_seen = sample_index
        self._step_times_ms.append((perf_counter() - t0) * 1000.0)
        return self

    def _learn_slow_path(
        self, features: np.ndarray, y_t: np.ndarray, pos_labels: np.ndarray, c_t: int,
        missed_cnt: int, q_t: float, n_alarm_drift: int, ungated: bool,
        n_nz_phi: int, n_nz_psi: int, is_d_phi: bool, is_d_psi: bool, pi_hat: np.ndarray,
        n_awake_fm: int, sing_end_pred: int, t_idx: int, sample_index: int, record_metrics: bool,
    ) -> Tuple[int, int, int]:
        """Handles rare (~0.2%) steps: drift alarms, replay, dormant awakening, or AdaGrad."""
        cfg = self.config
        n_k = len(self._ordered_cids)
        D_reset: Set[int] = set()
        global_reset = False
        t_cut = t_idx

        # Step A: Process actual drift alarms emitted by in-kernel ADWIN
        if n_alarm_drift > 0:
            ord_cids = self._ordered_cids
            lrs = self.last_reset_step
            df, di = self._drift_f, self._drift_i
            for fi in range(n_alarm_drift):
                col = int(di[DI_FIDX, fi])
                tc = int(di[DI_TCUT, fi])
                if col == self.L:
                    if cfg.drift_mode == "global_f1" or n_k == 1:
                        global_reset, D_reset, t_cut = True, set(ord_cids), min(t_cut, tc)
                    else:
                        ef, es, na = df[DF_EF], df[DF_ES], di[DI_NA]
                        recent = {c for c in ord_cids if lrs.get(c, -100000) >= tc}
                        strong = {ord_cids[oi] for oi in range(n_k) if ord_cids[oi] not in recent and na[oi] >= 15 and (ef[oi] - es[oi]) > cfg.tau_loc_gap}
                        mild = {ord_cids[oi] for oi in range(n_k) if ord_cids[oi] not in recent and na[oi] >= 15 and (ef[oi] - es[oi]) > 0.5 * cfg.delta_drift_margin}
                        if len(strong) >= 0.7 * n_k:
                            global_reset, D_reset, t_cut = True, set(ord_cids), min(t_cut, tc)
                        elif strong:
                            D_reset.update(strong)
                            for c in strong:
                                lrs[c] = t_idx
                            t_cut = min(t_cut, tc)
                        elif recent and not mild:
                            pass
                        elif 0 < len(mild) < 0.7 * n_k:
                            D_reset.update(mild)
                            for c in mild:
                                lrs[c] = t_idx
                            t_cut = min(t_cut, tc)
                        else:
                            global_reset, D_reset, t_cut = True, set(ord_cids), min(t_cut, tc)
                    self._clear_adwin_col(self.L)
                elif col < n_k:
                    cid = ord_cids[col]
                    if n_k == 1:
                        global_reset, D_reset = True, {cid}
                    else:
                        D_reset.add(cid)
                        lrs[cid] = t_idx
                    t_cut = min(t_cut, tc)

        if global_reset or D_reset:
            self._reset_clusters(D_reset, global_reset=global_reset)
            min_s = max(t_idx - cfg.R_cap + 1, t_cut)
            r_slice = self._ring_slice_from(min_s)
            for cid in D_reset:
                self.Q_rep[cid] = deque(r_slice)
            if global_reset:
                self.global_replay_active = True
                self._global_drift_resets += 1
            else:
                self._local_drift_resets += 1
            self._drift_events += 1
            self._drift_clusters_reset_total += len(D_reset)
            self._last_drift_sample = sample_index
            self._last_replay_size = len(r_slice)
            self._adwin_history.append({
                "sample_index": sample_index,
                "response_scope": "global_predictor_replay" if global_reset else "cluster_local_replay",
                "clusters_reset": len(D_reset), "replay_size": len(r_slice),
            })

        # Step B: Budgeted chronological replay
        Q_active = {cid for cid, q in self.Q_rep.items() if q} if self.Q_rep else set()
        if Q_active - D_reset:
            last_slot = (int(self._state_i[SI_RHEAD]) - 1) % self._ring_i.shape[0]
            packed_now = self._ring_pack_slot(last_slot)
            for cid in Q_active - D_reset:
                self.Q_rep[cid].append(packed_now)

        did_replay = False
        if Q_active:
            did_replay = True
            self._run_budgeted_replay(Q_active, pi_hat, sample_index)

        if did_replay and (not self.global_replay_active) and len(Q_active) < len(self._ordered_cids):
            n_nz_phi, n_nz_psi, _, is_d_phi, is_d_psi, _, _, _, _, _, n_awake_fm = self._run_predict_kernel(
                features, pi_hat, sample_index, check_dq=False
            )

        # Awaken any newly positive dormant labels (at most L times total)
        n_aw = 0
        aw_lbls = self._empty_i
        if self._n_dormant > 0 and c_t > 0:
            aw_lbls = pos_labels[self.dormant_mask[pos_labels]]
            n_aw = int(aw_lbls.size)
            if n_aw > 0:
                self.dormant_mask[aw_lbls] = False
                self._n_dormant -= n_aw
                self._state_i[SI_NDORM] = self._n_dormant
                self.b_lbl[aw_lbls] = cfg.b_init
                self._awakening_mask[aw_lbls] = True
                if self.has_partitioned:
                    for ell in aw_lbls.tolist():
                        if self.label_to_slot[ell] < 0:
                            p_old = int(self._inv_perm[ell])
                            p_dst = self._sing_start + self._n_active_sing
                            if p_old > p_dst:
                                other = int(self._perm[p_dst])
                                self._perm[p_dst], self._perm[p_old] = ell, other
                                self._inv_perm[ell], self._inv_perm[other] = p_dst, p_old
                                if self._layout == "R" and self._V_R is not None:
                                    tmp = self._V_R[p_dst].copy()
                                    self._V_R[p_dst], self._V_R[p_old] = self._V_R[p_old], tmp
                                elif self._layout == "T" and self._V_T is not None:
                                    tmp = self._V_T[:, p_dst].copy()
                                    self._V_T[:, p_dst], self._V_T[:, p_old] = self._V_T[:, p_old], tmp
                            self._n_active_sing += 1
                    self._perm_is_identity = bool(np.array_equal(self._perm, self._arange_L))
                    if self._multi_has_dormant:
                        self._multi_has_dormant = bool(self._n_dormant > 0 and any(self.dormant_mask[self.cluster_arr[c]].any() for c in self._multi_cids))
                    if (self._last_part_dormant - self._n_dormant) >= self._dorm_drop_thresh:
                        self._refresh_next_adapt_t()

        n_pos_m = n_flush_struct = n_bad_adm = 0
        do_cal = self.cal is not None and (not self.global_replay_active) and (not Q_active)
        do_scaler = (not global_reset) and (not self.global_replay_active)

        if (not Q_active) and self._opt_id != 2:
            if n_awake_fm > 0:
                self._update_fm_step(n_awake_fm, y_t, n_nz_phi, is_d_phi, pi_hat, sample_index)
            ip = self._iparams
            si = self._state_i
            si[SI_NAW] = n_aw
            si[SI_NDORM] = self._n_dormant
            ip[IP_SSTART] = self._sing_start
            ip[IP_SEND] = self._sing_start + self._n_active_sing if n_aw > 0 else sing_end_pred
            ip[IP_FLAGS] = self._build_phase2_flags(ungated, do_cal, True, do_scaler, True, True)
            is_d_now = self._layout == "R"
            V_R = self._V_R if is_d_now else self._empty_2d
            V_T = self._V_T if not is_d_now else self._empty_2d
            act_W_R = self._act_W_R_arr if (is_d_now and self._act_W_R_arr is not None) else self._empty_2d
            act_W_T = self._act_W_T_arr if ((not is_d_now) and self._act_W_T_arr is not None) else self._empty_2d
            H_pos = self.cal.H_pos if self.cal is not None else self._empty_H
            H_neg = self.cal.H_neg if self.cal is not None else self._empty_H
            act_u, lbl_u, n_pos_m, n_hit, n_adm, act_miss_lbl, all_warm_i, n_flush_struct, n_bad_adm = step_update_only_nb(
                features, y_t, self._scaler_f, self._feat_f, self._feat_i,
                V_R, V_T, act_W_R, act_W_T,
                self._lbl_f, self._lbl_i, self._lbl_b, self._act_f, self._act_i, self._act_b,
                self._adw_b, self._drift_f, self._drift_i, self._cl_offsets, pi_hat,
                H_pos, H_neg, self.cooc.D_mat, self.eb_gate.pmf,
                self._fparams, ip, self._state_f, si, n_nz_phi, n_nz_psi, c_t, q_t,
            )
            self._live_activators_trained += act_u
            self._live_labels_trained += lbl_u
            if not ungated:
                self._all_warm = bool(all_warm_i) and self._n_multi > 0
                if record_metrics:
                    self._activation_missed_labels += act_miss_lbl
                    d_br = missed_cnt - act_miss_lbl
                    if d_br > 0:
                        self._br_missed_labels += d_br
                    self._true_cluster_count += n_pos_m
                    self._activation_missed_clusters += n_pos_m - n_hit
                    self._false_positive_activated_clusters += n_adm - n_hit
        else:
            if not Q_active:
                if n_awake_fm > 0:
                    self._update_fm_step(n_awake_fm, y_t, n_nz_phi, is_d_phi, pi_hat, sample_index)
                if do_cal and self.cal is not None:
                    self.cal.Z = float(self._state_f[SF_CAL_Z])
                    self.cal.advance_clock()
                    self._state_f[SF_CAL_Z] = self.cal.Z
                if ungated:
                    act_idx = self._arange_L if self._n_dormant == 0 else (~self.dormant_mask).nonzero()[0]
                    if act_idx.size > 0:
                        self._update_missed_or_new_numpy(act_idx, y_t, n_nz_psi, is_d_psi, pi_hat)
                        self._live_labels_trained += int(act_idx.size)
                    if do_cal and self.cal is not None:
                        self.cal.add_all(self._g_buf, y_t, pos_labels)
                else:
                    n_pos_m = self._update_gated_adagrad_fallback(y_t, pos_labels, n_nz_phi, n_nz_psi, is_d_phi, is_d_psi, pi_hat, do_cal, record_metrics, missed_cnt)
            elif not self.global_replay_active:
                live_cids = set(self._ordered_cids) - Q_active
                if live_cids:
                    n_pos_m = self._update_partial_live(live_cids, ungated, y_t, pos_labels, n_nz_phi, n_nz_psi, is_d_phi, is_d_psi, pi_hat, record_metrics, missed_cnt)

            if do_scaler:
                scaler_update_nb(features, self._feat_i, n_nz_phi, self._scaler_f, self._state_f)
            self._sync_cooc_from_state()
            self.cooc.update(pos_labels)
            self._sync_state_from_cooc()
            if cfg.use_eb_rt and self.has_partitioned and self.gating_enabled and (not self.global_replay_active):
                self.eb_gate.Z, self.eb_gate.w1, self.eb_gate.w2 = (
                    float(self._state_f[SF_EB_Z]), float(self._state_f[SF_EB_W1]), float(self._state_f[SF_EB_W2])
                )
                self.eb_gate._obs, self.eb_gate.r_t = int(self._state_i[SI_EB_OBS]), int(self._state_i[SI_EB_RT])
                self.eb_gate.update(n_pos_m)
                self._sync_eb_to_state()

        if n_aw > 0:
            self._awakening_mask[aw_lbls] = False
        return n_pos_m, n_flush_struct, n_bad_adm

    # ------------------------------------------------------------------
    # Budgeted Chronological Replay (Numba-accelerated)
    # ------------------------------------------------------------------
    def _run_budgeted_replay(self, Q_active: Set[int], pi_hat: np.ndarray, sample_index: int) -> None:
        assert self.scaler is not None
        M_reset = sum((1 if len(self.cluster_members[c]) >= 2 else 0) + len(self.cluster_members[c]) for c in Q_active)
        B_rep = max(16, int(self.U_rep // max(1, M_reset)))
        drained: List[int] = []
        do_cal = self.cal is not None
        H_p = self.cal.H_pos if self.cal is not None else self._empty_H
        H_n = self.cal.H_neg if self.cal is not None else self._empty_H

        if self.global_replay_active:
            any_cid = next(iter(Q_active))
            n_pop = min(B_rep, len(self.Q_rep[any_cid]))
            ungated = (not self.clustering_enabled) or (not self.has_partitioned) or (not self.gating_enabled)
            for _ in range(n_pop):
                item = self.Q_rep[any_cid][0]
                for cid in Q_active:
                    if self.Q_rep[cid]:
                        self.Q_rep[cid].popleft()
                xr, yr = self._unpack_replay_into_bufs(item)
                n_nz_phi, n_nz_psi, _, _, is_d_psi, act_sc_r, lbl_sc_r, _, _, _, _ = self._run_predict_kernel(xr, pi_hat, sample_index)
                self._replayed_samples += 1
                self._replayed_activators_scored += act_sc_r
                self._replayed_labels_scored += lbl_sc_r
                if self._opt_id != 2:
                    ip = self._iparams
                    si = self._state_i
                    si[SI_NAW] = 0
                    si[SI_NDORM] = self._n_dormant
                    ip[IP_SSTART] = self._sing_start
                    ip[IP_SEND] = self._sing_start + self._n_active_sing
                    ip[IP_FLAGS] = (
                        self._base_flags
                        | (FL_DIAG_QUAD if self.use_diag_quad else 0)
                        | (FL_DENSE if self._layout == "R" else 0)
                        | (0 if ungated else FL_GATED)
                        | (FL_DO_CAL if do_cal else 0)
                        | (FL_MULTI_DORM if self._multi_has_dormant else 0)
                        | FL_DO_SCALER
                    )
                    is_d_now = self._layout == "R"
                    V_R = self._V_R if is_d_now else self._empty_2d
                    V_T = self._V_T if not is_d_now else self._empty_2d
                    act_W_R = self._act_W_R_arr if (is_d_now and self._act_W_R_arr is not None) else self._empty_2d
                    act_W_T = self._act_W_T_arr if ((not is_d_now) and self._act_W_T_arr is not None) else self._empty_2d
                    pos_y_r = item[2]
                    c_r = int(pos_y_r.size)
                    if c_r > 0:
                        self._pos_buf[:c_r] = pos_y_r
                    au, lu, _, _, _, _, _, _, _ = step_update_only_nb(
                        xr, yr, self._scaler_f, self._feat_f, self._feat_i,
                        V_R, V_T, act_W_R, act_W_T,
                        self._lbl_f, self._lbl_i, self._lbl_b, self._act_f, self._act_i, self._act_b,
                        self._adw_b, self._drift_f, self._drift_i, self._cl_offsets, pi_hat,
                        H_p, H_n, self.cooc.D_mat, self.eb_gate.pmf,
                        self._fparams, ip, self._state_f, si, n_nz_phi, n_nz_psi, c_r, 1.0,
                    )
                    self._replayed_activator_updates += au
                    self._replayed_label_updates += lu
                else:
                    act_idx = self._arange_L if self._n_dormant == 0 else (~self.dormant_mask).nonzero()[0]
                    self._update_missed_or_new_numpy(act_idx, yr, n_nz_psi, is_d_psi, pi_hat)
                    self._replayed_label_updates += int(act_idx.size)
                    scaler_update_nb(xr, self._feat_i, n_nz_phi, self._scaler_f, self._state_f)
            if not self.Q_rep[any_cid]:
                drained = list(Q_active)
                self.global_replay_active = False
                self.Q_rep.clear()
        else:
            max_local_pop = 0
            for cid in list(Q_active):
                q = self.Q_rep[cid]
                n_pop = min(B_rep, len(q))
                max_local_pop = max(max_local_pop, n_pop)
                slot = self._cid_to_slot.get(cid, -1)
                if slot >= 0:
                    o0, o1 = int(self._cl_offsets[slot]), int(self._cl_offsets[slot + 1])
                    use_act = self.gating_enabled and (self._act_W_R_arr is not None or self._act_W_T_arr is not None)
                    is_comm = bool(use_act and self.use_mech_a1 and self._act_is_comm[slot])
                    w_ap = float(self._act_w_pos[slot]) if slot < self._act_w_pos.size else 1.0
                    lw_ap = float(self._act_log_w_pos[slot]) if slot < self._act_log_w_pos.size else 0.0
                else:
                    p0 = int(self._inv_perm[self.cluster_members[cid][0]])
                    o0, o1, use_act, is_comm, w_ap, lw_ap = p0, p0 + 1, False, False, 1.0, 0.0

                is_d_now = self._layout == "R"
                V_R = self._V_R if is_d_now else self._empty_2d
                V_T = self._V_T if not is_d_now else self._empty_2d
                act_W_R = self._act_W_R_arr if (is_d_now and self._act_W_R_arr is not None) else self._empty_2d
                act_W_T = self._act_W_T_arr if ((not is_d_now) and self._act_W_T_arr is not None) else self._empty_2d
                ip = self._iparams
                ip[IP_FLAGS] = self._base_flags | (FL_DIAG_QUAD if self.use_diag_quad else 0) | (FL_DENSE if is_d_now else 0) | (FL_DO_CAL if do_cal else 0)
                self._state_i[SI_NDORM] = self._n_dormant

                for _ in range(n_pop):
                    xr, yr = self._unpack_replay_into_bufs(q.popleft())
                    if self._opt_id != 2:
                        a_sc, l_sc = single_cluster_replay_nb(
                            xr, self._scaler_f, self._feat_f, self._feat_i,
                            V_R, V_T, act_W_R, act_W_T,
                            slot, o0, o1, use_act, is_comm, w_ap, lw_ap,
                            self._lbl_f, self._lbl_i, self._lbl_b, self._act_f, self._act_i,
                            yr, pi_hat, self._fparams, ip, self._state_f, self._state_i, H_p, H_n,
                        )
                        self._replayed_activators_scored += a_sc
                        self._replayed_activator_updates += a_sc
                        self._replayed_labels_scored += l_sc
                        self._replayed_label_updates += l_sc
                    else:
                        _, n_nz_psi, _ = transform_and_psi_nb(xr, self._scaler_f, self._feat_f, self._feat_i, self.config.scaler_clip, self.use_diag_quad, False)
                        m_arr = self.cluster_arr[cid]
                        self._update_missed_or_new_numpy(m_arr, yr, n_nz_psi, n_nz_psi >= self._SPARSE_RATIO * self.d_psi, pi_hat)
                        self._replayed_labels_scored += int(m_arr.size)
                        self._replayed_label_updates += int(m_arr.size)
                if not q:
                    drained.append(cid)
                    del self.Q_rep[cid]
            self._replayed_samples += max_local_pop

        if drained and self.cal is not None:
            self.cal.Z = float(self._state_f[SF_CAL_Z])
            sub_lbls = [ell for c in drained for ell in self.cluster_members.get(c, [])]
            sub_arr = None if len(sub_lbls) == self.L else np.asarray(sub_lbls, dtype=np.int64)
            self.cal.calibrate_fast(self.label_to_ord, len(self._ordered_cids), sub_arr)

    def _update_gated_adagrad_fallback(
        self, y_t: np.ndarray, pos_labels: np.ndarray, n_nz_phi: int, n_nz_psi: int,
        is_d_phi: bool, is_d_psi: bool, pi_hat: np.ndarray, do_cal: bool, record_metrics: bool, missed_cnt: int
    ) -> int:
        n_m = len(self._multi_cids)
        pos_slots = {int(s) for s in self.label_to_slot[pos_labels].tolist() if s >= 0} if pos_labels.size > 0 else set()
        if n_m > 0:
            err_a = self._s_train_buf.copy()
            for s in pos_slots:
                err_a[s] = self._act_w_pos[s] * (self._s_train_buf[s] - 1.0)
            self._update_activators_numpy(self._arange_L[:n_m], err_a, n_nz_phi, is_d_phi)
            self._live_activators_trained += n_m
            self._act_pi_ema *= 0.99
            for s in pos_slots:
                self._act_pi_ema[s] += 0.01
            self._act_adm_ema *= 0.99
            self._act_adm_ema[self._adm_buf == 1] += 0.01
            self._adm_mon.update_and_check(self._adm_buf == 1, None if self._all_warm else (self._act_age >= self.config.burn_in), self._multi_sizes, 0.002 / max(1, n_m))
        el_parts = [self.cluster_arr[self._multi_cids[s]] for s in range(n_m) if self._adm_buf[s] == 1]
        if self._n_active_sing > 0:
            el_parts.append(self._perm[self._sing_start : self._sing_start + self._n_active_sing])
        el_arr = np.concatenate(el_parts) if el_parts else self._empty_i
        if el_arr.size > 0:
            self._update_missed_or_new_numpy(el_arr, y_t, n_nz_psi, is_d_psi, pi_hat)
            self._live_labels_trained += int(el_arr.size)
            if do_cal and self.cal is not None:
                self.cal.add_subset(el_arr, self._g_buf[el_arr], y_t)
        if not self.config.admitted_only_stage1 and pos_slots:
            mp = [self.cluster_arr[self._multi_cids[s]] for s in pos_slots if self._adm_buf[s] == 0]
            if mp:
                idx_m = np.concatenate(mp)
                self._update_missed_or_new_numpy(idx_m, y_t, n_nz_psi, is_d_psi, pi_hat)
                self._live_labels_trained += int(idx_m.size)
        if record_metrics:
            n_hit = sum(1 for s in pos_slots if self._adm_buf[s] == 1)
            self._true_cluster_count += len(pos_slots)
            self._activation_missed_clusters += len(pos_slots) - n_hit
            self._false_positive_activated_clusters += int(self._adm_buf.sum()) - n_hit
            self._br_missed_labels += missed_cnt
        return len(pos_slots)

    def _update_partial_live(
        self, live_cids: Set[int], ungated: bool, y_t: np.ndarray, pos_labels: np.ndarray,
        n_nz_phi: int, n_nz_psi: int, is_d_phi: bool, is_d_psi: bool, pi_hat: np.ndarray, record_metrics: bool, missed_cnt: int
    ) -> int:
        pos_slots = {int(s) for s in self.label_to_slot[pos_labels].tolist() if s >= 0} if pos_labels.size > 0 else set()
        if not ungated:
            live_slots = np.asarray([s for s, c in enumerate(self._multi_cids) if c in live_cids], dtype=np.int64)
            if live_slots.size > 0:
                err_a = self._s_train_buf[live_slots].copy()
                for ki, s in enumerate(live_slots.tolist()):
                    if s in pos_slots:
                        err_a[ki] = self._act_w_pos[s] * (err_a[ki] - 1.0)
                self._update_activators_numpy(live_slots, err_a, n_nz_phi, is_d_phi)
                self._live_activators_trained += int(live_slots.size)
        lbl_parts = []
        for cid in live_cids:
            sl = self._cid_to_slot.get(cid)
            if ungated or sl is None or self._adm_buf[sl] == 1 or ((not self.config.admitted_only_stage1) and sl in pos_slots):
                m_arr = self.cluster_arr[cid]
                arr = m_arr[~self.dormant_mask[m_arr]] if self._n_dormant > 0 else m_arr
                if arr.size > 0:
                    lbl_parts.append(arr)
        if lbl_parts:
            idx = np.concatenate(lbl_parts)
            self._update_missed_or_new_numpy(idx, y_t, n_nz_psi, is_d_psi, pi_hat)
            self._live_labels_trained += int(idx.size)
            if self.cal is not None:
                self.cal.Z = float(self._state_f[SF_CAL_Z])
                self.cal.advance_clock()
                self.cal.add_subset(idx, self._g_buf[idx], y_t)
                self._state_f[SF_CAL_Z] = self.cal.Z
        if record_metrics and not ungated:
            n_hit = sum(1 for s in pos_slots if self._adm_buf[s] == 1)
            self._true_cluster_count += len(pos_slots)
            self._activation_missed_clusters += len(pos_slots) - n_hit
            self._false_positive_activated_clusters += int(self._adm_buf.sum()) - n_hit
            self._br_missed_labels += missed_cnt
        return len(pos_slots)

    # ------------------------------------------------------------------
    # Structural Adaptation & CSR Partition Management
    # ------------------------------------------------------------------
    def _maybe_adapt_partition(self, n_alarm_struct: int, n_bad_adm: int, t_idx: int, sample_index: int) -> None:
        cfg = self.config
        global_alarm = False
        q_t_cut = t_idx
        local_alarms: List[int] = []

        if self.has_partitioned and self.adaptive:
            if n_bad_adm > 0:
                for i in range(n_bad_adm):
                    s = int(self._drift_i[DI_TCH, i])
                    cid = self._multi_cids[s]
                    if t_idx >= self._local_noop_until.get(cid, 0):
                        local_alarms.append(cid)
            if n_alarm_struct > 0:
                di = self._drift_i
                for fi in range(n_alarm_struct):
                    col = int(di[DI_FIDX, fi])
                    if col == self.L + 1:
                        if (t_idx - self.t_last_full) >= (cfg.T_R // 2):
                            global_alarm, q_t_cut = True, int(di[DI_TCUT, fi])
                    elif col >= self.L + 2:
                        sl = col - (self.L + 2)
                        if sl < len(self._multi_cids):
                            cid = self._multi_cids[sl]
                            if cid not in local_alarms and t_idx >= self._local_noop_until.get(cid, 0):
                                local_alarms.append(cid)

        if not self.has_partitioned:
            if not self._init_attempted:
                if sample_index >= cfg.T_init:
                    init_due = True
                elif self.n_multi_obs >= cfg.n_init:
                    init_due = int((self.cooc.N_tilde >= self.cooc.n_c * float(self._state_f[SF_COOC_Z])).sum()) >= 4
                else:
                    init_due = False
            else:
                init_due = self.adaptive and ((t_idx - self.t_last_full) >= cfg.T_R)
        else:
            init_due = False

        per_lim = (
            min(cfg.T_R, max(500, self.L))
            if (self._last_part_dormant - self._n_dormant) >= max(16, int(0.15 * self.L))
            else self._T_R_periodic
        )
        followup_due = self.has_partitioned and self.adaptive and self.followup_recheck_step is not None and t_idx >= self.followup_recheck_step
        periodic_due = self.has_partitioned and self.adaptive and ((t_idx - self.t_last_full) >= per_lim)
        full_due = init_due or global_alarm or followup_due or periodic_due
        if not (full_due or local_alarms):
            if (not self.has_partitioned) and (not self._init_attempted):
                self._next_adapt_t = min(cfg.T_init - 1, t_idx + 16)
            else:
                self._refresh_next_adapt_t()
            return

        self._sync_cooc_from_state()
        _, N_now, pi_now = self.cooc.marginals()
        if full_due:
            if global_alarm and (t_idx - self.t_last_q_snap) >= (cfg.T_R // 2):
                post_cut_recs = self._ring_post_cut_labels(q_t_cut)
                self.cooc.apply_precut_decay_snap(post_cut_recs, t_idx, factor=4.0)
                self._sync_state_from_cooc()
                self.t_last_q_snap = t_idx
                _, N_now, pi_now = self.cooc.marginals()

            trig = "initial" if init_due else ("global" if global_alarm else ("followup" if followup_due else "periodic"))
            if followup_due:
                self.followup_recheck_step = None

            V_t, indptr, indices, weights = self.cooc.build_csr_graph()
            prev_list = [self.cluster_members[cid] for cid in self._ordered_cids]
            P_comm_prop, q_prop, q_prev = sparse_warm_louvain_from_csr(
                V_t, indptr, indices, weights, prev_list, m_max=cfg.m_max, resolution=cfg.louvain_resolution, seed=cfg.random_state
            )
            delta_q = q_prop - q_prev
            accept = (init_due and q_prop > cfg.Q_min) or (not init_due and delta_q > cfg.delta_Q_min) or ((global_alarm or followup_due) and delta_q > cfg.delta_Q_drift)
            if accept:
                P_comm, self.followup_recheck_step = P_comm_prop, None
            else:
                if global_alarm and self.followup_recheck_step is None:
                    self.followup_recheck_step = t_idx + 300
                if (
                    (not init_due)
                    and self.has_partitioned
                    and (not self.random_groups)
                    and (self._last_part_dormant - self._n_dormant) < max(4, int(0.05 * self.L))
                    and abs(len(V_t) - self._last_part_nV) < max(4, int(0.05 * self.L))
                ):
                    self.t_last_full = t_idx
                    self._refresh_next_adapt_t()
                    self._record_trigger_event(sample_index, trig, False)
                    return
                V_set = set(V_t)
                P_comm, cov = [], set()
                for c in prev_list:
                    sub = [e for e in c if e in V_set]
                    if sub:
                        P_comm.append(sub)
                        cov.update(sub)
                for e in V_t:
                    if e not in cov:
                        P_comm.append([e])

            comm_multi = [c for c in P_comm if len(c) >= 2]
            in_V = set(V_t)
            s_obs = [e for e in range(self.L) if (not self.dormant_mask[e]) and (e not in in_V)] + [c[0] for c in P_comm if len(c) == 1]
            dorm_sings = [[e] for e in self.dormant_mask.nonzero()[0].tolist()]
            P_buck, buck_kinds = self._bucket_singletons(s_obs, N_now, pi_now)
            P_prop = comm_multi + P_buck + dorm_sings
            prop_kinds = ["community"] * len(comm_multi) + buck_kinds + ["singleton"] * len(dorm_sings)

            if self.random_groups:
                sizes = [len(c) for c in P_prop]
                perm_r = self.rng.permutation(self.L).tolist()
                P_prop, pos_p = [], 0
                for sz in sizes:
                    P_prop.append(sorted(perm_r[pos_p : pos_p + sz]))
                    pos_p += sz
                prop_kinds = ["community" if len(c) >= 2 else "singleton" for c in P_prop]

            p_changed = self._install_partition(P_prop, prop_kinds, pi_now)
            if p_changed or init_due:
                self._last_part_dormant = self._n_dormant
                self._last_part_nV = len(V_t)
            if init_due:
                self._init_attempted = True
                if self.has_partitioned and self._t_init is None:
                    self._t_init = sample_index
            self.t_last_full = t_idx
            self._refresh_next_adapt_t()
            self._record_trigger_event(sample_index, trig, p_changed)
        else:
            P_prop, prop_kinds = [], []
            alarm_set = set(local_alarms)
            for cid in self._ordered_cids:
                members = self.cluster_members[cid]
                k_old = self.cluster_kind.get(cid, "community")
                if cid not in alarm_set:
                    P_prop.append(members)
                    prop_kinds.append(k_old)
                elif k_old == "bucket":
                    for ell in members:
                        P_prop.append([ell])
                        prop_kinds.append("singleton")
                else:
                    nodes_s, indp_s, indi_s, w_s = self.cooc.subgraph_csr(members, min_edge=0.02)
                    parts = local_louvain_split_csr(nodes_s, indp_s, indi_s, w_s, resolution=cfg.louvain_resolution)
                    if len(parts) <= 1:
                        self._local_noop_until[cid] = t_idx + cfg.T_R
                    for sc in parts:
                        P_prop.append(sc)
                        prop_kinds.append("community" if len(sc) >= 2 else "singleton")
            old_cids_before_split = set(self.cluster_members.keys())
            p_changed = self._install_partition(P_prop, prop_kinds, pi_now)
            if p_changed:
                for new_cid in self._multi_cids:
                    if new_cid not in old_cids_before_split:
                        self._local_noop_until[new_cid] = t_idx + cfg.T_R
            self._record_trigger_event(sample_index, "local", p_changed)

    # ------------------------------------------------------------------
    # Full Diagnostics
    # ------------------------------------------------------------------
    def diagnostics(self) -> Dict[str, Any]:
        label_denom = max(1, self._true_label_count)
        cluster_denom = max(1, self._true_cluster_count)
        n_live = max(1, self._metric_samples)
        if self._step_times_ms:
            arr_ms = np.asarray(self._step_times_ms, dtype=np.float64)
            mean_ms, p99_ms, max_ms = float(arr_ms.mean()), float(np.percentile(arr_ms, 99)), float(arr_ms.max())
        else:
            mean_ms = p99_ms = max_ms = 0.0

        mean_beta_fm = float(self._fm_beta[: self._fm_slots_count].mean()) if (self.fm_P_T is not None and self._fm_slots_count > 0) else 0.0
        final_r_t = (int(self._state_i[SI_EB_RT]) if self.config.use_eb_rt else self.v1_r_t) if (self.has_partitioned and self.gating_enabled) else 0
        n_comm = sum(1 for c in self._multi_cids if self.cluster_kind.get(c) == "community")
        n_buck = sum(1 for c in self._multi_cids if self.cluster_kind.get(c) == "bucket")
        cal_diag = self.cal.diagnostics() if self.cal is not None else {
            "mode": "none", "grid_size": 0, "history_size": 0, "history_capacity": 0,
            "partition_resets": 0, "optimization_attempts": 0, "successful_updates": 0,
            "mean_threshold": float(self.config.default_theta),
        }
        sparse_edges = (
            int(np.count_nonzero(self.cooc.D_mat))
            if self.cooc.use_dense_pairs
            else (int(self.cooc.ht_count) if self.cooc.ht_keys.size > 0 else len(self.cooc.D_tilde))
        )

        return _json_safe({
            "architecture_version": self.ARCHITECTURE_VERSION,
            "partition": [list(c) for c in self._partition_tuple],
            "partition_changes": int(self._partition_changes),
            "structural_drifts": int(self._structural_drifts),
            "adwin_drifts": int(self._drift_events),
            "v2": {
                "opt_mode": self.config.opt_mode, "cal_mode": self.config.cal_mode, "drift_mode": self.config.drift_mode,
                "use_mech_a1": bool(self.use_mech_a1), "use_mech_a2": bool(self.use_mech_a2),
                "use_diag_quad": bool(self.use_diag_quad), "fm_rank": int(self.fm_rank),
                "mean_beta_fm": mean_beta_fm, "gating_enabled_final": bool(self.gating_enabled),
                "has_partitioned": bool(self.has_partitioned), "t_init": self._t_init,
                "pct_stream_partitioned": self._partitioned_steps / n_live,
                "pct_stream_gated": self._gated_steps / n_live,
                "final_r_t": int(final_r_t),
                "unique_topr_per_step": self._unique_topr_admissions / max(1, self._gated_steps),
                "n_communities_final": int(n_comm), "n_buckets_final": int(n_buck),
                "n_singletons_final": len(self._single_cids), "n_dormant_final": int(self._n_dormant),
                "sparse_cooc_edges_final": sparse_edges, "kappa_adm_final": float(self.kappa_adm),
                "mean_step_ms": mean_ms, "p99_step_ms": p99_ms, "max_step_ms": max_ms,
            },
            "adwin": {
                "enabled": self.config.drift_mode != "none", "backend": "adwin_v2_f1",
                "signal": "cluster_local_f1" if self.config.drift_mode == "local_f1" else self.config.drift_mode,
                "delta": float(self.config.delta_drift), "clock": int(self.config.adwin_clock),
                "drifts": int(self._drift_events), "local_resets": int(self._local_drift_resets),
                "global_resets": int(self._global_drift_resets),
                "clusters_reset_total": int(self._drift_clusters_reset_total),
                "retrains": int(self._drift_events),
                "response_scope": "cluster_local_chronological_replay" if self.config.drift_mode == "local_f1" else "global_chronological_replay",
                "last_drift_sample": self._last_drift_sample,
                "window_width": int(self._drift_i[DI_WWID, self.L]) if self.config.drift_mode != "none" else 0,
                "estimation": (
                    float(self._drift_f[DF_WTOT, self.L]) / int(self._drift_i[DI_WWID, self.L])
                    if (self.config.drift_mode != "none" and int(self._drift_i[DI_WWID, self.L]) > 0)
                    else 0.0
                ),
                "replay_buffer_size": int(self._state_i[SI_RLEN]), "last_replay_size": int(self._last_replay_size),
                "replayed_samples": int(self._replayed_samples),
                "replayed_activators_scored": int(self._replayed_activators_scored),
                "replayed_labels_scored": int(self._replayed_labels_scored),
                "replayed_activator_updates": int(self._replayed_activator_updates),
                "replayed_label_updates": int(self._replayed_label_updates),
                "event_history": list(self._adwin_history),
            },
            "partition_manager": {
                "trigger_fire_counts": dict(self._trigger_fire_counts),
                "noop_recluster_counts": dict(self._noop_recluster_counts),
                "trigger_fire_history": list(self._trigger_fire_history),
                "trigger_fire_history_truncated": sum(self._trigger_fire_counts.values()) > len(self._trigger_fire_history),
                "trigger_watch": {"start_sample": self._trigger_watch_start, "first_fire": self._trigger_watch_first},
            },
            "thresholds": cal_diag,
            "error_decomposition": {
                "prequential_samples": int(self._metric_samples),
                "true_labels": int(self._true_label_count), "true_active_clusters": int(self._true_cluster_count),
                "missed_labels": int(self._missed_labels),
                "activation_missed_labels": int(self._activation_missed_labels),
                "br_missed_labels": int(self._br_missed_labels),
                "activation_missed_clusters": int(self._activation_missed_clusters),
                "false_positive_activated_clusters": int(self._false_positive_activated_clusters),
                "label_miss_rate": self._missed_labels / label_denom,
                "activation_label_miss_rate": self._activation_missed_labels / label_denom,
                "br_label_miss_rate": self._br_missed_labels / label_denom,
                "activation_cluster_miss_rate": self._activation_missed_clusters / cluster_denom,
                "gate_recall_cluster": 1.0 - (self._activation_missed_clusters / cluster_denom),
                "gate_recall_label": 1.0 - (self._activation_missed_labels / label_denom),
            },
            "compute": {
                "live_activators_scored": int(self._live_activators_scored),
                "live_labels_scored": int(self._live_labels_scored),
                "live_activators_trained": int(self._live_activators_trained),
                "live_labels_trained": int(self._live_labels_trained),
                "activators_scored": int(self._live_activators_scored + self._replayed_activators_scored),
                "activators_trained": int(self._live_activators_trained + self._replayed_activator_updates),
                "labels_scored": int(self._live_labels_scored + self._replayed_labels_scored),
                "labels_trained": int(self._live_labels_trained + self._replayed_label_updates),
                "adwin_replayed_samples": int(self._replayed_samples),
                "adwin_replayed_activators_scored": int(self._replayed_activators_scored),
                "adwin_replayed_labels_scored": int(self._replayed_labels_scored),
                "adwin_replayed_activator_updates": int(self._replayed_activator_updates),
                "adwin_replayed_label_updates": int(self._replayed_label_updates),
                "live_flat_scoring_equivalent": int(self._metric_samples * self.L),
                "flat_scoring_equivalent": int((self._metric_samples + self._replayed_samples) * self.L),
                "flat_training_equivalent": int((self.samples_seen - self._global_drift_resets + self._replayed_samples) * self.L),
            },
            "partition_event_history": list(self._event_history),
        })


__all__ = ["CLASP", "CLASPConfig", "PredictionTrace", "flat_br_config"]
