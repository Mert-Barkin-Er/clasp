"""Fused Numba-compiled hot-path kernels shared fairly by CLASP v2 and BR.

Uses packed 2D state blocks so each prequential step executes in 2 Numba calls:
  1. ``step_predict_nb``: finiteness + RMS scaling + diag_quad + ungated/gated predict
  2. ``step_learn_nb``: y validation + local-F1 + in-kernel ADWIN + weight update +
     scaler + co-occurrence + EB gate width + admission monitor
Plus compiled FM (``fm_apply_nb``, ``fm_update_full_nb``), local drift replay
(``single_cluster_replay_nb``), CSR Louvain, and Numba k-means++.
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit

# ---------------------------------------------------------------------------
# Packed 2D state row indices (single source of truth shared with clasp_model)
# ---------------------------------------------------------------------------
LF_ALPHA, LF_Z, LF_G, LF_B, LF_ASH, LF_GSH = 0, 1, 2, 3, 4, 5
LF_DOTS, LF_ZLIN, LF_PRAW, LF_GSCORE, LF_STEP, LF_NTILDE, LF_THETA = 6, 7, 8, 9, 10, 11, 12
N_LF = 13

LI_PERM, LI_L2ORD, LI_PRED, LI_POS, LI_RPOS, LI_L2SLOT, LI_INVPERM = 0, 1, 2, 3, 4, 5, 6
N_LI = 7

LB_DORM, LB_YHAT, LB_AWAK = 0, 1, 2
N_LB = 3

AF_ALPHA, AF_Z, AF_G, AF_XI, AF_WPOS, AF_LW, AF_HLW = 0, 1, 2, 3, 4, 5, 6
AF_PI, AF_ADM, AF_STRN, AF_UDEB, AF_UGAT = 7, 8, 9, 10, 11
AF_MW1, AF_MW2, AF_MWV, AF_ASTEP, AF_MSIZE = 12, 13, 14, 15, 16
N_AF = 17

AI_AGE, AI_MOBS, AI_ADMS, AI_POSS, AI_SP0, AI_SP1 = 0, 1, 2, 3, 4, 5
N_AI = 6

AB_COMM, AB_ADM, AB_PICK, AB_POSC = 0, 1, 2, 3
N_AB = 4

DF_EF, DF_ES, DF_ABS, DF_ABV, DF_ABT, DF_WTOT, DF_WVAR = 0, 1, 2, 3, 4, 5, 6
N_DF = 7

DI_DEN, DI_TP, DI_PCNT, DI_TCH, DI_NA, DI_ABN, DI_NB, DI_WWID, DI_FIDX, DI_TCUT = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
N_DI = 10
ADW_CAP = 40

# state_f / state_i indices
SF_SCAL_Z, SF_SCAL_G, SF_SCAL_FL, SF_SCAL_CL = 0, 1, 2, 3
SF_CAL_Z, SF_CAL_G = 4, 5
SF_COOC_Z, SF_COOC_G, SF_COOC_W = 6, 7, 8
SF_EB_Z, SF_EB_W1, SF_EB_W2, SF_EB_G, SF_EB_Q, SF_EB_LT = 9, 10, 11, 12, 13, 14
SF_DENS_EMA = 15
N_SF = 16

SI_EB_NM, SI_EB_CAP, SI_EB_OBS, SI_EB_RT, SI_EB_KAP = 0, 1, 2, 3, 4
SI_ADM_TICK, SI_CHK_INT, SI_NK, SI_NDORM, SI_NAW, SI_TIDX, SI_NPRED, SI_NPOSK, SI_RHEAD, SI_RLEN = (
    5, 6, 7, 8, 9, 10, 11, 12, 13, 14
)
N_SI = 15

# fparams / iparams indices
FP_LRA, FP_LRL, FP_L2, FP_BETA, FP_EPS, FP_MUSH, FP_LTAUG, FP_MONG, FP_MONG2, FP_DLTLOC, FP_DLTDRF, FP_DLTMAR = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
)
N_FP = 12

IP_OPT, IP_LOSS, IP_BURN, IP_RCUR, IP_SSTART, IP_SEND, IP_FLAGS, IP_GBINS, IP_DRIFT = 0, 1, 2, 3, 4, 5, 6, 7, 8
N_IP = 9

# Bitmask flags in iparams[IP_FLAGS]
FL_USE_TAUG = 1
FL_USE_TOPR = 2
FL_ACT_POSW = 4
FL_MECH_A1 = 8
FL_COUPLED = 16
FL_DO_CAL = 32
FL_MULTI_DORM = 64
FL_ADM_ONLY_S1 = 128
FL_DO_EMA_MON = 256
FL_DIAG_QUAD = 512
FL_CHECK_DQ = 1024
FL_GATED = 2048
FL_DENSE = 4096
FL_DO_SCALER = 8192
FL_DO_COOC = 16384
FL_DENSE_PAIRS = 32768
FL_TRACK_PAIRS = 65536
FL_DO_EB = 131072
FL_DO_STRUCT = 262144
FL_DO_MISS_MON = 524288
FL_FAST_UPD = 1048576


# ---------------------------------------------------------------------------
# Inlined scalar primitives & in-kernel ADWINV2
# ---------------------------------------------------------------------------
@njit(cache=True, inline="always")
def _sig(z: float) -> float:
    return 1.0 if z > 30.0 else (0.0 if z < -30.0 else 1.0 / (1.0 + math.exp(-z)))


@njit(cache=True, inline="always")
def _cb_wpos(pi_val: float) -> float:
    p = 1e-4 if pi_val < 1e-4 else (0.99 if pi_val > 0.99 else pi_val)
    w = (1.0 - p) / p
    return 1.0 if w < 1.0 else (10.0 if w > 10.0 else w)


@njit(cache=True, inline="always")
def _loss_grad(p_raw: float, y_val: int, loss_mode: int, w_pos: float) -> float:
    if loss_mode == 0:
        return p_raw - y_val
    if loss_mode == 1:
        return w_pos * (p_raw - 1.0) if y_val == 1 else p_raw
    return (p_raw - 1.0) if y_val == 1 else (p_raw * p_raw) * p_raw


@njit(cache=True, inline="always")
def _cal_add(H_pos: np.ndarray, H_neg: np.ndarray, G_bins: int, cal_Z: float, ell: int, score: float, y_val: int) -> None:
    b_idx = int(score * 20.0 + 1e-12)
    b_idx = 0 if b_idx < 0 else (G_bins if b_idx > G_bins else b_idx)
    if y_val == 1:
        H_pos[ell, b_idx] += cal_Z
    elif b_idx >= 1:
        H_neg[ell, b_idx] += cal_Z


@njit(cache=True, inline="always")
def _step_row(arr: np.ndarray, r_al: int, r_z: int, r_g: int, i: int, g: float, lr: float, decay: float, inv_beta: float, eps_opt: float, mean_sq: float, opt_id: int) -> tuple[float, float]:
    al = arr[r_al, i] * decay
    if opt_id == 0:
        zv = arr[r_z, i] * inv_beta
        gv = arr[r_g, i]
        if zv > 1e11:
            gv /= zv
            zv = 1.0
        gv += zv * (g * g * mean_sq)
        arr[r_z, i] = zv
        arr[r_g, i] = gv
        return al, (lr / (al * math.sqrt(gv / zv + eps_opt))) * g
    return al, (lr / al) * g


@njit(cache=True)
def _adwin_push_and_check(
    adw_b: np.ndarray, drift_f: np.ndarray, drift_i: np.ndarray,
    col: int, val: float, t_idx: int, chk_int: int, delta_use: float, delta_drift: float,
) -> tuple[int, int]:
    """Exact in-kernel ADWINV2 update + exponential histogram compression + cut check."""
    bn_i = drift_i[DI_ABN, col]
    if bn_i == 0:
        drift_i[DI_ABN, col] = 1
        drift_f[DF_ABS, col] = val
        drift_f[DF_ABV, col] = 0.0
        drift_f[DF_ABT, col] = float(t_idx)
        return 0, t_idx
    d_b = val - (drift_f[DF_ABS, col] / bn_i)
    drift_f[DF_ABV, col] += (bn_i / (bn_i + 1.0)) * d_b * d_b
    drift_f[DF_ABS, col] += val
    bn_i += 1
    drift_i[DI_ABN, col] = bn_i
    if bn_i < chk_int:
        return 0, t_idx

    # Flush completed block into exponential histogram
    bn = float(bn_i)
    bs = drift_f[DF_ABS, col]
    bv = drift_f[DF_ABV, col]
    bt = drift_f[DF_ABT, col]
    drift_i[DI_ABN, col] = 0
    drift_f[DF_ABS, col] = 0.0
    drift_f[DF_ABV, col] = 0.0

    w = float(drift_i[DI_WWID, col])
    if w > 0.0:
        n_tot = w + bn
        diff0 = (drift_f[DF_WTOT, col] / w) - (bs / bn)
        drift_f[DF_WVAR, col] += bv + (w * bn / n_tot) * diff0 * diff0
        drift_i[DI_WWID, col] = int(round(n_tot))
        drift_f[DF_WTOT, col] += bs
    else:
        drift_i[DI_WWID, col] = bn_i
        drift_f[DF_WTOT, col] = bs
        drift_f[DF_WVAR, col] = bv

    nb = drift_i[DI_NB, col]
    if nb >= ADW_CAP:
        # Merge two oldest buckets to maintain fixed capacity
        n1, s1, v1, t1 = adw_b[col, nb - 2, 0], adw_b[col, nb - 2, 1], adw_b[col, nb - 2, 2], adw_b[col, nb - 2, 3]
        n2, s2, v2, t2 = adw_b[col, nb - 1, 0], adw_b[col, nb - 1, 1], adw_b[col, nb - 1, 2], adw_b[col, nb - 1, 3]
        nm = n1 + n2
        dm = (s1 / n1) - (s2 / n2)
        adw_b[col, nb - 2, 0] = nm
        adw_b[col, nb - 2, 1] = s1 + s2
        adw_b[col, nb - 2, 2] = v1 + v2 + (n1 * n2 / nm) * dm * dm
        adw_b[col, nb - 2, 3] = t1 if t1 < t2 else t2
        nb -= 1

    for k in range(nb, 0, -1):
        adw_b[col, k, 0] = adw_b[col, k - 1, 0]
        adw_b[col, k, 1] = adw_b[col, k - 1, 1]
        adw_b[col, k, 2] = adw_b[col, k - 1, 2]
        adw_b[col, k, 3] = adw_b[col, k - 1, 3]
    adw_b[col, 0, 0] = bn
    adw_b[col, 0, 1] = bs
    adw_b[col, 0, 2] = bv
    adw_b[col, 0, 3] = bt
    nb += 1

    # Compress buckets (max_buckets = 5)
    i = 0
    while i < nb:
        sz = adw_b[col, i, 0]
        j = i + 1
        while j < nb and adw_b[col, j, 0] == sz:
            j += 1
        if (j - i) > 5:
            n1, s1, v1, t1 = adw_b[col, j - 2, 0], adw_b[col, j - 2, 1], adw_b[col, j - 2, 2], adw_b[col, j - 2, 3]
            n2, s2, v2, t2 = adw_b[col, j - 1, 0], adw_b[col, j - 1, 1], adw_b[col, j - 1, 2], adw_b[col, j - 1, 3]
            nm = n1 + n2
            dm = (s1 / n1) - (s2 / n2)
            adw_b[col, j - 2, 0] = nm
            adw_b[col, j - 2, 1] = s1 + s2
            adw_b[col, j - 2, 2] = v1 + v2 + (n1 * n2 / nm) * dm * dm
            adw_b[col, j - 2, 3] = t1 if t1 < t2 else t2
            for k in range(j - 1, nb - 1):
                adw_b[col, k, 0] = adw_b[col, k + 1, 0]
                adw_b[col, k, 1] = adw_b[col, k + 1, 1]
                adw_b[col, k, 2] = adw_b[col, k + 1, 2]
                adw_b[col, k, 3] = adw_b[col, k + 1, 3]
            nb -= 1
            i = j - 2
        else:
            break
    drift_i[DI_NB, col] = nb

    # Bernstein cut check (require >=2 blocks on each side when check_interval >= 32)
    min_sw = float(2 * chk_int) if chk_int >= 32 else 10.0
    min_tot = int(2.0 * min_sw)
    alarm = 0
    t_cut = t_idx
    while drift_i[DI_WWID, col] >= min_tot and nb >= 2:
        cut_found = False
        n_old = 0.0
        s_old = 0.0
        n_tot = float(drift_i[DI_WWID, col])
        n_new = n_tot
        s_new = drift_f[DF_WTOT, col]
        var_tot = drift_f[DF_WVAR, col] / (n_tot if n_tot > 1.0 else 1.0)
        if var_tot < 0.0:
            var_tot = 0.0
        ln_n = math.log(n_tot + 1.0)
        delta_eff = delta_use / (ln_n if ln_n > 1.0 else 1.0)
        log_term = math.log(2.0 / (delta_eff if delta_eff > 1e-12 else 1e-12))

        for idx in range(nb - 1, 0, -1):
            bn_k = adw_b[col, idx, 0]
            bs_k = adw_b[col, idx, 1]
            n_old += bn_k
            s_old += bs_k
            n_new -= bn_k
            s_new -= bs_k
            if n_old < min_sw or n_new < min_sw:
                continue
            m = (n_old * n_new) / (n_old + n_new)
            eps_cut = math.sqrt((2.0 / m) * var_tot * log_term) + (2.0 / (3.0 * m)) * log_term
            diff = (s_new / n_new) - (s_old / n_old)
            if abs(diff) > eps_cut:
                nb = idx
                drift_i[DI_NB, col] = nb
                n_acc = s_acc = v_acc = 0.0
                min_t = float(t_idx)
                for k in range(nb):
                    bk_n, bk_s, bk_v, bk_t = adw_b[col, k, 0], adw_b[col, k, 1], adw_b[col, k, 2], adw_b[col, k, 3]
                    if k == 0:
                        n_acc, s_acc, v_acc, min_t = bk_n, bk_s, bk_v, bk_t
                    else:
                        nt = n_acc + bk_n
                        dd = (s_acc / n_acc) - (bk_s / bk_n)
                        v_acc += bk_v + (n_acc * bk_n / nt) * dd * dd
                        n_acc = nt
                        s_acc += bk_s
                        if bk_t < min_t:
                            min_t = bk_t
                drift_i[DI_WWID, col] = int(round(n_acc))
                drift_f[DF_WTOT, col] = s_acc
                drift_f[DF_WVAR, col] = v_acc if v_acc > 0.0 else 0.0
                if diff > (eps_cut if eps_cut > delta_drift else delta_drift):
                    alarm = 1
                    t_cut = int(min_t) if nb > 0 else t_idx
                cut_found = True
                break
        if not cut_found:
            break
    return alarm, t_cut


# ---------------------------------------------------------------------------
# 1. Transform (fastmath=False for strict isnan/isinf checks)
# ---------------------------------------------------------------------------
@njit(cache=True)
def transform_and_psi_nb(
    x: np.ndarray, scaler_f: np.ndarray, feat_f: np.ndarray, feat_i: np.ndarray,
    clip: float, use_dq: bool, check_dq: bool,
) -> tuple[int, int, int]:
    d = x.shape[0]
    n_nz = 0
    dq_cont = 0
    for f in range(d):
        xf = x[f]
        if math.isnan(xf) or math.isinf(xf):
            return -1, 0, 0
        if xf != 0.0:
            v = xf * scaler_f[0, f]
            v = clip if v > clip else (-clip if v < -clip else v)
            feat_f[0, f] = v
            feat_i[0, n_nz] = f
            feat_f[2, n_nz] = v
            n_nz += 1
            if check_dq and abs(xf) > 1e-9 and abs(xf - 1.0) > 1e-9:
                dq_cont += 1
        else:
            feat_f[0, f] = 0.0
    if not use_dq:
        return n_nz, n_nz, dq_cont
    if n_nz == d:
        for f in range(d):
            v = feat_f[0, f]
            q = v * v - 1.0
            feat_f[1, f] = v
            feat_f[1, d + f] = 5.0 if q > 5.0 else (-5.0 if q < -5.0 else q)
        return n_nz, 2 * d, dq_cont
    for f in range(2 * d):
        feat_f[1, f] = 0.0
    for i in range(n_nz):
        f = feat_i[0, i]
        v = feat_f[2, i]
        q = v * v - 1.0
        q = 5.0 if q > 5.0 else (-5.0 if q < -5.0 else q)
        feat_f[1, f] = v
        feat_f[1, d + f] = q
        feat_i[1, i] = f
        feat_f[3, i] = v
        feat_i[1, n_nz + i] = d + f
        feat_f[3, n_nz + i] = q
    return n_nz, 2 * n_nz, dq_cont


@njit(cache=True, fastmath=True)
def scaler_update_nb(x: np.ndarray, feat_i: np.ndarray, n_nz: int, scaler_f: np.ndarray, state_f: np.ndarray) -> None:
    g = state_f[SF_SCAL_G]
    z = state_f[SF_SCAL_Z]
    if g < 1.0:
        z /= g
        if z > 1e100:
            inv = 1.0 / z
            for f in range(x.shape[0]):
                scaler_f[1, f] *= inv
                scaler_f[2, f] *= inv
            z = 1.0
        state_f[SF_SCAL_Z] = z
    if n_nz == 0:
        return
    floor = state_f[SF_SCAL_FL]
    d = x.shape[0]
    if n_nz == d:
        for f in range(d):
            xf = x[f]
            cn = scaler_f[1, f] + z
            vn = scaler_f[2, f] + z * (xf * xf)
            scaler_f[1, f] = cn
            scaler_f[2, f] = vn
            rms = math.sqrt(vn / (cn if cn > z else z)) if vn > 0.0 else 0.0
            scaler_f[0, f] = 1.0 / (rms if rms > floor else floor)
    else:
        for i in range(n_nz):
            f = feat_i[0, i]
            xf = x[f]
            cn = scaler_f[1, f] + z
            vn = scaler_f[2, f] + z * (xf * xf)
            scaler_f[1, f] = cn
            scaler_f[2, f] = vn
            rms = math.sqrt(vn / (cn if cn > z else z)) if vn > 0.0 else 0.0
            scaler_f[0, f] = 1.0 / (rms if rms > floor else floor)


# ---------------------------------------------------------------------------
# 2. Fused Step Predict (single-pass sparse V_T + NEON FMA dense V_R!)
# ---------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _predict_ungated_inner(
    V_R: np.ndarray, V_T: np.ndarray, feat_f: np.ndarray, feat_i: np.ndarray,
    n_nz_psi: int, is_dense: bool, use_dq: bool, n_dormant: int, loss_mode: int,
    lbl_f: np.ndarray, lbl_i: np.ndarray, lbl_b: np.ndarray, pi_hat: np.ndarray,
) -> tuple[int, int]:
    L = lbl_f.shape[1]
    r_psi = 1 if use_dq else 0
    r_nz = 3 if use_dq else 2
    r_idx = 1 if use_dq else 0
    n_scored = 0
    n_pred = 0
    if not is_dense:
        for p in range(L):
            lbl_f[LF_DOTS, p] = 0.0
        for i in range(n_nz_psi):
            f = feat_i[r_idx, i]
            v = feat_f[r_nz, i]
            for p in range(L):
                lbl_f[LF_DOTS, p] += v * V_T[f, p]
    d = V_R.shape[1] if is_dense else 0
    for p in range(L):
        ell = lbl_i[LI_PERM, p]
        if n_dormant > 0 and lbl_b[LB_DORM, ell] != 0:
            lbl_f[LF_GSCORE, ell] = 0.0
            lbl_b[LB_YHAT, ell] = 0
            continue
        if is_dense:
            dot = 0.0
            if n_nz_psi > 0:
                for f in range(d):
                    dot += V_R[p, f] * feat_f[r_psi, f]
        else:
            dot = lbl_f[LF_DOTS, p]
        z = lbl_f[LF_ALPHA, ell] * dot + lbl_f[LF_B, ell]
        lbl_f[LF_ZLIN, ell] = z
        pr = _sig(z)
        lbl_f[LF_PRAW, ell] = pr
        po = _sig(z - math.log(_cb_wpos(pi_hat[ell]))) if loss_mode == 1 else pr
        lbl_f[LF_GSCORE, ell] = po
        if po >= lbl_f[LF_THETA, ell]:
            lbl_b[LB_YHAT, ell] = 1
            lbl_i[LI_PRED, n_pred] = ell
            n_pred += 1
        else:
            lbl_b[LB_YHAT, ell] = 0
        n_scored += 1
    return n_scored, n_pred


@njit(cache=True, fastmath=True)
def _predict_gated_inner(
    V_R: np.ndarray, V_T: np.ndarray, act_W_R: np.ndarray, act_W_T: np.ndarray,
    feat_f: np.ndarray, feat_i: np.ndarray, n_nz_phi: int, n_nz_psi: int,
    lbl_f: np.ndarray, lbl_i: np.ndarray, lbl_b: np.ndarray,
    act_f: np.ndarray, act_i: np.ndarray, act_b: np.ndarray,
    cl_offsets: np.ndarray, stage1_out: np.ndarray, pi_hat: np.ndarray,
    fparams: np.ndarray, iparams: np.ndarray,
) -> tuple[int, int, int, int]:
    fl = int(iparams[IP_FLAGS])
    is_dense = (fl & FL_DENSE) != 0
    use_dq = (fl & FL_DIAG_QUAD) != 0
    use_tau_g = (fl & FL_USE_TAUG) != 0
    use_top_r = (fl & FL_USE_TOPR) != 0
    act_pos_w = (fl & FL_ACT_POSW) != 0
    use_a1 = (fl & FL_MECH_A1) != 0
    coupled = (fl & FL_COUPLED) != 0
    multi_has_dorm = (fl & FL_MULTI_DORM) != 0
    logit_tau_g = fparams[FP_LTAUG]
    loss_mode = int(iparams[IP_LOSS])
    burn_in = int(iparams[IP_BURN])
    r_cur = int(iparams[IP_RCUR])
    sing_start = int(iparams[IP_SSTART])
    sing_end = int(iparams[IP_SEND])

    L = lbl_f.shape[1]
    n_m = act_f.shape[1]
    unique_topr = 0
    n_adm = 0
    r_psi = 1 if use_dq else 0
    r_nz = 3 if use_dq else 2
    r_idx = 1 if use_dq else 0

    if n_m > 0:
        if n_nz_phi == 0:
            for s in range(n_m):
                lbl_f[LF_DOTS, s] = 0.0
        elif is_dense:
            d_raw = act_W_R.shape[1]
            for s in range(n_m):
                dot = 0.0
                for f in range(d_raw):
                    dot += act_W_R[s, f] * feat_f[0, f]
                lbl_f[LF_DOTS, s] = dot
        else:
            for s in range(n_m):
                lbl_f[LF_DOTS, s] = 0.0
            for i in range(n_nz_phi):
                f = feat_i[0, i]
                v = feat_f[2, i]
                for s in range(n_m):
                    lbl_f[LF_DOTS, s] += v * act_W_T[f, s]

        for s in range(n_m):
            u = act_f[AF_ALPHA, s] * lbl_f[LF_DOTS, s] + act_f[AF_XI, s]
            st = _sig(u)
            act_f[AF_STRN, s] = st
            u_deb = u - act_f[AF_LW, s]
            act_f[AF_UDEB, s] = u_deb
            ug = u_deb if act_pos_w else u
            act_f[AF_UGAT, s] = ug
            stage1_out[s] = _sig(ug) if coupled else st
            act_b[AB_ADM, s] = 1 if ((act_i[AI_AGE, s] < burn_in) or (use_tau_g and ug >= logit_tau_g)) else 0
            act_b[AB_PICK, s] = 0

        if use_top_r and r_cur > 0:
            k_top = r_cur if r_cur < n_m else n_m
            for _ in range(k_top):
                best_s = -1
                best_v = -1e300
                for s in range(n_m):
                    if act_b[AB_PICK, s] == 0 and act_f[AF_UGAT, s] > best_v:
                        best_v = act_f[AF_UGAT, s]
                        best_s = s
                if best_s >= 0:
                    act_b[AB_PICK, best_s] = 1
                    if act_b[AB_ADM, best_s] == 0:
                        act_b[AB_ADM, best_s] = 1
                        unique_topr += 1

        for s in range(n_m):
            if act_b[AB_ADM, s] == 1:
                act_i[AI_ADMS, n_adm] = s
                n_adm += 1

    for k in range(n_m, stage1_out.shape[0]):
        stage1_out[k] = 1.0
    for ell in range(L):
        lbl_f[LF_GSCORE, ell] = 0.0
        lbl_b[LB_YHAT, ell] = 0

    # Single-pass cache-optimal sparse V_T dot with contiguous span merging!
    if not is_dense:
        n_sp = 0
        for ai in range(n_adm):
            s = act_i[AI_ADMS, ai]
            o0 = cl_offsets[s]
            o1 = cl_offsets[s + 1]
            if n_sp > 0 and act_i[AI_SP1, n_sp - 1] == o0:
                act_i[AI_SP1, n_sp - 1] = o1
            else:
                act_i[AI_SP0, n_sp] = o0
                act_i[AI_SP1, n_sp] = o1
                n_sp += 1
        sing_merged = False
        if sing_end > sing_start and n_sp > 0 and act_i[AI_SP1, n_sp - 1] == sing_start:
            act_i[AI_SP1, n_sp - 1] = sing_end
            sing_merged = True
        for sp in range(n_sp):
            p0 = act_i[AI_SP0, sp]
            p1 = act_i[AI_SP1, sp]
            for p in range(p0, p1):
                lbl_f[LF_DOTS, p] = 0.0
        if (not sing_merged) and sing_end > sing_start:
            for p in range(sing_start, sing_end):
                lbl_f[LF_DOTS, p] = 0.0
        for i in range(n_nz_psi):
            f = feat_i[r_idx, i]
            v = feat_f[r_nz, i]
            for sp in range(n_sp):
                p0 = act_i[AI_SP0, sp]
                p1 = act_i[AI_SP1, sp]
                for p in range(p0, p1):
                    lbl_f[LF_DOTS, p] += v * V_T[f, p]
            if (not sing_merged) and sing_end > sing_start:
                for p in range(sing_start, sing_end):
                    lbl_f[LF_DOTS, p] += v * V_T[f, p]

    n_scored = 0
    n_pred = 0
    d_psi = V_R.shape[1] if is_dense else V_T.shape[0]

    for ai in range(n_adm):
        s = act_i[AI_ADMS, ai]
        o0 = cl_offsets[s]
        o1 = cl_offsets[s + 1]
        is_comm = use_a1 and (act_b[AB_COMM, s] != 0)
        h_s = act_f[AF_UDEB, s]
        h_s = 8.0 if h_s > 8.0 else (-8.0 if h_s < -8.0 else h_s)
        sg_s = stage1_out[s]
        for p in range(o0, o1):
            ell = lbl_i[LI_PERM, p]
            if multi_has_dorm and lbl_b[LB_DORM, ell] != 0:
                continue
            if is_dense:
                dot = 0.0
                if n_nz_psi > 0:
                    for f in range(d_psi):
                        dot += V_R[p, f] * feat_f[r_psi, f]
            else:
                dot = lbl_f[LF_DOTS, p]
            z = lbl_f[LF_ALPHA, ell] * dot + lbl_f[LF_B, ell]
            if is_comm:
                z += lbl_f[LF_ASH, ell] * h_s
            lbl_f[LF_ZLIN, ell] = z
            pr = _sig(z)
            lbl_f[LF_PRAW, ell] = pr
            po = _sig(z - math.log(_cb_wpos(pi_hat[ell]))) if loss_mode == 1 else pr
            if coupled:
                po *= sg_s
            lbl_f[LF_GSCORE, ell] = po
            if po >= lbl_f[LF_THETA, ell]:
                lbl_b[LB_YHAT, ell] = 1
                lbl_i[LI_PRED, n_pred] = ell
                n_pred += 1
            n_scored += 1

    for p in range(sing_start, sing_end):
        ell = lbl_i[LI_PERM, p]
        if is_dense:
            dot = 0.0
            if n_nz_psi > 0:
                for f in range(d_psi):
                    dot += V_R[p, f] * feat_f[r_psi, f]
        else:
            dot = lbl_f[LF_DOTS, p]
        z = lbl_f[LF_ALPHA, ell] * dot + lbl_f[LF_B, ell]
        lbl_f[LF_ZLIN, ell] = z
        pr = _sig(z)
        lbl_f[LF_PRAW, ell] = pr
        po = _sig(z - math.log(_cb_wpos(pi_hat[ell]))) if loss_mode == 1 else pr
        lbl_f[LF_GSCORE, ell] = po
        if po >= lbl_f[LF_THETA, ell]:
            lbl_b[LB_YHAT, ell] = 1
            lbl_i[LI_PRED, n_pred] = ell
            n_pred += 1
        n_scored += 1

    return n_scored, n_pred, unique_topr, n_adm


@njit(cache=True, fastmath=True)
def step_predict_nb(
    x: np.ndarray, scaler_f: np.ndarray, feat_f: np.ndarray, feat_i: np.ndarray,
    V_R: np.ndarray, V_T: np.ndarray, act_W_R: np.ndarray, act_W_T: np.ndarray,
    lbl_f: np.ndarray, lbl_i: np.ndarray, lbl_b: np.ndarray,
    act_f: np.ndarray, act_i: np.ndarray, act_b: np.ndarray,
    cl_offsets: np.ndarray, stage1_out: np.ndarray, pi_hat: np.ndarray,
    fparams: np.ndarray, iparams: np.ndarray, state_f: np.ndarray, state_i: np.ndarray,
) -> tuple[int, int, int, int, int, int, int]:
    fl = int(iparams[IP_FLAGS])
    use_dq = (fl & FL_DIAG_QUAD) != 0
    check_dq = (fl & FL_CHECK_DQ) != 0
    n_nz_phi, n_nz_psi, dq_cont = transform_and_psi_nb(
        x, scaler_f, feat_f, feat_i, state_f[SF_SCAL_CL], use_dq, check_dq,
    )
    if n_nz_phi < 0:
        return -1, 0, 0, 0, 0, 0, 0

    d_psi = 2 * x.shape[0] if use_dq else x.shape[0]
    is_dense = (fl & FL_DENSE) != 0
    dens = (float(n_nz_psi) / float(d_psi)) if d_psi > 0 else 0.0
    prev_ema = state_f[SF_DENS_EMA]
    if prev_ema < 0.0:
        ema = dens
        want_dense = (dens >= 0.35) and (int(iparams[IP_OPT]) != 2)
    else:
        ema = 0.95 * prev_ema + 0.05 * dens
        if int(iparams[IP_OPT]) == 2:
            want_dense = False
        elif is_dense:
            want_dense = ema > 0.25
        else:
            want_dense = ema >= 0.40
    state_f[SF_DENS_EMA] = ema
    if want_dense != is_dense:
        return n_nz_phi, n_nz_psi, dq_cont, -2, 0, 0, 0

    if (fl & FL_GATED) != 0:
        n_sc, n_pr, u_tr, n_adm = _predict_gated_inner(
            V_R, V_T, act_W_R, act_W_T, feat_f, feat_i, n_nz_phi, n_nz_psi,
            lbl_f, lbl_i, lbl_b, act_f, act_i, act_b, cl_offsets, stage1_out, pi_hat, fparams, iparams,
        )
        return n_nz_phi, n_nz_psi, dq_cont, n_sc, n_pr, u_tr, n_adm

    n_sc, n_pr = _predict_ungated_inner(
        V_R, V_T, feat_f, feat_i, n_nz_psi, is_dense, use_dq,
        int(state_i[SI_NDORM]), int(iparams[IP_LOSS]), lbl_f, lbl_i, lbl_b, pi_hat,
    )
    for k in range(stage1_out.shape[0]):
        stage1_out[k] = 1.0
    for s in range(act_b.shape[1]):
        act_b[AB_ADM, s] = 1
    return n_nz_phi, n_nz_psi, dq_cont, n_sc, n_pr, 0, 0


# ---------------------------------------------------------------------------
# 3. Fused Step Learn (99.9% of steps execute in ONE call with in-kernel ADWIN!)
# ---------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _phase2_update_inner(
    x: np.ndarray, y_t: np.ndarray, scaler_f: np.ndarray, feat_f: np.ndarray, feat_i: np.ndarray,
    V_R: np.ndarray, V_T: np.ndarray, act_W_R: np.ndarray, act_W_T: np.ndarray,
    lbl_f: np.ndarray, lbl_i: np.ndarray, lbl_b: np.ndarray,
    act_f: np.ndarray, act_i: np.ndarray, act_b: np.ndarray,
    adw_b: np.ndarray, drift_f: np.ndarray, drift_i: np.ndarray,
    cl_offsets: np.ndarray, pi_hat: np.ndarray,
    H_pos: np.ndarray, H_neg: np.ndarray, D_mat: np.ndarray, eb_pmf: np.ndarray,
    fparams: np.ndarray, iparams: np.ndarray, state_f: np.ndarray, state_i: np.ndarray,
    n_nz_phi: int, n_nz_psi: int, c_t: int, q_t: float,
) -> tuple[int, int, int, int, int, int, int, int, int]:
    fl = int(iparams[IP_FLAGS])
    is_dense = (fl & FL_DENSE) != 0
    use_dq = (fl & FL_DIAG_QUAD) != 0
    is_gated = (fl & FL_GATED) != 0
    do_cal = (fl & FL_DO_CAL) != 0
    use_a1 = (fl & FL_MECH_A1) != 0
    multi_has_dorm = (fl & FL_MULTI_DORM) != 0
    adm_only_s1 = (fl & FL_ADM_ONLY_S1) != 0
    do_ema_mon = (fl & FL_DO_EMA_MON) != 0
    do_scaler = (fl & FL_DO_SCALER) != 0
    do_cooc = (fl & FL_DO_COOC) != 0
    use_dense_pairs = (fl & FL_DENSE_PAIRS) != 0
    track_pairs = (fl & FL_TRACK_PAIRS) != 0
    do_eb = (fl & FL_DO_EB) != 0
    do_struct = (fl & FL_DO_STRUCT) != 0
    do_miss_mon = (fl & FL_DO_MISS_MON) != 0

    lr_act, lr_lbl, l2 = fparams[FP_LRA], fparams[FP_LRL], fparams[FP_L2]
    beta_opt, eps_opt, mu_sh = fparams[FP_BETA], fparams[FP_EPS], fparams[FP_MUSH]
    mon_g, mon_g2, dlt_loc = fparams[FP_MONG], fparams[FP_MONG2], fparams[FP_DLTLOC]
    opt_id = int(iparams[IP_OPT])
    loss_mode = int(iparams[IP_LOSS])
    burn_in = int(iparams[IP_BURN])
    sing_start = int(iparams[IP_SSTART])
    sing_end = int(iparams[IP_SEND])
    G_bins = int(iparams[IP_GBINS])
    n_dormant = int(state_i[SI_NDORM])
    n_aw = int(state_i[SI_NAW])
    t_idx = int(state_i[SI_TIDX])
    chk_int = int(state_i[SI_CHK_INT])

    L = lbl_f.shape[1]
    inv_beta = 1.0 / beta_opt
    decay_l = 1.0 - lr_lbl * l2
    r_psi = 1 if use_dq else 0
    r_nz = 3 if use_dq else 2
    r_idx = 1 if use_dq else 0

    cal_Z = state_f[SF_CAL_Z]
    if do_cal:
        cg = state_f[SF_CAL_G]
        if cg < 1.0:
            cal_Z /= cg
            if cal_Z > 1e100:
                inv = 1.0 / cal_Z
                for ell in range(L):
                    for b in range(G_bins + 1):
                        H_pos[ell, b] *= inv
                        H_neg[ell, b] *= inv
                cal_Z = 1.0
            state_f[SF_CAL_Z] = cal_Z

    psi_sq = 0.0
    d_psi = V_R.shape[1] if is_dense else V_T.shape[0]
    if is_dense:
        for f in range(d_psi):
            v = feat_f[r_psi, f]
            psi_sq += v * v
    else:
        for i in range(n_nz_psi):
            v = feat_f[r_nz, i]
            psi_sq += v * v
    mean_psi_sq = psi_sq / (n_nz_psi if n_nz_psi > 0 else 1)

    act_updates = lbl_updates = n_pos_m = n_hit = n_adm = act_miss_lbl = 0
    all_warm = 1

    if not is_gated:
        if do_ema_mon:
            n_m_ug = act_f.shape[1]
            if n_m_ug > 0:
                for s in range(n_m_ug):
                    act_b[AB_POSC, s] = 0
                for i in range(c_t):
                    sl = lbl_i[LI_L2SLOT, lbl_i[LI_POS, i]]
                    if sl >= 0:
                        act_b[AB_POSC, sl] = 1
                for s in range(n_m_ug):
                    act_f[AF_PI, s] = 0.99 * act_f[AF_PI, s] + (0.01 if act_b[AB_POSC, s] == 1 else 0.0)
        for p in range(L):
            ell = lbl_i[LI_PERM, p]
            if n_dormant > 0 and lbl_b[LB_DORM, ell] != 0:
                if not is_dense:
                    lbl_f[LF_STEP, p] = 0.0
                continue
            yv = int(y_t[ell])
            w_pos = _cb_wpos(pi_hat[ell]) if loss_mode == 1 else 1.0
            if n_aw > 0 and lbl_b[LB_AWAK, ell] != 0:
                dot = 0.0
                if is_dense:
                    for f in range(d_psi):
                        dot += V_R[p, f] * feat_f[r_psi, f]
                else:
                    for i in range(n_nz_psi):
                        dot += feat_f[r_nz, i] * V_T[feat_i[r_idx, i], p]
                pr = _sig(lbl_f[LF_ALPHA, ell] * dot + lbl_f[LF_B, ell])
                if do_cal and yv == 1:
                    H_pos[ell, 0] += cal_Z
            else:
                pr = lbl_f[LF_PRAW, ell]
                if do_cal:
                    _cal_add(H_pos, H_neg, G_bins, cal_Z, ell, lbl_f[LF_GSCORE, ell], yv)
            g = _loss_grad(pr, yv, loss_mode, w_pos)
            lbl_f[LF_B, ell] -= lr_lbl * g
            lbl_updates += 1
            if n_nz_psi > 0:
                al, st = _step_row(lbl_f, LF_ALPHA, LF_Z, LF_G, ell, g, lr_lbl, decay_l, inv_beta, eps_opt, mean_psi_sq, opt_id)
                if is_dense:
                    if al < 1e-4:
                        for f in range(d_psi):
                            V_R[p, f] = V_R[p, f] * al - (st * al) * feat_f[r_psi, f]
                        lbl_f[LF_ALPHA, ell] = 1.0
                    else:
                        lbl_f[LF_ALPHA, ell] = al
                        for f in range(d_psi):
                            V_R[p, f] -= st * feat_f[r_psi, f]
                else:
                    lbl_f[LF_ALPHA, ell] = al
                    lbl_f[LF_STEP, p] = st
            elif not is_dense:
                lbl_f[LF_STEP, p] = 0.0

        if (not is_dense) and n_nz_psi > 0:
            for i in range(n_nz_psi):
                f = feat_i[r_idx, i]
                v = feat_f[r_nz, i]
                for p in range(L):
                    V_T[f, p] -= v * lbl_f[LF_STEP, p]
            for p in range(L):
                ell = lbl_i[LI_PERM, p]
                al = lbl_f[LF_ALPHA, ell]
                if al < 1e-4:
                    for f in range(d_psi):
                        V_T[f, p] *= al
                    lbl_f[LF_ALPHA, ell] = 1.0
    else:
        n_m = act_f.shape[1]
        decay_a = 1.0 - lr_act * l2
        d_raw = x.shape[0]
        phi_sq = 0.0
        if is_dense:
            for f in range(d_raw):
                v = feat_f[0, f]
                phi_sq += v * v
        else:
            for i in range(n_nz_phi):
                v = feat_f[2, i]
                phi_sq += v * v
        mean_phi_sq = phi_sq / (n_nz_phi if n_nz_phi > 0 else 1)

        n_upd_cl = 0
        for s in range(n_m):
            act_b[AB_POSC, s] = 0
        for i in range(c_t):
            sl = lbl_i[LI_L2SLOT, lbl_i[LI_POS, i]]
            if sl >= 0:
                act_b[AB_POSC, sl] = 1
        for s in range(n_m):
            pc = int(act_b[AB_POSC, s])
            adm_s = int(act_b[AB_ADM, s])
            if adm_s == 1:
                n_adm += 1
            if pc == 1:
                act_i[AI_POSS, n_pos_m] = s
                n_pos_m += 1
                if adm_s == 1:
                    n_hit += 1
            if do_ema_mon:
                act_f[AF_PI, s] = 0.99 * act_f[AF_PI, s] + (0.01 if pc == 1 else 0.0)
                act_f[AF_ADM, s] = 0.99 * act_f[AF_ADM, s] + (0.01 if adm_s == 1 else 0.0)

            st_s = act_f[AF_STRN, s]
            err_a = act_f[AF_WPOS, s] * (st_s - 1.0) if pc == 1 else st_s
            act_f[AF_XI, s] -= lr_act * err_a
            act_updates += 1
            if n_nz_phi > 0:
                aa, ast = _step_row(act_f, AF_ALPHA, AF_Z, AF_G, s, err_a, lr_act, decay_a, inv_beta, eps_opt, mean_phi_sq, opt_id)
                if is_dense:
                    if aa < 1e-4:
                        for f in range(d_raw):
                            act_W_R[s, f] = act_W_R[s, f] * aa - (ast * aa) * feat_f[0, f]
                        act_f[AF_ALPHA, s] = 1.0
                    else:
                        act_f[AF_ALPHA, s] = aa
                        for f in range(d_raw):
                            act_W_R[s, f] -= ast * feat_f[0, f]
                else:
                    act_f[AF_ALPHA, s] = aa
                    act_f[AF_ASTEP, s] = ast
            elif not is_dense:
                act_f[AF_ASTEP, s] = 0.0

            age_n = act_i[AI_AGE, s] + 1
            act_i[AI_AGE, s] = age_n
            if age_n < burn_in:
                all_warm = 0
            elif do_ema_mon:
                act_i[AI_MOBS, s] += 1
                act_f[AF_MW1, s] = mon_g * act_f[AF_MW1, s] + 1.0
                act_f[AF_MW2, s] = mon_g2 * act_f[AF_MW2, s] + 1.0
                act_f[AF_MWV, s] = mon_g * act_f[AF_MWV, s] + (1.0 if adm_s == 1 else 0.0)

        # Collect missed positives in O(c_t) and update admitted clusters (dense inline; sparse collects steps)
        n_miss_p = 0
        for i in range(c_t):
            ell = lbl_i[LI_POS, i]
            sl = lbl_i[LI_L2SLOT, ell]
            if sl >= 0 and act_b[AB_ADM, sl] == 0:
                act_miss_lbl += 1
                if do_cal:
                    H_pos[ell, 0] += cal_Z
                if not adm_only_s1:
                    drift_i[DI_TCH, n_miss_p] = lbl_i[LI_INVPERM, ell]
                    n_miss_p += 1

        for s in range(n_m):
            if act_b[AB_ADM, s] == 0:
                continue
            o0 = cl_offsets[s]
            o1 = cl_offsets[s + 1]

            if not is_dense:
                act_i[AI_ADMS, n_upd_cl] = s
                n_upd_cl += 1
            is_comm = use_a1 and (act_b[AB_COMM, s] != 0)
            h_s = act_f[AF_UDEB, s]
            h_s = 8.0 if h_s > 8.0 else (-8.0 if h_s < -8.0 else h_s)
            for p in range(o0, o1):
                ell = lbl_i[LI_PERM, p]
                if multi_has_dorm and lbl_b[LB_DORM, ell] != 0:
                    if not is_dense:
                        lbl_f[LF_STEP, p] = 0.0
                    continue
                yv = int(y_t[ell])
                if do_cal:
                    _cal_add(H_pos, H_neg, G_bins, cal_Z, ell, lbl_f[LF_GSCORE, ell], yv)
                w_pos = _cb_wpos(pi_hat[ell]) if loss_mode == 1 else 1.0
                g = _loss_grad(lbl_f[LF_PRAW, ell], yv, loss_mode, w_pos)
                if is_comm:
                    g_sh = g * h_s
                    gsh = beta_opt * lbl_f[LF_GSH, ell] + g_sh * g_sh
                    lbl_f[LF_GSH, ell] = gsh
                    ash = (1.0 - lr_lbl * mu_sh) * lbl_f[LF_ASH, ell] - (lr_lbl / math.sqrt(gsh + eps_opt)) * g_sh
                    lbl_f[LF_ASH, ell] = 0.0 if ash < 0.0 else (1.5 if ash > 1.5 else ash)
                lbl_f[LF_B, ell] -= lr_lbl * g
                lbl_updates += 1
                if n_nz_psi > 0:
                    al, st = _step_row(lbl_f, LF_ALPHA, LF_Z, LF_G, ell, g, lr_lbl, decay_l, inv_beta, eps_opt, mean_psi_sq, opt_id)
                    if is_dense:
                        if al < 1e-4:
                            for f in range(d_psi):
                                V_R[p, f] = V_R[p, f] * al - (st * al) * feat_f[r_psi, f]
                            lbl_f[LF_ALPHA, ell] = 1.0
                        else:
                            lbl_f[LF_ALPHA, ell] = al
                            for f in range(d_psi):
                                V_R[p, f] -= st * feat_f[r_psi, f]
                    else:
                        lbl_f[LF_ALPHA, ell] = al
                        lbl_f[LF_STEP, p] = st
                elif not is_dense:
                    lbl_f[LF_STEP, p] = 0.0

        # Batched missed-positive-only recovery (prevents dead labels without wasted negative FLOPs!)
        if n_miss_p > 0:
            if (not is_dense) and n_nz_psi > 0:
                for mi in range(n_miss_p):
                    lbl_f[LF_DOTS, drift_i[DI_TCH, mi]] = 0.0
                for i in range(n_nz_psi):
                    f = feat_i[r_idx, i]
                    v = feat_f[r_nz, i]
                    for mi in range(n_miss_p):
                        p = drift_i[DI_TCH, mi]
                        lbl_f[LF_DOTS, p] += v * V_T[f, p]
            for mi in range(n_miss_p):
                p = drift_i[DI_TCH, mi]
                ell = lbl_i[LI_PERM, p]
                if is_dense:
                    dot = 0.0
                    if n_nz_psi > 0:
                        for f in range(d_psi):
                            dot += V_R[p, f] * feat_f[r_psi, f]
                else:
                    dot = lbl_f[LF_DOTS, p] if n_nz_psi > 0 else 0.0
                w_pos = _cb_wpos(pi_hat[ell]) if loss_mode == 1 else 1.0
                g = _loss_grad(_sig(lbl_f[LF_ALPHA, ell] * dot + lbl_f[LF_B, ell]), 1, loss_mode, w_pos)
                lbl_f[LF_B, ell] -= lr_lbl * g
                lbl_updates += 1
                if n_nz_psi > 0:
                    al, st = _step_row(lbl_f, LF_ALPHA, LF_Z, LF_G, ell, g, lr_lbl, decay_l, inv_beta, eps_opt, mean_psi_sq, opt_id)
                    if is_dense:
                        if al < 1e-4:
                            for f in range(d_psi):
                                V_R[p, f] = V_R[p, f] * al - (st * al) * feat_f[r_psi, f]
                            lbl_f[LF_ALPHA, ell] = 1.0
                        else:
                            lbl_f[LF_ALPHA, ell] = al
                            for f in range(d_psi):
                                V_R[p, f] -= st * feat_f[r_psi, f]
                    else:
                        lbl_f[LF_ALPHA, ell] = al
                        lbl_f[LF_STEP, p] = st
                elif not is_dense:
                    lbl_f[LF_STEP, p] = 0.0

        for p in range(sing_start, sing_end):
            ell = lbl_i[LI_PERM, p]
            yv = int(y_t[ell])
            w_pos = _cb_wpos(pi_hat[ell]) if loss_mode == 1 else 1.0
            if n_aw > 0 and lbl_b[LB_AWAK, ell] != 0:
                dot = 0.0
                if n_nz_psi > 0:
                    if is_dense:
                        for f in range(d_psi):
                            dot += V_R[p, f] * feat_f[r_psi, f]
                    else:
                        for i in range(n_nz_psi):
                            dot += feat_f[r_nz, i] * V_T[feat_i[r_idx, i], p]
                pr = _sig(lbl_f[LF_ALPHA, ell] * dot + lbl_f[LF_B, ell])
                if do_cal and yv == 1:
                    H_pos[ell, 0] += cal_Z
            else:
                pr = lbl_f[LF_PRAW, ell]
                if do_cal:
                    _cal_add(H_pos, H_neg, G_bins, cal_Z, ell, lbl_f[LF_GSCORE, ell], yv)
            g = _loss_grad(pr, yv, loss_mode, w_pos)
            lbl_f[LF_B, ell] -= lr_lbl * g
            lbl_updates += 1
            if n_nz_psi > 0:
                al, st = _step_row(lbl_f, LF_ALPHA, LF_Z, LF_G, ell, g, lr_lbl, decay_l, inv_beta, eps_opt, mean_psi_sq, opt_id)
                if is_dense:
                    if al < 1e-4:
                        for f in range(d_psi):
                            V_R[p, f] = V_R[p, f] * al - (st * al) * feat_f[r_psi, f]
                        lbl_f[LF_ALPHA, ell] = 1.0
                    else:
                        lbl_f[LF_ALPHA, ell] = al
                        for f in range(d_psi):
                            V_R[p, f] -= st * feat_f[r_psi, f]
                else:
                    lbl_f[LF_ALPHA, ell] = al
                    lbl_f[LF_STEP, p] = st
            elif not is_dense:
                lbl_f[LF_STEP, p] = 0.0

        # Single-pass cache-optimal sparse act_W_T + V_T update with contiguous span merging!
        if (not is_dense) and n_nz_psi > 0:
            n_sp = 0
            for ui in range(n_upd_cl):
                s = act_i[AI_ADMS, ui]
                o0 = cl_offsets[s]
                o1 = cl_offsets[s + 1]
                if n_sp > 0 and act_i[AI_SP1, n_sp - 1] == o0:
                    act_i[AI_SP1, n_sp - 1] = o1
                else:
                    act_i[AI_SP0, n_sp] = o0
                    act_i[AI_SP1, n_sp] = o1
                    n_sp += 1
            sing_merged = False
            if sing_end > sing_start and n_sp > 0 and act_i[AI_SP1, n_sp - 1] == sing_start:
                act_i[AI_SP1, n_sp - 1] = sing_end
                sing_merged = True
            if (not use_dq) and n_nz_phi > 0 and n_m > 0:
                for i in range(n_nz_psi):
                    f = feat_i[0, i]
                    v = feat_f[2, i]
                    for s in range(n_m):
                        act_W_T[f, s] -= v * act_f[AF_ASTEP, s]
                    for sp in range(n_sp):
                        p0 = act_i[AI_SP0, sp]
                        p1 = act_i[AI_SP1, sp]
                        for p in range(p0, p1):
                            V_T[f, p] -= v * lbl_f[LF_STEP, p]
                    if (not sing_merged) and sing_end > sing_start:
                        for p in range(sing_start, sing_end):
                            V_T[f, p] -= v * lbl_f[LF_STEP, p]
            else:
                if n_nz_phi > 0 and n_m > 0:
                    for i in range(n_nz_phi):
                        f = feat_i[0, i]
                        v = feat_f[2, i]
                        for s in range(n_m):
                            act_W_T[f, s] -= v * act_f[AF_ASTEP, s]
                for i in range(n_nz_psi):
                    f = feat_i[r_idx, i]
                    v = feat_f[r_nz, i]
                    for sp in range(n_sp):
                        p0 = act_i[AI_SP0, sp]
                        p1 = act_i[AI_SP1, sp]
                        for p in range(p0, p1):
                            V_T[f, p] -= v * lbl_f[LF_STEP, p]
                    if (not sing_merged) and sing_end > sing_start:
                        for p in range(sing_start, sing_end):
                            V_T[f, p] -= v * lbl_f[LF_STEP, p]
            if n_miss_p > 0:
                for i in range(n_nz_psi):
                    f = feat_i[r_idx, i]
                    v = feat_f[r_nz, i]
                    for mi in range(n_miss_p):
                        p = drift_i[DI_TCH, mi]
                        V_T[f, p] -= v * lbl_f[LF_STEP, p]
            for s in range(n_m):
                aa = act_f[AF_ALPHA, s]
                if aa < 1e-4:
                    for f in range(d_raw):
                        act_W_T[f, s] *= aa
                    act_f[AF_ALPHA, s] = 1.0
            for sp in range(n_sp):
                for p in range(act_i[AI_SP0, sp], act_i[AI_SP1, sp]):
                    ell = lbl_i[LI_PERM, p]
                    al = lbl_f[LF_ALPHA, ell]
                    if al < 1e-4:
                        for f in range(d_psi):
                            V_T[f, p] *= al
                        lbl_f[LF_ALPHA, ell] = 1.0
            for mi in range(n_miss_p):
                p = drift_i[DI_TCH, mi]
                ell = lbl_i[LI_PERM, p]
                al = lbl_f[LF_ALPHA, ell]
                if al < 1e-4:
                    for f in range(d_psi):
                        V_T[f, p] *= al
                    lbl_f[LF_ALPHA, ell] = 1.0

    # Scaler update
    if do_scaler:
        scaler_update_nb(x, feat_i, n_nz_phi, scaler_f, state_f)

    # Co-occurrence update
    if do_cooc:
        cg = state_f[SF_COOC_G]
        cz = state_f[SF_COOC_Z]
        if cg < 1.0:
            cz /= cg
            if cz > 1e100 and (use_dense_pairs or (not track_pairs)):
                inv = 1.0 / cz
                state_f[SF_COOC_W] *= inv
                for ell in range(L):
                    lbl_f[LF_NTILDE, ell] *= inv
                if use_dense_pairs:
                    for i in range(L):
                        for j in range(L):
                            D_mat[i, j] *= inv
                cz = 1.0
            state_f[SF_COOC_Z] = cz
        state_f[SF_COOC_W] += cz
        if c_t > 0:
            for i in range(c_t):
                u = lbl_i[LI_POS, i]
                lbl_f[LF_NTILDE, u] += cz
                lbl_i[LI_RPOS, u] += 1
            if use_dense_pairs and c_t >= 2:
                for i in range(c_t):
                    u = lbl_i[LI_POS, i]
                    for j in range(i + 1, c_t):
                        D_mat[u, lbl_i[LI_POS, j]] += cz

    # EB quantile gate width r_t update (in-kernel, zero alloc)
    if do_eb and state_i[SI_EB_NM] > 0:
        eg = state_f[SF_EB_G]
        ez = state_f[SF_EB_Z] / eg
        eb_cap = int(state_i[SI_EB_CAP])
        if ez > 1e100:
            inv = 1.0 / ez
            for k in range(eb_cap + 1):
                eb_pmf[k] *= inv
            ez = 1.0
        state_f[SF_EB_Z] = ez
        idx_m = n_pos_m if n_pos_m < eb_cap else eb_cap
        eb_pmf[idx_m] += ez
        w1 = eg * state_f[SF_EB_W1] + 1.0
        w2 = (eg * eg) * state_f[SF_EB_W2] + 1.0
        state_f[SF_EB_W1] = w1
        state_f[SF_EB_W2] = w2
        obs = state_i[SI_EB_OBS] + 1
        state_i[SI_EB_OBS] = obs
        if (obs & 15) == 0:
            n_eff = (w1 * w1) / (w2 if w2 > 1e-12 else 1e-12)
            if n_eff >= 30.0:
                inv_den = 1.0 / (w1 * ez if w1 * ez > 1e-12 else 1e-12)
                lt = state_f[SF_EB_LT]
                q_val = state_f[SF_EB_Q]
                c2 = (7.0 * lt) / (3.0 * (n_eff - 1.0 if n_eff > 2.0 else 1.0))
                r_cur = int(state_i[SI_EB_RT])
                r_idx_c = r_cur if r_cur < eb_cap else eb_cap
                p_idx_c = (r_cur - 1) if (r_cur - 1) < eb_cap else eb_cap
                acc = 0.0
                f_r = 0.0
                f_p = 0.0
                q_hat = int(state_i[SI_EB_NM])
                found_q = False
                for k in range(eb_cap + 1):
                    acc += eb_pmf[k]
                    ck = acc * inv_den
                    if k == r_idx_c:
                        f_r = ck
                    if r_cur > 1 and k == p_idx_c:
                        f_p = ck
                    if (not found_q) and k >= 1 and ck >= q_val:
                        q_hat = k
                        found_q = True
                fc = 1.0 if f_r > 1.0 else (0.0 if f_r < 0.0 else f_r)
                need_up = (f_r + math.sqrt(2.0 * max(0.0, fc * (1.0 - fc)) * lt / n_eff) + c2) < q_val
                need_down = False
                if r_cur > 1:
                    fp = 1.0 if f_p > 1.0 else (0.0 if f_p < 0.0 else f_p)
                    need_down = (f_p - math.sqrt(2.0 * max(0.0, fp * (1.0 - fp)) * lt / n_eff) - c2) > q_val
                if need_up or need_down:
                    nr = q_hat + int(state_i[SI_EB_KAP])
                    eb_nm = int(state_i[SI_EB_NM])
                    state_i[SI_EB_RT] = 1 if nr < 1 else (eb_nm if nr > eb_nm else nr)

    # In-kernel Structural ADWIN + Miss ADWIN + Periodic BatchEBMonitor check!
    n_alarm_struct = 0
    n_bad_adm = 0
    dlt_mar = fparams[FP_DLTMAR]
    if do_struct and c_t >= 2:
        al_s, tc_s = _adwin_push_and_check(adw_b, drift_f, drift_i, L + 1, 1.0 - q_t, t_idx, chk_int, 0.002, 2.0 * dlt_mar)
        if al_s:
            drift_i[DI_FIDX, n_alarm_struct] = L + 1
            drift_i[DI_TCUT, n_alarm_struct] = tc_s
            n_alarm_struct += 1
    if do_miss_mon:
        n_m = act_f.shape[1]
        for i in range(n_pos_m):
            sl = act_i[AI_POSS, i]
            if act_i[AI_AGE, sl] >= burn_in:
                mv = 0.0 if act_b[AB_ADM, sl] == 1 else 1.0
                col_m = L + 2 + sl
                al_m, tc_m = _adwin_push_and_check(adw_b, drift_f, drift_i, col_m, mv, t_idx, chk_int, dlt_loc, dlt_mar)
                if al_m:
                    ww = drift_i[DI_WWID, col_m]
                    est_m = (drift_f[DF_WTOT, col_m] / ww) if ww > 0 else 0.0
                    if (1.0 - est_m) < 0.85:
                        drift_i[DI_FIDX, n_alarm_struct] = col_m
                        drift_i[DI_TCUT, n_alarm_struct] = tc_m
                        n_alarm_struct += 1
                        drift_i[DI_ABN, col_m] = 0
                        drift_i[DI_NB, col_m] = 0
                        drift_i[DI_WWID, col_m] = 0
                        drift_f[DF_WTOT, col_m] = 0.0
                        drift_f[DF_WVAR, col_m] = 0.0
                        act_f[AF_MW1, sl] = 0.0
                        act_f[AF_MW2, sl] = 0.0
                        act_f[AF_MWV, sl] = 0.0
                        act_i[AI_MOBS, sl] = 0
        tick = state_i[SI_ADM_TICK] + 1
        state_i[SI_ADM_TICK] = tick
        if (tick % chk_int) == 0 and n_m > 0:
            lt_m = math.log(2.0 / (dlt_loc if dlt_loc > 1e-12 else 1e-12))
            for s in range(n_m):
                w1 = act_f[AF_MW1, s]
                w2 = act_f[AF_MW2, s]
                neff = (w1 * w1) / (w2 if w2 > 1e-12 else 1e-12)
                if neff >= 100.0:
                    mv = act_f[AF_MWV, s] / (w1 if w1 > 1e-12 else 1e-12)
                    vv = mv * (1.0 - mv)
                    if vv < 0.0:
                        vv = 0.0
                    eps_m = math.sqrt(2.0 * vv * lt_m / neff) + (7.0 * lt_m) / (3.0 * (neff - 1.0 if neff > 2.0 else 1.0))
                    thr_m = 1.0 - 1.0 / act_f[AF_MSIZE, s] + 0.05
                    if thr_m > 0.95:
                        thr_m = 0.95
                    if (mv - eps_m) > thr_m:
                        drift_i[DI_TCH, n_bad_adm] = s
                        n_bad_adm += 1
                        act_f[AF_MW1, s] = 0.0
                        act_f[AF_MW2, s] = 0.0
                        act_f[AF_MWV, s] = 0.0
                        act_i[AI_MOBS, s] = 0

    return act_updates, lbl_updates, n_pos_m, n_hit, n_adm, act_miss_lbl, all_warm, n_alarm_struct, n_bad_adm


@njit(cache=True, fastmath=True)
def step_learn_nb(
    x: np.ndarray, y_t: np.ndarray, scaler_f: np.ndarray, feat_f: np.ndarray, feat_i: np.ndarray,
    V_R: np.ndarray, V_T: np.ndarray, act_W_R: np.ndarray, act_W_T: np.ndarray,
    lbl_f: np.ndarray, lbl_i: np.ndarray, lbl_b: np.ndarray,
    act_f: np.ndarray, act_i: np.ndarray, act_b: np.ndarray,
    adw_b: np.ndarray, drift_f: np.ndarray, drift_i: np.ndarray,
    cl_offsets: np.ndarray, pi_hat: np.ndarray,
    H_pos: np.ndarray, H_neg: np.ndarray, D_mat: np.ndarray, eb_pmf: np.ndarray,
    fparams: np.ndarray, iparams: np.ndarray, state_f: np.ndarray, state_i: np.ndarray,
    ring_f: np.ndarray, ring_i: np.ndarray, ring_cap_fi: int,
    n_nz_phi: int, n_nz_psi: int,
) -> tuple[int, int, int, float, int, int, int, int, int, int, int, int, int, int, int, int]:
    """Fused Phase-1 stats + circular replay ring + in-kernel ADWIN + Phase-2 update."""
    L = lbl_f.shape[1]
    n_pred = int(state_i[SI_NPRED])
    n_dormant = int(state_i[SI_NDORM])
    n_k = int(state_i[SI_NK])
    t_idx = int(state_i[SI_TIDX])
    chk_int = int(state_i[SI_CHK_INT])
    drift_mode = int(iparams[IP_DRIFT])
    dlt_drf = fparams[FP_DLTDRF]
    dlt_mar = fparams[FP_DLTMAR]
    dlt_c = dlt_drf / (n_k if n_k > 1 else 1)

    c_t = 0
    tp_tot = 0
    n_aw_found = 0
    for ell in range(L):
        yv = int(y_t[ell])
        if yv < 0 or yv > 1:
            return -1, 0, 0, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        if yv == 1:
            lbl_i[LI_POS, c_t] = ell
            c_t += 1
            if lbl_b[LB_YHAT, ell] == 1:
                tp_tot += 1
            if n_dormant > 0 and lbl_b[LB_DORM, ell] != 0:
                n_aw_found += 1
    missed_cnt = c_t - tp_tot

    # Push sample into preallocated circular replay ring (zero Python/GC allocation!)
    ring_ovf = 0
    R_cap_ring = ring_i.shape[0]
    if R_cap_ring > 0:
        rslot = int(state_i[SI_RHEAD])
        ring_i[rslot, 0] = t_idx
        if ring_cap_fi == 0:
            d_raw = x.shape[0]
            for f in range(d_raw):
                ring_f[rslot, f] = x[f]
            ring_i[rslot, 1] = -2
        elif n_nz_phi <= ring_cap_fi:
            for i in range(n_nz_phi):
                f = feat_i[0, i]
                ring_i[rslot, 3 + i] = f
                ring_f[rslot, i] = x[f]
            ring_i[rslot, 1] = n_nz_phi
        else:
            ring_i[rslot, 1] = -1
            ring_ovf |= 1
        y_off = 3 + ring_cap_fi
        cap_y = ring_i.shape[1] - y_off
        if c_t <= cap_y:
            for i in range(c_t):
                ring_i[rslot, y_off + i] = lbl_i[LI_POS, i]
            ring_i[rslot, 2] = c_t
        else:
            ring_i[rslot, 2] = -1
            ring_ovf |= 2
        rnext = rslot + 1
        state_i[SI_RHEAD] = 0 if rnext >= R_cap_ring else rnext
        rlen = int(state_i[SI_RLEN])
        if rlen < R_cap_ring:
            state_i[SI_RLEN] = rlen + 1

    n_touched = 0
    n_pos_k = 0
    num_q = 0
    if c_t > 0:
        for i in range(c_t):
            oi = lbl_i[LI_L2ORD, lbl_i[LI_POS, i]]
            if drift_i[DI_DEN, oi] == 0:
                drift_i[DI_TCH, n_touched] = oi
                n_touched += 1
            drift_i[DI_DEN, oi] += 1
            pc = drift_i[DI_PCNT, oi]
            if pc == 0:
                n_pos_k += 1
            num_q += pc
            drift_i[DI_PCNT, oi] = pc + 1
    state_i[SI_NPOSK] = n_pos_k
    if n_pred > 0:
        for i in range(n_pred):
            ell = lbl_i[LI_PRED, i]
            oi = lbl_i[LI_L2ORD, ell]
            if drift_i[DI_DEN, oi] == 0:
                drift_i[DI_TCH, n_touched] = oi
                n_touched += 1
            drift_i[DI_DEN, oi] += 1
            if y_t[ell] == 1:
                drift_i[DI_TP, oi] += 1
    q_t = (num_q / (c_t * (c_t - 1) * 0.5)) if c_t >= 2 else 1.0

    n_alarm_drift = 0
    for ti in range(n_touched):
        oi = drift_i[DI_TCH, ti]
        d_val = drift_i[DI_DEN, oi]
        tp_val = drift_i[DI_TP, oi]
        drift_i[DI_DEN, oi] = 0
        drift_i[DI_TP, oi] = 0
        drift_i[DI_PCNT, oi] = 0
        if drift_mode == 1:
            err_f1 = 1.0 - (2.0 * tp_val) / d_val
            if drift_i[DI_NA, oi] == 0:
                drift_f[DF_EF, oi] = err_f1
                drift_f[DF_ES, oi] = err_f1
            else:
                drift_f[DF_EF, oi] = 0.95 * drift_f[DF_EF, oi] + 0.05 * err_f1
                drift_f[DF_ES, oi] = 0.995 * drift_f[DF_ES, oi] + 0.005 * err_f1
            drift_i[DI_NA, oi] += 1
            loc_mar = (1.5 * dlt_mar) if n_k > 1 else dlt_mar
            al_c, tc_c = _adwin_push_and_check(adw_b, drift_f, drift_i, oi, err_f1, t_idx, chk_int, dlt_c, loc_mar)
            if al_c and (n_k == 1 or (drift_f[DF_EF, oi] - drift_f[DF_ES, oi]) > 0.5 * dlt_mar):
                drift_i[DI_FIDX, n_alarm_drift] = oi
                drift_i[DI_TCUT, n_alarm_drift] = tc_c
                n_alarm_drift += 1

    if drift_mode > 0 and (c_t + n_pred) > 0:
        err_g = 1.0 - (2.0 * tp_tot) / (c_t + n_pred)
        al_g, tc_g = _adwin_push_and_check(adw_b, drift_f, drift_i, L, err_g, t_idx, chk_int, dlt_drf, dlt_mar)
        if al_g:
            drift_i[DI_FIDX, n_alarm_drift] = L
            drift_i[DI_TCUT, n_alarm_drift] = tc_g
            n_alarm_drift += 1

    # Pause for Python ONLY on actual drift alarms, dormant awakening, replay, or AdaGrad!
    if n_alarm_drift > 0 or n_aw_found > 0 or ((int(iparams[IP_FLAGS]) & FL_FAST_UPD) == 0):
        return c_t, tp_tot, missed_cnt, q_t, 0, 0, 0, 0, 0, 0, 0, n_alarm_drift, 0, 0, 0, ring_ovf

    state_i[SI_NAW] = 0
    au, lu, npm, nh, nadm, aml, awm, nas, nba = _phase2_update_inner(
        x, y_t, scaler_f, feat_f, feat_i, V_R, V_T, act_W_R, act_W_T,
        lbl_f, lbl_i, lbl_b, act_f, act_i, act_b, adw_b, drift_f, drift_i,
        cl_offsets, pi_hat, H_pos, H_neg, D_mat, eb_pmf, fparams, iparams, state_f, state_i,
        n_nz_phi, n_nz_psi, c_t, q_t,
    )
    return c_t, tp_tot, missed_cnt, q_t, au, lu, npm, nh, nadm, aml, awm, 0, nas, nba, 1, ring_ovf


@njit(cache=True, fastmath=True)
def step_update_only_nb(
    x: np.ndarray, y_t: np.ndarray, scaler_f: np.ndarray, feat_f: np.ndarray, feat_i: np.ndarray,
    V_R: np.ndarray, V_T: np.ndarray, act_W_R: np.ndarray, act_W_T: np.ndarray,
    lbl_f: np.ndarray, lbl_i: np.ndarray, lbl_b: np.ndarray,
    act_f: np.ndarray, act_i: np.ndarray, act_b: np.ndarray,
    adw_b: np.ndarray, drift_f: np.ndarray, drift_i: np.ndarray,
    cl_offsets: np.ndarray, pi_hat: np.ndarray,
    H_pos: np.ndarray, H_neg: np.ndarray, D_mat: np.ndarray, eb_pmf: np.ndarray,
    fparams: np.ndarray, iparams: np.ndarray, state_f: np.ndarray, state_i: np.ndarray,
    n_nz_phi: int, n_nz_psi: int, c_t: int, q_t: float,
) -> tuple[int, int, int, int, int, int, int, int, int]:
    return _phase2_update_inner(
        x, y_t, scaler_f, feat_f, feat_i, V_R, V_T, act_W_R, act_W_T,
        lbl_f, lbl_i, lbl_b, act_f, act_i, act_b, adw_b, drift_f, drift_i,
        cl_offsets, pi_hat, H_pos, H_neg, D_mat, eb_pmf, fparams, iparams, state_f, state_i,
        n_nz_phi, n_nz_psi, c_t, q_t,
    )


# ---------------------------------------------------------------------------
# 4. Single-Cluster Local Drift Replay (fused transform + replay!)
# ---------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _replay_inner(
    V_R: np.ndarray, V_T: np.ndarray, act_W_R: np.ndarray, act_W_T: np.ndarray,
    feat_f: np.ndarray, feat_i: np.ndarray, n_nz_phi: int, n_nz_psi: int,
    slot: int, o0: int, o1: int, use_act: bool, is_comm: bool, w_ap: float, lw_ap: float,
    lbl_f: np.ndarray, lbl_i: np.ndarray, lbl_b: np.ndarray,
    act_f: np.ndarray, act_i: np.ndarray, y_t: np.ndarray, pi_hat: np.ndarray,
    fparams: np.ndarray, iparams: np.ndarray, state_f: np.ndarray, state_i: np.ndarray,
    H_pos: np.ndarray, H_neg: np.ndarray,
) -> tuple[int, int]:
    fl = int(iparams[IP_FLAGS])
    is_dense = (fl & FL_DENSE) != 0
    use_dq = (fl & FL_DIAG_QUAD) != 0
    do_cal = (fl & FL_DO_CAL) != 0
    lr_act, lr_lbl, l2 = fparams[FP_LRA], fparams[FP_LRL], fparams[FP_L2]
    beta_opt, eps_opt, mu_sh = fparams[FP_BETA], fparams[FP_EPS], fparams[FP_MUSH]
    opt_id, loss_mode, G_bins = int(iparams[IP_OPT]), int(iparams[IP_LOSS]), int(iparams[IP_GBINS])
    n_dormant = int(state_i[SI_NDORM])
    cal_Z = state_f[SF_CAL_Z]
    inv_beta = 1.0 / beta_opt
    r_psi = 1 if use_dq else 0
    r_nz = 3 if use_dq else 2
    r_idx = 1 if use_dq else 0
    act_sc = 0
    h_s = 0.0

    if use_act:
        act_sc = 1
        d_raw = act_W_R.shape[1] if is_dense else act_W_T.shape[0]
        dot_a = 0.0
        if n_nz_phi > 0:
            if is_dense:
                for f in range(d_raw):
                    dot_a += act_W_R[slot, f] * feat_f[0, f]
            else:
                for i in range(n_nz_phi):
                    dot_a += feat_f[2, i] * act_W_T[feat_i[0, i], slot]
        u_c = act_f[AF_ALPHA, slot] * dot_a + act_f[AF_XI, slot]
        s_c = _sig(u_c)
        if is_comm:
            h_s = u_c - lw_ap
            h_s = 8.0 if h_s > 8.0 else (-8.0 if h_s < -8.0 else h_s)
        pc = 0
        for p in range(o0, o1):
            if y_t[lbl_i[LI_PERM, p]] == 1:
                pc = 1
                break
        err_a = w_ap * (s_c - 1.0) if pc == 1 else s_c
        act_f[AF_XI, slot] -= lr_act * err_a
        if n_nz_phi > 0:
            phi_sq = 0.0
            if is_dense:
                for f in range(d_raw):
                    v = feat_f[0, f]
                    phi_sq += v * v
            else:
                for i in range(n_nz_phi):
                    v = feat_f[2, i]
                    phi_sq += v * v
            aa, ast = _step_row(act_f, AF_ALPHA, AF_Z, AF_G, slot, err_a, lr_act, 1.0 - lr_act * l2, inv_beta, eps_opt, phi_sq / n_nz_phi, opt_id)
            act_f[AF_ALPHA, slot] = aa
            if is_dense:
                for f in range(d_raw):
                    act_W_R[slot, f] -= ast * feat_f[0, f]
            else:
                for i in range(n_nz_phi):
                    act_W_T[feat_i[0, i], slot] -= ast * feat_f[2, i]
        act_i[AI_AGE, slot] += 1

    d_psi = V_R.shape[1] if is_dense else V_T.shape[0]
    if not is_dense:
        for p in range(o0, o1):
            lbl_f[LF_STEP, p] = 0.0
        for i in range(n_nz_psi):
            f = feat_i[r_idx, i]
            v = feat_f[r_nz, i]
            for p in range(o0, o1):
                lbl_f[LF_STEP, p] += v * V_T[f, p]
    psi_sq = 0.0
    if is_dense:
        for f in range(d_psi):
            v = feat_f[r_psi, f]
            psi_sq += v * v
    else:
        for i in range(n_nz_psi):
            v = feat_f[r_nz, i]
            psi_sq += v * v
    mean_psi_sq = psi_sq / (n_nz_psi if n_nz_psi > 0 else 1)
    decay_l = 1.0 - lr_lbl * l2
    lbl_cnt = 0

    for p in range(o0, o1):
        ell = lbl_i[LI_PERM, p]
        yv = int(y_t[ell])
        if n_dormant > 0 and lbl_b[LB_DORM, ell] != 0 and yv == 0:
            if not is_dense:
                lbl_f[LF_STEP, p] = 0.0
            continue
        if is_dense:
            dot = 0.0
            if n_nz_psi > 0:
                for f in range(d_psi):
                    dot += V_R[p, f] * feat_f[r_psi, f]
        else:
            dot = lbl_f[LF_STEP, p]
        z = lbl_f[LF_ALPHA, ell] * dot + lbl_f[LF_B, ell]
        if is_comm:
            z += lbl_f[LF_ASH, ell] * h_s
        pr = _sig(z)
        w_pos = _cb_wpos(pi_hat[ell]) if loss_mode == 1 else 1.0
        po = _sig(z - math.log(w_pos)) if loss_mode == 1 else pr
        if do_cal:
            _cal_add(H_pos, H_neg, G_bins, cal_Z, ell, po, yv)
        g = _loss_grad(pr, yv, loss_mode, w_pos)
        if is_comm:
            g_sh = g * h_s
            gsh = beta_opt * lbl_f[LF_GSH, ell] + g_sh * g_sh
            lbl_f[LF_GSH, ell] = gsh
            ash = (1.0 - lr_lbl * mu_sh) * lbl_f[LF_ASH, ell] - (lr_lbl / math.sqrt(gsh + eps_opt)) * g_sh
            lbl_f[LF_ASH, ell] = 0.0 if ash < 0.0 else (1.5 if ash > 1.5 else ash)
        lbl_f[LF_B, ell] -= lr_lbl * g
        lbl_cnt += 1
        if n_nz_psi > 0:
            al, st = _step_row(lbl_f, LF_ALPHA, LF_Z, LF_G, ell, g, lr_lbl, decay_l, inv_beta, eps_opt, mean_psi_sq, opt_id)
            lbl_f[LF_ALPHA, ell] = al
            if is_dense:
                for f in range(d_psi):
                    V_R[p, f] -= st * feat_f[r_psi, f]
            else:
                lbl_f[LF_STEP, p] = st
        elif not is_dense:
            lbl_f[LF_STEP, p] = 0.0
    if (not is_dense) and n_nz_psi > 0:
        for i in range(n_nz_psi):
            f = feat_i[r_idx, i]
            v = feat_f[r_nz, i]
            for p in range(o0, o1):
                V_T[f, p] -= v * lbl_f[LF_STEP, p]
    return act_sc, lbl_cnt


@njit(cache=True)
def single_cluster_replay_nb(
    xr: np.ndarray, scaler_f: np.ndarray, feat_f: np.ndarray, feat_i: np.ndarray,
    V_R: np.ndarray, V_T: np.ndarray, act_W_R: np.ndarray, act_W_T: np.ndarray,
    slot: int, o0: int, o1: int, use_act: bool, is_comm: bool, w_ap: float, lw_ap: float,
    lbl_f: np.ndarray, lbl_i: np.ndarray, lbl_b: np.ndarray,
    act_f: np.ndarray, act_i: np.ndarray, y_t: np.ndarray, pi_hat: np.ndarray,
    fparams: np.ndarray, iparams: np.ndarray, state_f: np.ndarray, state_i: np.ndarray,
    H_pos: np.ndarray, H_neg: np.ndarray,
) -> tuple[int, int]:
    use_dq = (int(iparams[IP_FLAGS]) & FL_DIAG_QUAD) != 0
    n_nz_phi, n_nz_psi, _ = transform_and_psi_nb(xr, scaler_f, feat_f, feat_i, state_f[SF_SCAL_CL], use_dq, False)
    if n_nz_phi < 0:
        return 0, 0
    return _replay_inner(
        V_R, V_T, act_W_R, act_W_T, feat_f, feat_i, n_nz_phi, n_nz_psi,
        slot, o0, o1, use_act, is_comm, w_ap, lw_ap,
        lbl_f, lbl_i, lbl_b, act_f, act_i, y_t, pi_hat, fparams, iparams, state_f, state_i, H_pos, H_neg,
    )


# ---------------------------------------------------------------------------
# 5. 100% Compiled Shared FM (Apply + Gate Update + Q/P_T Update)
# ---------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def fm_apply_nb(
    P_T: np.ndarray, alpha_P: float, Q: np.ndarray,
    feat_f: np.ndarray, feat_i: np.ndarray, n_nz_phi: int, is_dense_phi: bool,
    lbl_f: np.ndarray, lbl_i: np.ndarray, lbl_b: np.ndarray,
    cl_offsets: np.ndarray, stage1_out: np.ndarray, pi_hat: np.ndarray,
    fm_s1: np.ndarray, fm_fraw: np.ndarray, fm_fclip: np.ndarray, fm_delta: np.ndarray,
    fm_beta: np.ndarray, awake_slots: np.ndarray, n_awake: int,
    is_gated: bool, coupled: bool, use_fm_gate: bool, loss_mode: int, n_dormant: int,
) -> tuple[int, int]:
    R = P_T.shape[1]
    for r in range(R):
        fm_s1[r] = 0.0
        fm_fraw[r] = 0.0
    if n_nz_phi == 0:
        for r in range(R):
            fm_fclip[r] = 0.0
    else:
        if is_dense_phi:
            d = P_T.shape[0]
            for f in range(d):
                pf = feat_f[0, f]
                pf2 = pf * pf
                for r in range(R):
                    pe = alpha_P * P_T[f, r]
                    fm_s1[r] += pf * pe
                    fm_fraw[r] += pf2 * (pe * pe)
        else:
            for i in range(n_nz_phi):
                f = feat_i[0, i]
                pf = feat_f[2, i]
                pf2 = pf * pf
                for r in range(R):
                    pe = alpha_P * P_T[f, r]
                    fm_s1[r] += pf * pe
                    fm_fraw[r] += pf2 * (pe * pe)
        for r in range(R):
            fr = 0.5 * (fm_s1[r] * fm_s1[r] - fm_fraw[r])
            fm_fraw[r] = fr
            fm_fclip[r] = 10.0 if fr > 10.0 else (-10.0 if fr < -10.0 else fr)

    any_applied = 0
    for ai in range(n_awake):
        sl = awake_slots[ai]
        o0 = cl_offsets[sl]
        o1 = cl_offsets[sl + 1]
        b_fm = fm_beta[sl] if use_fm_gate else 1.0
        sg_s = stage1_out[sl] if (is_gated and coupled) else 1.0
        for p in range(o0, o1):
            ell = lbl_i[LI_PERM, p]
            if n_dormant > 0 and lbl_b[LB_DORM, ell] != 0:
                continue
            dc = 0.0
            for r in range(R):
                dc += Q[ell, r] * fm_fclip[r]
            fm_delta[ell] = dc
            if b_fm > 0.0:
                any_applied = 1
                z_new = lbl_f[LF_ZLIN, ell] + b_fm * dc
                pr = _sig(z_new)
                lbl_f[LF_PRAW, ell] = pr
                po = _sig(z_new - math.log(_cb_wpos(pi_hat[ell]))) if loss_mode == 1 else pr
                if is_gated and coupled:
                    po *= sg_s
                lbl_f[LF_GSCORE, ell] = po
                lbl_b[LB_YHAT, ell] = 1 if po >= lbl_f[LF_THETA, ell] else 0

    n_pred = 0
    if any_applied:
        L = lbl_f.shape[1]
        for ell in range(L):
            if lbl_b[LB_YHAT, ell] == 1:
                lbl_i[LI_PRED, n_pred] = ell
                n_pred += 1
    return n_pred, any_applied


@njit(cache=True, fastmath=True)
def fm_update_full_nb(
    Q: np.ndarray, G_Q: np.ndarray, P_T: np.ndarray, G_P: np.ndarray,
    alpha_P: float, Z_P: float,
    feat_f: np.ndarray, feat_i: np.ndarray, n_nz_phi: int, is_dense_phi: bool,
    lbl_f: np.ndarray, lbl_i: np.ndarray, lbl_b: np.ndarray,
    cl_offsets: np.ndarray, y_t: np.ndarray, pi_hat: np.ndarray,
    fm_s1: np.ndarray, fm_fraw: np.ndarray, fm_fclip: np.ndarray, fm_delta: np.ndarray,
    fm_Ll: np.ndarray, fm_Lf: np.ndarray, fm_beta: np.ndarray,
    fm_steps: np.ndarray, fm_sleep: np.ndarray, fm_smult: np.ndarray,
    awake_slots: np.ndarray, n_awake: int, n_dormant: int,
    use_fm_gate: bool, probe_limit: int, step_index: int, T_R: int, tau_rel: float,
    lr: float, mu_q: float, mu_p: float, beta_opt: float, eps_opt: float, opt_id: int, loss_mode: int,
) -> tuple[float, float, int]:
    R = Q.shape[1]
    gamma_c = np.zeros(R, dtype=np.float64)
    decay_q = 1.0 - lr * mu_q
    any_slept = 0
    n_upd = 0

    for ai in range(n_awake):
        sl = awake_slots[ai]
        o0 = cl_offsets[sl]
        o1 = cl_offsets[sl + 1]
        sum_ll = 0.0
        sum_lf = 0.0
        cnt = 0
        for p in range(o0, o1):
            ell = lbl_i[LI_PERM, p]
            if n_dormant > 0 and lbl_b[LB_DORM, ell] != 0:
                continue
            yv = int(y_t[ell])
            z_lin = lbl_f[LF_ZLIN, ell]
            dc = fm_delta[ell]
            w_pos = _cb_wpos(pi_hat[ell]) if loss_mode == 1 else 1.0
            if use_fm_gate:
                z_ld = (z_lin - math.log(w_pos)) if loss_mode == 1 else z_lin
                z_pd = z_ld + dc
                sum_ll += (z_ld if z_ld > 0.0 else 0.0) - z_ld * yv + math.log1p(math.exp(-abs(z_ld)))
                sum_lf += (z_pd if z_pd > 0.0 else 0.0) - z_pd * yv + math.log1p(math.exp(-abs(z_pd)))
            cnt += 1
            gf = _loss_grad(_sig(z_lin + dc), yv, loss_mode, w_pos)
            n_upd += 1
            for r in range(R):
                q_pre = Q[ell, r]
                gamma_c[r] += gf * q_pre
                gq = gf * fm_fclip[r]
                gqn = beta_opt * G_Q[ell, r] + gq * gq
                G_Q[ell, r] = gqn
                Q[ell, r] = decay_q * q_pre - (lr / math.sqrt(gqn + eps_opt)) * gq

        if cnt > 0 and use_fm_gate:
            l_lin = sum_ll / cnt
            l_fm = sum_lf / cnt
            st = fm_steps[sl]
            if st == 0:
                fm_Ll[sl] = l_lin
                fm_Lf[sl] = l_fm
            else:
                fm_Ll[sl] = 0.98 * fm_Ll[sl] + 0.02 * l_lin
                fm_Lf[sl] = 0.98 * fm_Lf[sl] + 0.02 * l_fm
            st += 1
            fm_steps[sl] = st
            rel_gain = (fm_Ll[sl] - fm_Lf[sl]) / (fm_Ll[sl] + 1e-6)
            b_new = rel_gain / tau_rel
            fm_beta[sl] = 0.0 if b_new < 0.0 else (1.0 if b_new > 1.0 else b_new)
            if st >= probe_limit and rel_gain < tau_rel:
                mult = fm_smult[sl]
                step_m = (4 * mult) if rel_gain <= 0.0 else (2 * mult)
                fm_sleep[sl] = step_index + T_R * step_m
                fm_smult[sl] = 32 if step_m > 32 else step_m
                fm_steps[sl] = probe_limit - 50 if probe_limit > 50 else 0
                fm_beta[sl] = 0.0
                any_slept = 1

    if n_upd == 0 or n_nz_phi == 0 or opt_id == 2:
        return alpha_P, Z_P, any_slept

    any_nz = False
    for r in range(R):
        if abs(fm_fraw[r]) >= 10.0:
            gamma_c[r] = 0.0
        elif gamma_c[r] != 0.0:
            any_nz = True
    if not any_nz:
        return alpha_P, Z_P, any_slept

    ap_new = alpha_P * (1.0 - lr * mu_p)
    zp = Z_P / beta_opt
    d = P_T.shape[0]
    if opt_id == 0:
        if zp > 1e12:
            for r in range(R):
                G_P[r] /= zp
            zp = 1.0
        sum_sq = np.zeros(R, dtype=np.float64)
        if is_dense_phi:
            for f in range(d):
                pf = feat_f[0, f]
                pf2 = pf * pf
                for r in range(R):
                    dp = (pf * fm_s1[r] - pf2 * (alpha_P * P_T[f, r])) * gamma_c[r]
                    sum_sq[r] += dp * dp
        else:
            for i in range(n_nz_phi):
                f = feat_i[0, i]
                pf = feat_f[2, i]
                pf2 = pf * pf
                for r in range(R):
                    dp = (pf * fm_s1[r] - pf2 * (alpha_P * P_T[f, r])) * gamma_c[r]
                    sum_sq[r] += dp * dp
        eff_lr = np.empty(R, dtype=np.float64)
        inv_n = 1.0 / n_nz_phi
        for r in range(R):
            G_P[r] += zp * (sum_sq[r] * inv_n)
            eff_lr[r] = lr / (ap_new * math.sqrt(G_P[r] / zp + eps_opt))
        if is_dense_phi:
            for f in range(d):
                pf = feat_f[0, f]
                pf2 = pf * pf
                for r in range(R):
                    dp = (pf * fm_s1[r] - pf2 * (alpha_P * P_T[f, r])) * gamma_c[r]
                    P_T[f, r] -= dp * eff_lr[r]
        else:
            for i in range(n_nz_phi):
                f = feat_i[0, i]
                pf = feat_f[2, i]
                pf2 = pf * pf
                for r in range(R):
                    dp = (pf * fm_s1[r] - pf2 * (alpha_P * P_T[f, r])) * gamma_c[r]
                    P_T[f, r] -= dp * eff_lr[r]
    else:
        scale = lr / ap_new
        if is_dense_phi:
            for f in range(d):
                pf = feat_f[0, f]
                pf2 = pf * pf
                for r in range(R):
                    dp = (pf * fm_s1[r] - pf2 * (alpha_P * P_T[f, r])) * gamma_c[r]
                    P_T[f, r] -= scale * dp
        else:
            for i in range(n_nz_phi):
                f = feat_i[0, i]
                pf = feat_f[2, i]
                pf2 = pf * pf
                for r in range(R):
                    dp = (pf * fm_s1[r] - pf2 * (alpha_P * P_T[f, r])) * gamma_c[r]
                    P_T[f, r] -= scale * dp

    if ap_new < 1e-4:
        for f in range(d):
            for r in range(R):
                P_T[f, r] *= ap_new
        ap_new = 1.0
    return ap_new, zp, any_slept


# ---------------------------------------------------------------------------
# 6. Fast CSR Co-occurrence, Multi-Level CSR Louvain & Numba K-Means++
# ---------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def kmeans_pp_dists_nb(rows: np.ndarray, k: int, max_iter: int, seed: int) -> np.ndarray:
    """Fast deterministic k-means++ returning (n, k) Euclidean distances (50x faster than sklearn)."""
    n, d = rows.shape[0], rows.shape[1]
    centers = np.empty((k, d), dtype=np.float64)
    st = (seed * 6364136223846793005 + 1442695040888963407) & 0x7FFFFFFFFFFFFFFF
    c0 = int(st % n)
    for f in range(d):
        centers[0, f] = rows[c0, f]

    min_d2 = np.full(n, 1e300, dtype=np.float64)
    for ci in range(1, k):
        tot = 0.0
        for i in range(n):
            ds = 0.0
            for f in range(d):
                df = rows[i, f] - centers[ci - 1, f]
                ds += df * df
            if ds < min_d2[i]:
                min_d2[i] = ds
            tot += min_d2[i]
        st = (st * 6364136223846793005 + 1442695040888963407) & 0x7FFFFFFFFFFFFFFF
        if tot > 1e-18:
            thresh = (float(st) / 9223372036854775807.0) * tot
            acc = 0.0
            pick = n - 1
            for i in range(n):
                acc += min_d2[i]
                if acc >= thresh:
                    pick = i
                    break
        else:
            pick = ci % n
        for f in range(d):
            centers[ci, f] = rows[pick, f]

    labels = np.full(n, -1, dtype=np.int64)
    counts = np.zeros(k, dtype=np.int64)
    sums = np.zeros((k, d), dtype=np.float64)
    for _ in range(max_iter):
        changed = False
        for c in range(k):
            counts[c] = 0
            for f in range(d):
                sums[c, f] = 0.0
        for i in range(n):
            best_c = 0
            best_d = 1e300
            for c in range(k):
                ds = 0.0
                for f in range(d):
                    df = rows[i, f] - centers[c, f]
                    ds += df * df
                if ds < best_d:
                    best_d = ds
                    best_c = c
            if labels[i] != best_c:
                labels[i] = best_c
                changed = True
            counts[best_c] += 1
            for f in range(d):
                sums[best_c, f] += rows[i, f]
        for c in range(k):
            if counts[c] > 0:
                inv_c = 1.0 / counts[c]
                for f in range(d):
                    centers[c, f] = sums[c, f] * inv_c
        if not changed:
            break

    dists = np.empty((n, k), dtype=np.float64)
    for i in range(n):
        for c in range(k):
            ds = 0.0
            for f in range(d):
                df = rows[i, f] - centers[c, f]
                ds += df * df
            dists[i, c] = math.sqrt(ds)
    return dists


@njit(cache=True, fastmath=True)
def dense_cooc_to_csr_nb(
    D_mat: np.ndarray, N_t: np.ndarray, inv_z: float, eta_a: float, n_c: float, tau_e: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    L = N_t.shape[0]
    n_v = 0
    for u in range(L):
        if N_t[u] >= n_c:
            n_v += 1
    V_arr = np.empty(n_v, dtype=np.int64)
    denom = np.empty(n_v, dtype=np.float64)
    k = 0
    for u in range(L):
        if N_t[u] >= n_c:
            V_arr[k] = u
            denom[k] = math.sqrt(N_t[u] + eta_a)
            k += 1
    deg = np.zeros(n_v, dtype=np.int64)
    for i in range(n_v):
        u = V_arr[i]
        du = denom[i]
        for j in range(i + 1, n_v):
            dt = D_mat[u, V_arr[j]]
            if dt > 0.0 and ((dt * inv_z) / (du * denom[j])) >= tau_e:
                deg[i] += 1
                deg[j] += 1
    indptr = np.zeros(n_v + 1, dtype=np.int64)
    acc = 0
    for i in range(n_v):
        acc += deg[i]
        indptr[i + 1] = acc
    indices = np.empty(acc, dtype=np.int64)
    weights = np.empty(acc, dtype=np.float64)
    cur = indptr[:-1].copy()
    for i in range(n_v):
        u = V_arr[i]
        du = denom[i]
        for j in range(i + 1, n_v):
            dt = D_mat[u, V_arr[j]]
            if dt > 0.0:
                w = (dt * inv_z) / (du * denom[j])
                if w >= tau_e:
                    pi = cur[i]
                    indices[pi] = j
                    weights[pi] = w
                    cur[i] = pi + 1
                    pj = cur[j]
                    indices[pj] = i
                    weights[pj] = w
                    cur[j] = pj + 1
    return V_arr, indptr, indices, weights


@njit(cache=True, fastmath=True)
def dense_subgraph_to_csr_nb(
    members: np.ndarray, D_mat: np.ndarray, N_t: np.ndarray, inv_z: float, eta_a: float, n_c: float, tau_e: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = members.shape[0]
    deg = np.zeros(n, dtype=np.int64)
    for i in range(n):
        u = members[i]
        if N_t[u] < n_c:
            continue
        du = math.sqrt(N_t[u] + eta_a)
        for j in range(i + 1, n):
            v = members[j]
            if N_t[v] < n_c:
                continue
            a, b = (u, v) if u < v else (v, u)
            dt = D_mat[a, b]
            if dt > 0.0 and ((dt * inv_z) / (du * math.sqrt(N_t[v] + eta_a))) >= tau_e:
                deg[i] += 1
                deg[j] += 1
    indptr = np.zeros(n + 1, dtype=np.int64)
    acc = 0
    for i in range(n):
        acc += deg[i]
        indptr[i + 1] = acc
    indices = np.empty(acc, dtype=np.int64)
    weights = np.empty(acc, dtype=np.float64)
    cur = indptr[:-1].copy()
    for i in range(n):
        u = members[i]
        if N_t[u] < n_c:
            continue
        du = math.sqrt(N_t[u] + eta_a)
        for j in range(i + 1, n):
            v = members[j]
            if N_t[v] < n_c:
                continue
            a, b = (u, v) if u < v else (v, u)
            dt = D_mat[a, b]
            if dt > 0.0:
                w = (dt * inv_z) / (du * math.sqrt(N_t[v] + eta_a))
                if w >= tau_e:
                    pi = cur[i]
                    indices[pi] = j
                    weights[pi] = w
                    cur[i] = pi + 1
                    pj = cur[j]
                    indices[pj] = i
                    weights[pj] = w
                    cur[j] = pj + 1
    return indptr, indices, weights


@njit(cache=True)
def ht_insert_pairs_nb(
    pos_buf: np.ndarray, c_t: int, zc: float, ht_keys: np.ndarray, ht_vals: np.ndarray, ht_count: int
) -> int:
    mask = ht_keys.shape[0] - 1
    cnt = ht_count
    for i in range(c_t):
        u = int(pos_buf[i])
        u_hi = u << 32
        for j in range(i + 1, c_t):
            key = u_hi | int(pos_buf[j])
            slot = ((key * 2654435761) ^ (key >> 16)) & mask
            while True:
                k_cur = ht_keys[slot]
                if k_cur == key:
                    ht_vals[slot] += zc
                    break
                if k_cur == -1:
                    ht_keys[slot] = key
                    ht_vals[slot] = zc
                    cnt += 1
                    break
                slot = (slot + 1) & mask
    return cnt


@njit(cache=True)
def ht_prune_nb(ht_keys: np.ndarray, ht_vals: np.ndarray, thresh: float, max_keep: int) -> int:
    cap = ht_keys.shape[0]
    mask = cap - 1
    n_live = 0
    for s in range(cap):
        if ht_keys[s] >= 0 and ht_vals[s] >= thresh:
            n_live += 1
    if n_live == 0:
        for s in range(cap):
            ht_keys[s] = -1
            ht_vals[s] = 0.0
        return 0
    k_tmp = np.empty(n_live, dtype=np.int64)
    v_tmp = np.empty(n_live, dtype=np.float64)
    p = 0
    for s in range(cap):
        k = ht_keys[s]
        if k >= 0:
            v = ht_vals[s]
            if v >= thresh:
                k_tmp[p] = k
                v_tmp[p] = v
                p += 1
            ht_keys[s] = -1
            ht_vals[s] = 0.0
    cut = thresh
    if n_live > max_keep and max_keep > 0:
        v_sorted = np.sort(v_tmp)
        cut = v_sorted[n_live - max_keep]
    cnt = 0
    for i in range(n_live):
        v = v_tmp[i]
        if v > cut or (v == cut and cnt < max_keep):
            key = k_tmp[i]
            slot = ((key * 2654435761) ^ (key >> 16)) & mask
            while ht_keys[slot] != -1:
                slot = (slot + 1) & mask
            ht_keys[slot] = key
            ht_vals[slot] = v
            cnt += 1
    return cnt


@njit(cache=True, fastmath=True)
def ht_to_csr_nb(
    ht_keys: np.ndarray, ht_vals: np.ndarray, N_t: np.ndarray, inv_z: float, eta_a: float, n_c: float, tau_e: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    L = N_t.shape[0]
    l2i = np.full(L, -1, dtype=np.int64)
    n_v = 0
    for ell in range(L):
        if N_t[ell] >= n_c:
            l2i[ell] = n_v
            n_v += 1
    V_arr = np.empty(n_v, dtype=np.int64)
    denom = np.empty(n_v, dtype=np.float64)
    k_v = 0
    for ell in range(L):
        if l2i[ell] >= 0:
            V_arr[k_v] = ell
            denom[k_v] = math.sqrt(N_t[ell] + eta_a)
            k_v += 1
    if n_v < 2:
        return V_arr, np.zeros(n_v + 1, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    cap = ht_keys.shape[0]
    deg = np.zeros(n_v, dtype=np.int64)
    for s in range(cap):
        key = ht_keys[s]
        if key < 0:
            continue
        u = key >> 32
        v = key & 0xFFFFFFFF
        iu = l2i[u]
        iv = l2i[v]
        if iu >= 0 and iv >= 0:
            w = (ht_vals[s] * inv_z) / (denom[iu] * denom[iv])
            if w >= tau_e:
                deg[iu] += 1
                deg[iv] += 1
    indptr = np.zeros(n_v + 1, dtype=np.int64)
    acc = 0
    for i in range(n_v):
        acc += deg[i]
        indptr[i + 1] = acc
    indices = np.empty(acc, dtype=np.int64)
    weights = np.empty(acc, dtype=np.float64)
    cur = indptr[:-1].copy()
    for s in range(cap):
        key = ht_keys[s]
        if key < 0:
            continue
        u = key >> 32
        v = key & 0xFFFFFFFF
        iu = l2i[u]
        iv = l2i[v]
        if iu >= 0 and iv >= 0:
            w = (ht_vals[s] * inv_z) / (denom[iu] * denom[iv])
            if w >= tau_e:
                pi = cur[iu]
                indices[pi] = iv
                weights[pi] = w
                cur[iu] = pi + 1
                pj = cur[iv]
                indices[pj] = iu
                weights[pj] = w
                cur[iv] = pj + 1
    return V_arr, indptr, indices, weights


@njit(cache=True, fastmath=True)
def ht_subgraph_to_csr_nb(
    members: np.ndarray, ht_keys: np.ndarray, ht_vals: np.ndarray, N_t: np.ndarray, inv_z: float, eta_a: float, n_c: float, tau_e: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = members.shape[0]
    mask = ht_keys.shape[0] - 1
    deg = np.zeros(n, dtype=np.int64)
    for i in range(n):
        u = int(members[i])
        if N_t[u] < n_c:
            continue
        du = math.sqrt(N_t[u] + eta_a)
        for j in range(i + 1, n):
            v = int(members[j])
            if N_t[v] < n_c:
                continue
            a, b = (u, v) if u < v else (v, u)
            key = (a << 32) | b
            slot = ((key * 2654435761) ^ (key >> 16)) & mask
            dt = 0.0
            while True:
                kc = ht_keys[slot]
                if kc == key:
                    dt = ht_vals[slot]
                    break
                if kc == -1:
                    break
                slot = (slot + 1) & mask
            if dt > 0.0 and ((dt * inv_z) / (du * math.sqrt(N_t[v] + eta_a))) >= tau_e:
                deg[i] += 1
                deg[j] += 1
    indptr = np.zeros(n + 1, dtype=np.int64)
    acc = 0
    for i in range(n):
        acc += deg[i]
        indptr[i + 1] = acc
    indices = np.empty(acc, dtype=np.int64)
    weights = np.empty(acc, dtype=np.float64)
    cur = indptr[:-1].copy()
    for i in range(n):
        u = int(members[i])
        if N_t[u] < n_c:
            continue
        du = math.sqrt(N_t[u] + eta_a)
        for j in range(i + 1, n):
            v = int(members[j])
            if N_t[v] < n_c:
                continue
            a, b = (u, v) if u < v else (v, u)
            key = (a << 32) | b
            slot = ((key * 2654435761) ^ (key >> 16)) & mask
            dt = 0.0
            while True:
                kc = ht_keys[slot]
                if kc == key:
                    dt = ht_vals[slot]
                    break
                if kc == -1:
                    break
                slot = (slot + 1) & mask
            if dt > 0.0:
                w = (dt * inv_z) / (du * math.sqrt(N_t[v] + eta_a))
                if w >= tau_e:
                    pi = cur[i]
                    indices[pi] = j
                    weights[pi] = w
                    cur[i] = pi + 1
                    pj = cur[j]
                    indices[pj] = i
                    weights[pj] = w
                    cur[j] = pj + 1
    return indptr, indices, weights


@njit(cache=True, inline="always")
def _opt_1d_hist(
    hp: np.ndarray, hn: np.ndarray, G: int, inv_z: float, beta2: float,
    pen: np.ndarray, grid: np.ndarray, idx_default: int, rho_min: float,
) -> tuple[float, float]:
    n_pos = 0.0
    for b in range(G + 1):
        n_pos += hp[b]
    n_pos *= inv_z
    tp_c = 0.0
    fp_c = 0.0
    tp_def = 0.0
    # First pass from G down to 1 to find tp at idx_default (bin idx_default + 1)
    for g in range(G - 1, -1, -1):
        tp_c += hp[g + 1] * inv_z
        if g == idx_default:
            tp_def = tp_c
    rec_floor = rho_min * (tp_def / (n_pos if n_pos > 1e-8 else 1e-8)) - 1e-12
    inv_np = 1.0 / (n_pos if n_pos > 1e-8 else 1e-8)
    tp_c = 0.0
    fp_c = 0.0
    best_obj = -1e18
    best_g = idx_default
    for g in range(G - 1, -1, -1):
        tp_c += hp[g + 1] * inv_z
        fp_c += hn[g + 1] * inv_z
        if g == idx_default or (tp_c * inv_np) >= rec_floor:
            fn_c = n_pos - tp_c
            if fn_c < 0.0:
                fn_c = 0.0
            obj = ((1.0 + beta2) * tp_c) / ((1.0 + beta2) * tp_c + beta2 * fn_c + fp_c + 1e-8) - pen[g]
            if obj >= best_obj - 1e-15:
                if obj > best_obj + 1e-15 or g < best_g:
                    best_obj = obj
                    best_g = g
    return grid[best_g], n_pos


@njit(cache=True, fastmath=True)
def calibrate_nb(
    H_pos: np.ndarray, H_neg: np.ndarray, inv_z: float, beta2: float,
    pen: np.ndarray, grid: np.ndarray, idx_default: int, rho_min: float,
    nmp: float, default_theta: float, hierarchical: bool,
    l2ord: np.ndarray, n_k: int, subset_idx: np.ndarray, thetas: np.ndarray,
) -> int:
    L = H_pos.shape[0]
    G = grid.shape[0]
    gp = np.zeros(G + 1, dtype=np.float64)
    gn = np.zeros(G + 1, dtype=np.float64)
    use_hier = hierarchical and (n_k > 1) and (l2ord.shape[0] == L)
    if use_hier:
        cp = np.zeros((n_k, G + 1), dtype=np.float64)
        cn = np.zeros((n_k, G + 1), dtype=np.float64)
        csz = np.zeros(n_k, dtype=np.int64)
        for ell in range(L):
            oi = l2ord[ell]
            csz[oi] += 1
            for b in range(G + 1):
                vp = H_pos[ell, b]
                vn = H_neg[ell, b]
                gp[b] += vp
                gn[b] += vn
                cp[oi, b] += vp
                cn[oi, b] += vn
    else:
        cp = np.zeros((1, 1), dtype=np.float64)
        cn = np.zeros((1, 1), dtype=np.float64)
        csz = np.zeros(1, dtype=np.int64)
        for ell in range(L):
            for b in range(G + 1):
                gp[b] += H_pos[ell, b]
                gn[b] += H_neg[ell, b]

    th_g_star, n_g = _opt_1d_hist(gp, gn, G, inv_z, beta2, pen, grid, idx_default, rho_min)
    th_glob = (n_g * th_g_star + nmp * default_theta) / (n_g + nmp)

    c_priors = np.full(n_k if use_hier else 1, th_glob, dtype=np.float64)
    if use_hier:
        for c in range(n_k):
            if csz[c] >= 2:
                th_c, n_c = _opt_1d_hist(cp[c], cn[c], G, inv_z, beta2, pen, grid, idx_default, rho_min)
                c_priors[c] = (n_c * th_c + nmp * th_glob) / (n_c + nmp)

    changed = 0
    n_sub = subset_idx.shape[0]
    if n_sub > 0:
        for i in range(n_sub):
            ell = subset_idx[i]
            th_s, n_p = _opt_1d_hist(H_pos[ell], H_neg[ell], G, inv_z, beta2, pen, grid, idx_default, rho_min)
            prior = c_priors[l2ord[ell]] if use_hier else th_glob
            w = n_p / (n_p + nmp)
            th_new = w * th_s + (1.0 - w) * prior
            if abs(th_new - thetas[ell]) > 1e-12:
                changed = 1
            thetas[ell] = th_new
    else:
        for ell in range(L):
            th_s, n_p = _opt_1d_hist(H_pos[ell], H_neg[ell], G, inv_z, beta2, pen, grid, idx_default, rho_min)
            prior = c_priors[l2ord[ell]] if use_hier else th_glob
            w = n_p / (n_p + nmp)
            th_new = w * th_s + (1.0 - w) * prior
            if abs(th_new - thetas[ell]) > 1e-12:
                changed = 1
            thetas[ell] = th_new
    return changed


@njit(cache=True, fastmath=True)
def modularity_csr_nb(indptr: np.ndarray, indices: np.ndarray, weights: np.ndarray, comm: np.ndarray, resolution: float) -> float:
    n = indptr.shape[0] - 1
    if n <= 0:
        return 0.0
    max_c = 0
    deg = np.zeros(n, dtype=np.float64)
    m2 = 0.0
    for u in range(n):
        c = comm[u]
        if c > max_c:
            max_c = c
        s = 0.0
        for e in range(indptr[u], indptr[u + 1]):
            s += weights[e]
        deg[u] = s
        m2 += s
    if m2 <= 0.0:
        return 0.0
    c_tot = np.zeros(max_c + 1, dtype=np.float64)
    c_in = np.zeros(max_c + 1, dtype=np.float64)
    for u in range(n):
        cu = comm[u]
        c_tot[cu] += deg[u]
        for e in range(indptr[u], indptr[u + 1]):
            if comm[indices[e]] == cu:
                c_in[cu] += weights[e]
    q = 0.0
    inv_m2 = 1.0 / m2
    for c in range(max_c + 1):
        if c_tot[c] > 0.0:
            t = c_tot[c] * inv_m2
            q += c_in[c] * inv_m2 - resolution * t * t
    return q


@njit(cache=True, fastmath=True)
def _greedy_csr_passes(
    indptr: np.ndarray, indices: np.ndarray, weights: np.ndarray,
    deg: np.ndarray, m2: float, comm: np.ndarray, c_tot: np.ndarray,
    resolution: float, max_passes: int,
) -> bool:
    n = indptr.shape[0] - 1
    nbr_w = np.zeros(c_tot.shape[0], dtype=np.float64)
    touched = np.empty(n, dtype=np.int64)
    any_moved = False
    inv_m2 = resolution / m2
    for _ in range(max_passes):
        moved = False
        for u in range(n):
            k_u = deg[u]
            if k_u <= 0.0:
                continue
            cur_c = comm[u]
            nt = 0
            for e in range(indptr[u], indptr[u + 1]):
                v = indices[e]
                if v != u:
                    vc = comm[v]
                    if nbr_w[vc] == 0.0:
                        touched[nt] = vc
                        nt += 1
                    nbr_w[vc] += weights[e]
            w_cur = nbr_w[cur_c]
            c_cur_m = c_tot[cur_c] - k_u
            best_c = cur_c
            best_gain = 1e-12
            for ti in range(nt):
                cand_c = touched[ti]
                if cand_c != cur_c:
                    gain = (nbr_w[cand_c] - w_cur) - k_u * (c_tot[cand_c] - c_cur_m) * inv_m2
                    if gain > best_gain:
                        best_gain = gain
                        best_c = cand_c
                nbr_w[cand_c] = 0.0
            if best_c != cur_c:
                c_tot[cur_c] -= k_u
                c_tot[best_c] += k_u
                comm[u] = best_c
                moved = True
                any_moved = True
        if not moved:
            break
    return any_moved


@njit(cache=True, fastmath=True)
def louvain_csr_nb(
    indptr: np.ndarray, indices: np.ndarray, weights: np.ndarray,
    init_comm: np.ndarray, resolution: float, warm_only: bool,
) -> np.ndarray:
    n0 = indptr.shape[0] - 1
    if n0 <= 1:
        return np.arange(n0, dtype=np.int64)
    if warm_only:
        comm = init_comm.copy()
        deg = np.zeros(n0, dtype=np.float64)
        m2 = 0.0
        max_c = 0
        for u in range(n0):
            if comm[u] > max_c:
                max_c = comm[u]
            s = 0.0
            for e in range(indptr[u], indptr[u + 1]):
                s += weights[e]
            deg[u] = s
            m2 += s
        if m2 <= 0.0:
            return comm
        c_tot = np.zeros(max_c + 1, dtype=np.float64)
        for u in range(n0):
            c_tot[comm[u]] += deg[u]
        _greedy_csr_passes(indptr, indices, weights, deg, m2, comm, c_tot, resolution, 5)
        return comm

    cur_indptr, cur_indices, cur_weights = indptr, indices, weights
    cur_loops = np.zeros(n0, dtype=np.float64)
    node_map = np.arange(n0, dtype=np.int64)
    for _lvl in range(8):
        n = cur_indptr.shape[0] - 1
        deg = np.zeros(n, dtype=np.float64)
        m2 = 0.0
        for u in range(n):
            s = 2.0 * cur_loops[u]
            for e in range(cur_indptr[u], cur_indptr[u + 1]):
                s += cur_weights[e]
            deg[u] = s
            m2 += s
        if m2 <= 0.0:
            break
        comm = np.arange(n, dtype=np.int64)
        c_tot = deg.copy()
        if not _greedy_csr_passes(cur_indptr, cur_indices, cur_weights, deg, m2, comm, c_tot, resolution, 10):
            break
        remap = np.full(n, -1, dtype=np.int64)
        k = 0
        for u in range(n):
            c = comm[u]
            if remap[c] == -1:
                remap[c] = k
                k += 1
            comm[u] = remap[c]
        for orig in range(n0):
            node_map[orig] = comm[node_map[orig]]
        if k == n or k <= 1:
            break
        new_loops = np.zeros(k, dtype=np.float64)
        mat = np.zeros((k, k), dtype=np.float64)
        for u in range(n):
            cu = comm[u]
            new_loops[cu] += cur_loops[u]
            for e in range(cur_indptr[u], cur_indptr[u + 1]):
                cv = comm[cur_indices[e]]
                w = cur_weights[e]
                if cu == cv:
                    new_loops[cu] += 0.5 * w
                else:
                    mat[cu, cv] += w
        nnz = 0
        for i in range(k):
            for j in range(k):
                if mat[i, j] > 0.0:
                    nnz += 1
        new_indptr = np.zeros(k + 1, dtype=np.int64)
        new_indices = np.empty(nnz, dtype=np.int64)
        new_weights = np.empty(nnz, dtype=np.float64)
        pos = 0
        for i in range(k):
            for j in range(k):
                if mat[i, j] > 0.0:
                    new_indices[pos] = j
                    new_weights[pos] = mat[i, j]
                    pos += 1
            new_indptr[i + 1] = pos
        cur_indptr, cur_indices, cur_weights, cur_loops = new_indptr, new_indices, new_weights, new_loops
    return node_map


def warmup_all_kernels() -> None:
    """Load/compile cached LLVM Python entrypoints once at module import."""
    x = np.ones(4, dtype=np.float64)
    yt = np.array([1, 0, 0, 0], dtype=np.int8)
    sf = np.ones((3, 4), dtype=np.float64)
    ff = np.zeros((4, 8), dtype=np.float64)
    fi = np.zeros((2, 8), dtype=np.int64)
    V_R = np.zeros((4, 4)); V_T = np.zeros((4, 4))
    aWR = np.zeros((2, 4)); aWT = np.zeros((4, 2))
    lf = np.zeros((N_LF, 4)); lf[LF_ALPHA] = 1.0; lf[LF_Z] = 1.0; lf[LF_THETA] = 0.5
    li = np.zeros((N_LI, 4), dtype=np.int64); li[LI_PERM] = np.arange(4); li[LI_INVPERM] = np.arange(4); li[LI_L2SLOT] = -1
    lb = np.zeros((N_LB, 4), dtype=np.int8)
    af = np.zeros((N_AF, 2)); af[AF_ALPHA] = 1.0; af[AF_Z] = 1.0; af[AF_WPOS] = 1.0; af[AF_MSIZE] = 2.0
    ai = np.zeros((N_AI, 2), dtype=np.int64)
    ab = np.zeros((N_AB, 2), dtype=np.int8); ab[AB_COMM] = 1
    adwb = np.zeros((10, ADW_CAP, 4), dtype=np.float64)
    df = np.zeros((N_DF, 10)); di = np.zeros((N_DI, 10), dtype=np.int64)
    coff = np.array([0, 2, 4], dtype=np.int64)
    s1 = np.ones(2); pi = np.full(4, 0.1)
    Hp = np.zeros((4, 18)); Hn = np.zeros((4, 18)); Dm = np.zeros((4, 4)); pmf = np.zeros(4)
    fp = np.array([0.08, 0.08, 0.001, 0.995, 1.0, 0.005, -2.2, 0.998, 0.996, 0.001, 0.002, 0.05], dtype=np.float64)
    ip = np.array([0, 0, 10, 1, 4, 4, FL_DENSE | FL_FAST_UPD | FL_DO_CAL | FL_DO_SCALER | FL_DO_COOC | FL_DENSE_PAIRS, 17, 1], dtype=np.int64)
    stf = np.array([1.0, 0.9999, 0.01, 10.0, 1.0, 0.998, 1.0, 0.999, 0.0, 1.0, 0.0, 0.0, 0.998, 0.85, 5.3, 1.0], dtype=np.float64)
    sti = np.array([2, 2, 0, 1, 0, 0, 32, 2, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    rf = np.zeros((4, 4), dtype=np.float64)
    ri = np.zeros((4, 7), dtype=np.int64)

    n_nz, n_nz_p, _, _, _, _, _ = step_predict_nb(x, sf, ff, fi, V_R, V_T, aWR, aWT, lf, li, lb, af, ai, ab, coff, s1, pi, fp, ip, stf, sti)
    step_learn_nb(x, yt, sf, ff, fi, V_R, V_T, aWR, aWT, lf, li, lb, af, ai, ab, adwb, df, di, coff, pi, Hp, Hn, Dm, pmf, fp, ip, stf, sti, rf, ri, 0, n_nz, n_nz_p)
    step_update_only_nb(x, yt, sf, ff, fi, V_R, V_T, aWR, aWT, lf, li, lb, af, ai, ab, adwb, df, di, coff, pi, Hp, Hn, Dm, pmf, fp, ip, stf, sti, n_nz, n_nz_p, 1, 1.0)
    single_cluster_replay_nb(x, sf, ff, fi, V_R, V_T, aWR, aWT, 0, 0, 2, True, True, 1.0, 0.0, lf, li, lb, af, ai, yt, pi, fp, ip, stf, sti, Hp, Hn)
    scaler_update_nb(x, fi, n_nz, sf, stf)

    PT = np.zeros((4, 4)); Qm = np.zeros((4, 4)); GQm = np.zeros((4, 4)); GP = np.zeros(4)
    fs1 = np.zeros(4); ffr = np.zeros(4); ffc = np.zeros(4); fdl = np.zeros(4)
    fll = np.zeros(2); flf = np.zeros(2); fbt = np.zeros(2)
    fst = np.zeros(2, dtype=np.int64); fsl = np.zeros(2, dtype=np.int64); fsm = np.ones(2, dtype=np.int64)
    aw = np.array([0], dtype=np.int64)
    fm_apply_nb(PT, 1.0, Qm, ff, fi, n_nz, True, lf, li, lb, coff, s1, pi, fs1, ffr, ffc, fdl, fbt, aw, 1, True, False, True, 0, 0)
    fm_update_full_nb(Qm, GQm, PT, GP, 1.0, 1.0, ff, fi, n_nz, True, lf, li, lb, coff, yt, pi, fs1, ffr, ffc, fdl, fll, flf, fbt, fst, fsl, fsm, aw, 1, 0, True, 200, 1, 1000, 0.005, 0.08, 0.02, 0.002, 0.995, 1.0, 0, 0)

    kmeans_pp_dists_nb(np.eye(4, dtype=np.float64), 2, 10, 42)
    dense_cooc_to_csr_nb(Dm, np.ones(4), 1.0, 5.0, 0.5, 0.01)
    dense_subgraph_to_csr_nb(np.array([0, 1], dtype=np.int64), Dm, np.ones(4), 1.0, 5.0, 0.5, 0.01)
    indp = np.array([0, 1, 2], dtype=np.int64); indi = np.array([1, 0], dtype=np.int64); indw = np.array([1.0, 1.0])
    modularity_csr_nb(indp, indi, indw, np.array([0, 0], dtype=np.int64), 1.0)
    louvain_csr_nb(indp, indi, indw, np.array([0, 1], dtype=np.int64), 1.0, False)
    hk = np.full(16, -1, dtype=np.int64); hv = np.zeros(16, dtype=np.float64)
    hc = ht_insert_pairs_nb(np.array([0, 1], dtype=np.int64), 2, 1.0, hk, hv, 0)
    ht_to_csr_nb(hk, hv, np.ones(4), 1.0, 5.0, 0.5, 0.01)
    ht_subgraph_to_csr_nb(np.array([0, 1], dtype=np.int64), hk, hv, np.ones(4), 1.0, 5.0, 0.5, 0.01)
    ht_prune_nb(hk, hv, 0.05, 8)
    grd = np.round(np.arange(0.05, 0.851, 0.05), 4)
    pen = 0.02 * ((grd - 0.5) ** 2)
    calibrate_nb(Hp, Hn, 1.0, 0.4225, pen, grd, 9, 0.90, 10.0, 0.5, True, np.array([0, 0, 1, 1], dtype=np.int64), 2, np.empty(0, dtype=np.int64), np.full(4, 0.5))
