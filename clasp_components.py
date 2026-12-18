"""Core streaming components for Lean CLASP v2.

Uses ``clasp_kernels`` (Numba CSR Louvain, modularity & k-means++) alongside
Numba-ready contiguous state arrays.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from clasp_kernels import (
    calibrate_nb,
    dense_cooc_to_csr_nb,
    dense_subgraph_to_csr_nb,
    ht_insert_pairs_nb,
    ht_prune_nb,
    ht_subgraph_to_csr_nb,
    ht_to_csr_nb,
    kmeans_pp_dists_nb,
    louvain_csr_nb,
    modularity_csr_nb,
)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable vectorized logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.minimum(30.0, np.maximum(-30.0, z))))


def sigmoid_scalar(z: float) -> float:
    """Numerically stable scalar logistic sigmoid."""
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def validate_feature_vector(
    x: Sequence[float], n_features: Optional[int] = None
) -> np.ndarray:
    """Validate and return a 1-D finite float64 feature vector."""
    if isinstance(x, np.ndarray) and x.dtype == np.float64 and x.ndim == 1:
        vec = x
    else:
        vec = np.asarray(x, dtype=np.float64)
        if vec.ndim != 1:
            raise ValueError("x must be a one-dimensional feature vector")
    if vec.size == 0:
        raise ValueError("x must contain at least one feature")
    if n_features is not None and vec.size != int(n_features):
        raise ValueError(f"x has {vec.size} features; expected {int(n_features)}")
    if not math.isfinite(float(vec.sum())) and not bool(np.isfinite(vec).all()):
        raise ValueError("x must contain only finite values")
    return vec


def positive_label_mask(y: Iterable[int], n_labels: int) -> np.ndarray:
    """Normalize a dense binary vector or an iterable of positive label indices."""
    if (
        isinstance(y, np.ndarray)
        and y.dtype == np.int8
        and y.ndim == 1
        and y.size == n_labels
        and (n_labels == 0 or (int(y.min()) >= 0 and int(y.max()) <= 1))
    ):
        return y

    if isinstance(y, (set, frozenset)):
        indices = list(y)
    else:
        arr = np.asarray(y)
        if arr.ndim == 0:
            arr = np.asarray(list(y))
        if arr.ndim != 1:
            raise ValueError("y must be one-dimensional")
        if arr.size == n_labels:
            num = arr.astype(np.float64, copy=False)
            if bool(np.isfinite(num).all()) and bool(
                np.all((num == 0.0) | (num == 1.0))
            ):
                return num.astype(np.int8, copy=False)
        indices = arr.tolist()

    out = np.zeros(n_labels, dtype=np.int8)
    for raw in indices:
        val = float(raw)
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError("label indices must be finite integers")
        lbl = int(val)
        if lbl < 0 or lbl >= n_labels:
            raise ValueError(f"label {lbl} is outside [0, {n_labels})")
        out[lbl] = 1
    return out


class SparseRMSScalerV2:
    """Single shared sparse RMS scaler with exact O(nnz) per-coordinate lazy decay."""

    __slots__ = ("d", "decay_rate", "gamma", "floor", "clip", "Z", "c_tilde", "v_tilde", "inv_rms")

    def __init__(
        self, d: int, decay_rate: float = 1e-4, floor: float = 0.01, clip: float = 10.0
    ) -> None:
        self.d = int(d)
        self.decay_rate = float(decay_rate)
        self.gamma = 2.0 ** (-self.decay_rate) if self.decay_rate > 0.0 else 1.0
        self.floor = float(floor)
        self.clip = float(clip)
        self.reset()

    def reset(self) -> None:
        self.Z = 1.0
        if hasattr(self, "c_tilde"):
            self.c_tilde[:] = 0.0
            self.v_tilde[:] = 0.0
            self.inv_rms[:] = 1.0
        else:
            self.c_tilde = np.zeros(self.d, dtype=np.float64)
            self.v_tilde = np.zeros(self.d, dtype=np.float64)
            self.inv_rms = np.ones(self.d, dtype=np.float64)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.transform_with_nz(x)[0]

    def transform_with_nz(
        self, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (phi, nz_indices, phi_nz) in a single nonzero scan."""
        nz = x.nonzero()[0]
        n_nz = nz.size
        if n_nz == 0:
            return np.zeros(self.d, dtype=np.float64), nz, np.empty(0, dtype=np.float64)
        if n_nz == self.d:
            vals = np.minimum(self.clip, np.maximum(-self.clip, x * self.inv_rms))
            return vals, nz, vals
        out = np.zeros(self.d, dtype=np.float64)
        vals = np.minimum(self.clip, np.maximum(-self.clip, x[nz] * self.inv_rms[nz]))
        out[nz] = vals
        return out, nz, vals

    def update(self, x: np.ndarray, nz: Optional[np.ndarray] = None) -> None:
        if self.gamma < 1.0:
            self.Z /= self.gamma
            if self.Z > 1e100:
                inv = 1.0 / self.Z
                self.c_tilde *= inv
                self.v_tilde *= inv
                self.Z = 1.0
        if nz is None:
            nz = x.nonzero()[0]
        if nz.size == 0:
            return
        z = self.Z
        if nz.size == self.d:
            self.c_tilde += z
            self.v_tilde += z * (x * x)
            rms = np.sqrt(np.maximum(0.0, self.v_tilde / np.maximum(z, self.c_tilde)))
            np.divide(1.0, np.maximum(self.floor, rms), out=self.inv_rms)
        else:
            x_nz = x[nz]
            c_new = self.c_tilde[nz] + z
            v_new = self.v_tilde[nz] + z * (x_nz * x_nz)
            self.c_tilde[nz] = c_new
            self.v_tilde[nz] = v_new
            rms = np.sqrt(np.maximum(0.0, v_new / np.maximum(z, c_new)))
            self.inv_rms[nz] = 1.0 / np.maximum(self.floor, rms)


class ADWINV2:
    """One-sided degradation ADWIN with block-buffered O(1) updates and exact t_cut."""

    __slots__ = (
        "delta", "delta_drift", "max_buckets", "min_subwindow", "check_interval",
        "buckets", "width", "total", "variance", "n_inserts",
        "_bn", "_bs", "_bv", "_bt",
    )

    def __init__(
        self,
        delta: float = 0.002,
        delta_drift: float = 0.05,
        max_buckets: int = 5,
        min_subwindow: int = 10,
        check_interval: int = 32,
    ) -> None:
        self.delta = float(delta)
        self.delta_drift = float(delta_drift)
        self.max_buckets = int(max_buckets)
        self.min_subwindow = int(min_subwindow)
        self.check_interval = int(check_interval)
        self.reset()

    def reset(self) -> None:
        self.buckets: List[List[float]] = []
        self.width = 0
        self.total = 0.0
        self.variance = 0.0
        self.n_inserts = 0
        self._bn = 0
        self._bs = 0.0
        self._bv = 0.0
        self._bt = 0.0

    @property
    def estimation(self) -> float:
        return self.total / self.width if self.width > 0 else 0.0

    def _compress(self) -> None:
        i = 0
        buckets = self.buckets
        max_b = self.max_buckets
        n_b = len(buckets)
        while i < n_b:
            sz = buckets[i][0]
            j = i + 1
            while j < n_b and buckets[j][0] == sz:
                j += 1
            if (j - i) > max_b:
                n1, s1, v1, t1 = buckets[j - 2]
                n2, s2, v2, t2 = buckets[j - 1]
                n = n1 + n2
                diff = (s1 / n1) - (s2 / n2)
                buckets[j - 2] = [n, s1 + s2, v1 + v2 + (n1 * n2 / n) * diff * diff, t1 if t1 < t2 else t2]
                del buckets[j - 1]
                n_b -= 1
                i = j - 2
            else:
                break

    def _recompute_stats(self) -> None:
        if not self.buckets:
            self.width = 0
            self.total = 0.0
            self.variance = 0.0
            return
        n_acc = s_acc = v_acc = 0.0
        for bn, bs, bv, _ in self.buckets:
            if n_acc == 0.0:
                n_acc, s_acc, v_acc = bn, bs, bv
            else:
                n_tot = n_acc + bn
                diff = (s_acc / n_acc) - (bs / bn)
                v_acc += bv + (n_acc * bn / n_tot) * diff * diff
                n_acc = n_tot
                s_acc += bs
        self.width = int(round(n_acc))
        self.total = s_acc
        self.variance = max(0.0, v_acc)

    def update(
        self, val: float, t_step: int, delta_override: Optional[float] = None
    ) -> Tuple[bool, int]:
        fval = float(val)
        self.n_inserts += 1
        w = self.width
        if w > 0:
            diff0 = fval - (self.total / w)
            self.variance += (w / (w + 1.0)) * diff0 * diff0
        self.width = w + 1
        self.total += fval

        # Accumulate into scalar block buffer (zero list ops on check_interval-1 of steps)
        bn = self._bn
        if bn == 0:
            self._bn = 1
            self._bs = fval
            self._bv = 0.0
            self._bt = float(t_step)
        else:
            d_b = fval - (self._bs / bn)
            self._bv += (bn / (bn + 1.0)) * d_b * d_b
            self._bs += fval
            self._bn = bn + 1

        if self._bn < self.check_interval:
            return False, t_step

        self.buckets.insert(0, [float(self._bn), self._bs, self._bv, self._bt])
        self._bn = 0
        self._bs = self._bv = 0.0
        self._compress()
        return self._check_cut(t_step, delta_override)

    def push_ready_block(
        self, bn: float, bs: float, bv: float, bt: float, t_step: int, delta_override: Optional[float] = None
    ) -> Tuple[bool, int]:
        """Accept a pre-accumulated Welford block from the Numba hot loop."""
        self.n_inserts += int(bn)
        w = float(self.width)
        if w > 0.0:
            n_tot = w + bn
            diff = (self.total / w) - (bs / bn)
            self.variance += bv + (w * bn / n_tot) * diff * diff
            self.width = int(round(n_tot))
            self.total += bs
        else:
            self.width = int(round(bn))
            self.total = bs
            self.variance = bv
        self.buckets.insert(0, [bn, bs, bv, bt])
        self._compress()
        return self._check_cut(t_step, delta_override)

    def _check_cut(self, t_step: int, delta_override: Optional[float] = None) -> Tuple[bool, int]:
        min_sw = self.min_subwindow
        if self.width < 2 * min_sw or len(self.buckets) < 2:
            return False, t_step

        delta_use = delta_override if delta_override is not None else self.delta
        alarm = False
        t_cut = t_step

        while self.width >= 2 * min_sw and len(self.buckets) >= 2:
            cut_found = False
            n_old = s_old = 0.0
            n_new = n_tot = float(self.width)
            s_new = self.total
            var_tot = max(0.0, self.variance / max(1.0, n_tot))
            delta_eff = delta_use / max(1.0, math.log(n_tot + 1.0))
            log_term = math.log(2.0 / max(1e-12, delta_eff))

            for idx in range(len(self.buckets) - 1, 0, -1):
                bn_i, bs_i, _, _ = self.buckets[idx]
                n_old += bn_i
                s_old += bs_i
                n_new -= bn_i
                s_new -= bs_i
                if n_old < min_sw or n_new < min_sw:
                    continue
                m = (n_old * n_new) / (n_old + n_new)
                eps_cut = math.sqrt((2.0 / m) * var_tot * log_term) + (2.0 / (3.0 * m)) * log_term
                diff = (s_new / n_new) - (s_old / n_old)
                if abs(diff) > eps_cut:
                    self.buckets = self.buckets[:idx]
                    self._recompute_stats()
                    if diff > max(eps_cut, self.delta_drift):
                        alarm = True
                        t_cut = int(min(b[3] for b in self.buckets)) if self.buckets else t_step
                    cut_found = True
                    break
            if not cut_found:
                break
        return alarm, t_cut


class BatchEBMonitor:
    """Vectorized binary Empirical-Bernstein admission-cost monitor (v in {0, 1})."""

    __slots__ = ("gamma", "g2", "min_neff", "check_period", "w1", "w2", "wv", "obs", "_tick")

    def __init__(
        self, n: int, lambda_mon: float = 1.0 / 500.0, min_neff: float = 50.0, check_period: int = 32
    ) -> None:
        self.gamma = 2.0 ** (-float(lambda_mon))
        self.g2 = self.gamma * self.gamma
        self.min_neff = float(min_neff)
        self.check_period = int(check_period)
        self.w1 = np.zeros(n, dtype=np.float64)
        self.w2 = np.zeros(n, dtype=np.float64)
        self.wv = np.zeros(n, dtype=np.float64)
        self.obs = np.zeros(n, dtype=np.int64)
        self._tick = 0

    def copy_slot_from(self, dst: int, src_mon: "BatchEBMonitor", src: int) -> None:
        self.w1[dst] = src_mon.w1[src]
        self.w2[dst] = src_mon.w2[src]
        self.wv[dst] = src_mon.wv[src]
        self.obs[dst] = src_mon.obs[src]

    def reset_slots(self, slots: np.ndarray) -> None:
        self.w1[slots] = 0.0
        self.w2[slots] = 0.0
        self.wv[slots] = 0.0
        self.obs[slots] = 0

    def update_and_check(
        self,
        adm_vec: np.ndarray,
        warm_mask: Optional[np.ndarray],
        sizes: np.ndarray,
        delta_loc: float,
    ) -> np.ndarray:
        """Update warm clusters in-place; pass warm_mask=None for zero-copy all-warm fast path."""
        g, g2 = self.gamma, self.g2
        if warm_mask is None:
            self.w1 *= g
            self.w1 += 1.0
            self.w2 *= g2
            self.w2 += 1.0
            self.wv *= g
            self.wv += adm_vec
            self._tick += 1
            if self._tick % self.check_period != 0:
                return np.empty(0, dtype=np.int64)
            neff = (self.w1 * self.w1) / np.maximum(1e-12, self.w2)
            ok = neff >= self.min_neff
            if not np.any(ok):
                return np.empty(0, dtype=np.int64)
            di = np.flatnonzero(ok)
            neff = neff[di]
            mean_v = self.wv[di] / np.maximum(1e-12, self.w1[di])
        else:
            idx = np.flatnonzero(warm_mask)
            if idx.size == 0:
                return np.empty(0, dtype=np.int64)
            self.obs[idx] += 1
            self.w1[idx] = g * self.w1[idx] + 1.0
            self.w2[idx] = g2 * self.w2[idx] + 1.0
            self.wv[idx] = g * self.wv[idx] + adm_vec[idx]
            due = (self.obs[idx] % self.check_period) == 0
            if not np.any(due):
                return np.empty(0, dtype=np.int64)
            di = idx[due]
            neff = (self.w1[di] * self.w1[di]) / np.maximum(1e-12, self.w2[di])
            ok = neff >= self.min_neff
            if not np.any(ok):
                return np.empty(0, dtype=np.int64)
            di = di[ok]
            neff = neff[ok]
            mean_v = self.wv[di] / np.maximum(1e-12, self.w1[di])

        var_v = np.maximum(0.0, mean_v * (1.0 - mean_v))
        lt = math.log(2.0 / max(1e-12, delta_loc))
        eps = np.sqrt(2.0 * var_v * lt / neff) + (7.0 * lt) / (3.0 * np.maximum(1.0, neff - 1.0))
        bad = (mean_v - eps) > (1.0 - 1.0 / sizes[di])
        if not np.any(bad):
            return np.empty(0, dtype=np.int64)
        bad_slots = di[bad]
        self.reset_slots(bad_slots)
        return bad_slots

    def check_only(self, sizes: np.ndarray, delta_loc: float) -> np.ndarray:
        """Periodic EB cost check after stats were updated inline by Numba."""
        self._tick += 1
        if self._tick % self.check_period != 0 or self.w1.size == 0:
            return np.empty(0, dtype=np.int64)
        neff = (self.w1 * self.w1) / np.maximum(1e-12, self.w2)
        ok = neff >= self.min_neff
        if not ok.any():
            return np.empty(0, dtype=np.int64)
        di = ok.nonzero()[0]
        neff = neff[di]
        mean_v = self.wv[di] / np.maximum(1e-12, self.w1[di])
        var_v = np.maximum(0.0, mean_v * (1.0 - mean_v))
        lt = math.log(2.0 / max(1e-12, delta_loc))
        eps = np.sqrt(2.0 * var_v * lt / neff) + (7.0 * lt) / (3.0 * np.maximum(1.0, neff - 1.0))
        bad = (mean_v - eps) > (1.0 - 1.0 / sizes[di])
        if not bad.any():
            return np.empty(0, dtype=np.int64)
        bad_slots = di[bad]
        self.reset_slots(bad_slots)
        return bad_slots


class EBQuantileGateWidth:
    """Scale-invariant Empirical-Bernstein CDF quantile gate width r_t."""

    __slots__ = ("q", "kappa", "gamma", "delta_gate", "u_max", "n_multi", "cap", "pmf", "Z", "w1", "w2", "r_t", "_obs", "_lt")

    def __init__(
        self,
        q: float = 0.85,
        kappa: int = 0,
        lambda_gate: float = 1.0 / 500.0,
        delta_gate: float = 0.01,
        u_max: int = 64,
    ) -> None:
        self.q = float(q)
        self.kappa = int(kappa)
        self.gamma = 2.0 ** (-float(lambda_gate))
        self.delta_gate = float(delta_gate)
        self.u_max = int(u_max)
        self.reset(n_multi=1)

    def reset(self, n_multi: int, keep_r: Optional[int] = None) -> None:
        self.n_multi = max(0, int(n_multi))
        self.cap = min(self.n_multi, self.u_max)
        self.pmf = np.zeros(self.cap + 1, dtype=np.float64)
        self.Z = 1.0
        self.w1 = 0.0
        self.w2 = 0.0
        self._obs = 0
        self._lt = math.log(2.0 / self.delta_gate)
        if self.n_multi == 0:
            self.r_t = 0
        elif keep_r is not None:
            self.r_t = max(1, min(self.n_multi, int(keep_r)))
        else:
            self.r_t = min(self.n_multi, 2 + self.kappa)

    def update(self, m_t: int) -> int:
        if self.n_multi <= 0:
            return 0
        g = self.gamma
        self.Z /= g
        if self.Z > 1e100:
            self.pmf *= 1.0 / self.Z
            self.Z = 1.0
        self.pmf[m_t if m_t < self.cap else self.cap] += self.Z
        self.w1 = g * self.w1 + 1.0
        self.w2 = (g * g) * self.w2 + 1.0
        self._obs += 1
        if (self._obs & 15) != 0:
            return self.r_t

        n_eff = (self.w1 * self.w1) / max(1e-12, self.w2)
        if n_eff < 30.0:
            return self.r_t

        cdf = np.cumsum(self.pmf) / max(1e-12, self.w1 * self.Z)
        lt = self._lt
        c2 = (7.0 * lt) / (3.0 * max(1.0, n_eff - 1.0))

        f_r = float(cdf[self.r_t if self.r_t < self.cap else self.cap])
        fc = min(1.0, max(0.0, f_r))
        need_up = (f_r + math.sqrt(2.0 * max(0.0, fc * (1.0 - fc)) * lt / n_eff) + c2) < self.q
        need_down = False
        if self.r_t > 1:
            idx_p = self.r_t - 1
            f_p = float(cdf[idx_p if idx_p < self.cap else self.cap])
            fp = min(1.0, max(0.0, f_p))
            need_down = (f_p - math.sqrt(2.0 * max(0.0, fp * (1.0 - fp)) * lt / n_eff) - c2) > self.q
        if need_up or need_down:
            hits = (cdf[1:] >= self.q).nonzero()[0]
            q_hat = int(hits[0] + 1) if hits.size > 0 else self.n_multi
            self.r_t = max(1, min(self.n_multi, q_hat + self.kappa))
        return self.r_t


class LazyHistogramCalibrator:
    """Exact O(L * G) lazy-decayed score-bin threshold calibrator."""

    def __init__(
        self,
        L: int,
        lambda_cal: float = 1.0 / 500.0,
        cal_period: int = 200,
        beta_f: float = 1.0,
        eta_hl: float = 0.02,
        rho_min: float = 0.90,
        n_min_pos: float = 20.0,
        default_theta: float = 0.50,
        hierarchical: bool = False,
    ) -> None:
        self.L = int(L)
        self.gamma = 2.0 ** (-float(lambda_cal)) if lambda_cal > 0.0 else 1.0
        self.cal_period = int(cal_period)
        self.beta_f = float(beta_f)
        self.beta2 = self.beta_f * self.beta_f
        self.eta_hl = float(eta_hl)
        self.rho_min = float(rho_min)
        self.n_min_pos = float(n_min_pos)
        self.default_theta = float(default_theta)
        self.hierarchical = bool(hierarchical)

        self.grid = np.round(np.arange(0.05, 0.851, 0.05), 4)
        self.G = len(self.grid)
        self.idx_default = int(np.argmin(np.abs(self.grid - self.default_theta)))
        self.pen = self.eta_hl * ((self.grid - self.default_theta) ** 2)
        self.optimization_attempts = 0
        self.successful_updates = 0
        self.reset_count = 0
        self.reset_all(count_reset=False)

    def reset_all(self, count_reset: bool = True) -> None:
        if hasattr(self, "thetas"):
            self.thetas[:] = self.default_theta
            self.H_pos[:] = 0.0
            self.H_neg[:] = 0.0
        else:
            self.thetas = np.full(self.L, self.default_theta, dtype=np.float64)
            self.H_pos = np.zeros((self.L, self.G + 1), dtype=np.float64)
            self.H_neg = np.zeros((self.L, self.G + 1), dtype=np.float64)
        self.Z = 1.0
        self.steps = 0
        if count_reset:
            self.reset_count += 1

    def reset_labels(self, labels: Sequence[int]) -> None:
        if not labels:
            return
        arr = np.asarray(labels, dtype=np.int64)
        self.H_pos[arr] = 0.0
        self.H_neg[arr] = 0.0
        self.thetas[arr] = self.default_theta
        self.reset_count += 1

    def advance_clock(self) -> None:
        if self.gamma < 1.0:
            self.Z /= self.gamma
            if self.Z > 1e100:
                inv = 1.0 / self.Z
                self.H_pos *= inv
                self.H_neg *= inv
                self.Z = 1.0
        self.steps += 1

    def add_all(self, scores: np.ndarray, y_t: np.ndarray, pos_labels: np.ndarray) -> None:
        """Zero-copy fast path when all L labels are scored."""
        z_cur = self.Z
        bins = (scores * 20.0 + 1e-12).astype(np.int64)
        np.minimum(bins, self.G, out=bins)
        if pos_labels.size > 0:
            self.H_pos[pos_labels, bins[pos_labels]] += z_cur
        neg_idx = ((y_t == 0) & (bins >= 1)).nonzero()[0]
        if neg_idx.size > 0:
            self.H_neg[neg_idx, bins[neg_idx]] += z_cur

    def add_subset(
        self,
        eligible_idx: np.ndarray,
        scores_el: np.ndarray,
        y_t: np.ndarray,
        missed_pos_idx: Optional[np.ndarray] = None,
    ) -> None:
        z_cur = self.Z
        if eligible_idx.size > 0:
            bins = (scores_el * 20.0 + 1e-12).astype(np.int64)
            np.minimum(bins, self.G, out=bins)
            y_el = y_t[eligible_idx]
            pos_i = y_el.nonzero()[0]
            if pos_i.size > 0:
                self.H_pos[eligible_idx[pos_i], bins[pos_i]] += z_cur
            neg_i = ((y_el == 0) & (bins >= 1)).nonzero()[0]
            if neg_i.size > 0:
                self.H_neg[eligible_idx[neg_i], bins[neg_i]] += z_cur
        if missed_pos_idx is not None and missed_pos_idx.size > 0:
            self.H_pos[missed_pos_idx, 0] += z_cur

    def _optimize_hist(self, h_pos: np.ndarray, h_neg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        inv_z = 1.0 / self.Z
        tp = np.cumsum(h_pos[:, :0:-1], axis=1)[:, ::-1] * inv_z
        fp = np.cumsum(h_neg[:, :0:-1], axis=1)[:, ::-1] * inv_z
        n_pos = np.sum(h_pos, axis=1) * inv_z
        fn = np.maximum(0.0, n_pos[:, None] - tp)

        b2 = self.beta2
        obj = ((1.0 + b2) * tp) / ((1.0 + b2) * tp + b2 * fn + fp + 1e-8) - self.pen[None, :]
        rec = tp / np.maximum(1e-8, n_pos[:, None])
        feasible = rec >= (self.rho_min * rec[:, self.idx_default : self.idx_default + 1] - 1e-12)
        feasible[:, self.idx_default] = True
        return self.grid[np.argmax(np.where(feasible, obj, -1e9), axis=1)], n_pos

    def calibrate_fast(
        self,
        l2ord: np.ndarray,
        n_k: int,
        subset_idx: Optional[np.ndarray] = None,
    ) -> None:
        self.optimization_attempts += 1
        sub = subset_idx if subset_idx is not None else np.empty(0, dtype=np.int64)
        changed = calibrate_nb(
            self.H_pos, self.H_neg, 1.0 / self.Z, self.beta2,
            self.pen, self.grid, self.idx_default, self.rho_min,
            self.n_min_pos, self.default_theta, self.hierarchical,
            l2ord, int(n_k), sub, self.thetas,
        )
        if changed:
            self.successful_updates += 1

    def calibrate(
        self,
        clusters: Optional[Sequence[Sequence[int]]] = None,
        subset_labels: Optional[Sequence[int]] = None,
    ) -> None:
        l2ord = np.zeros(self.L, dtype=np.int64)
        n_k = 1
        if self.hierarchical and clusters is not None and len(clusters) > 1:
            n_k = len(clusters)
            for oi, c in enumerate(clusters):
                for ell in c:
                    l2ord[ell] = oi
        sub = np.asarray(subset_labels, dtype=np.int64) if subset_labels is not None else np.empty(0, dtype=np.int64)
        self.calibrate_fast(l2ord, n_k, sub)

    def diagnostics(self) -> Dict[str, object]:
        return {
            "mode": "v2_hier" if self.hierarchical else "v2_flat",
            "grid_size": int(self.G),
            "history_size": int(self.steps),
            "history_capacity": int(self.G + 1),
            "partition_resets": int(self.reset_count),
            "optimization_attempts": int(self.optimization_attempts),
            "successful_updates": int(self.successful_updates),
            "mean_threshold": float(np.mean(self.thetas)),
        }


class LazySparseCooccurrence:
    """Exact O(|Y_t|^2) lazy-decayed sparse co-occurrence + smoothed Ochiai."""

    def __init__(
        self,
        L: int,
        lambda_co: float = 1.0 / 1000.0,
        eta_A: float = 5.0,
        n_c: float = 5.0,
        eps_prune: float = 0.05,
        tau_edge: float = 0.02,
        e_max_mult: int = 50,
        track_pairs: bool = True,
    ) -> None:
        self.L = int(L)
        self.lambda_co = float(lambda_co)
        self.gamma = 2.0 ** (-self.lambda_co) if self.lambda_co > 0.0 else 1.0
        self.eta_A = float(eta_A)
        self.n_c = float(n_c)
        self.eps_prune = float(eps_prune)
        self.tau_edge = float(tau_edge)
        self.e_max = int(e_max_mult) * self.L
        self.track_pairs = bool(track_pairs)

        self.Z = 1.0
        self.W_tilde = 0.0
        self.N_tilde = np.zeros(self.L, dtype=np.float64)
        self.use_dense_pairs = bool(self.track_pairs and self.L <= 512)
        self.D_mat = np.zeros((self.L, self.L), dtype=np.float64) if self.use_dense_pairs else np.zeros((0, 0), dtype=np.float64)
        self.D_tilde: Dict[Tuple[int, int], float] = {}
        if self.track_pairs and not self.use_dense_pairs:
            cap = 1 << max(10, (3 * max(self.e_max, 512)).bit_length())
            self.ht_keys = np.full(cap, -1, dtype=np.int64)
            self.ht_vals = np.zeros(cap, dtype=np.float64)
        else:
            self.ht_keys = np.empty(0, dtype=np.int64)
            self.ht_vals = np.empty(0, dtype=np.float64)
        self.ht_count = 0
        self.raw_pos_counts = np.zeros(self.L, dtype=np.int64)

    def _rescale_if_needed(self) -> None:
        if self.Z > 1e100:
            inv = 1.0 / self.Z
            self.W_tilde *= inv
            self.N_tilde *= inv
            if self.use_dense_pairs:
                self.D_mat *= inv
            elif self.ht_keys.size > 0:
                self.ht_vals *= inv
            else:
                for k in self.D_tilde:
                    self.D_tilde[k] *= inv
            self.Z = 1.0

    def update(self, pos_labels: np.ndarray) -> None:
        if self.gamma < 1.0:
            self.Z /= self.gamma
            if self.Z > 1e100:
                self._rescale_if_needed()
        z = self.Z
        self.W_tilde += z
        k = int(pos_labels.size)
        if k > 0:
            self.N_tilde[pos_labels] += z
            self.raw_pos_counts[pos_labels] += 1
            if self.track_pairs and k >= 2:
                if self.use_dense_pairs:
                    plist = pos_labels.tolist()
                    dm = self.D_mat
                    for i in range(k):
                        u = plist[i]
                        for j in range(i + 1, k):
                            dm[u, plist[j]] += z
                elif self.ht_keys.size > 0:
                    if self.ht_count + (k * (k - 1)) // 2 > self.e_max:
                        self.prune()
                    self.ht_count = int(ht_insert_pairs_nb(pos_labels, k, z, self.ht_keys, self.ht_vals, self.ht_count))

    def prune(self) -> None:
        if self.use_dense_pairs:
            return
        thresh = self.eps_prune * self.Z
        if self.ht_keys.size > 0:
            max_keep = max(1, int(0.60 * self.e_max)) if self.ht_count > int(0.80 * self.e_max) else self.e_max
            self.ht_count = int(ht_prune_nb(self.ht_keys, self.ht_vals, thresh, max_keep))
            return
        dt = self.D_tilde
        for k in [k for k, v in dt.items() if v < thresh]:
            del dt[k]

    def apply_precut_decay_snap(
        self, post_cut_records: Sequence[Tuple[np.ndarray, int]], t_now: int, factor: float = 4.0
    ) -> None:
        """O(1) pre-cut 4x decay + exact restoration of post-cut slice."""
        self.Z *= factor
        self._rescale_if_needed()
        restore_frac = 1.0 - (1.0 / factor)
        dm = self.D_mat
        for y_s, s_step in post_cut_records:
            w_add = restore_frac * self.Z * (self.gamma ** max(0, int(t_now) - int(s_step)))
            self.W_tilde += w_add
            pos = y_s.nonzero()[0]
            k = int(pos.size)
            if k > 0:
                self.N_tilde[pos] += w_add
                if k >= 2:
                    if self.use_dense_pairs:
                        plist = pos.tolist()
                        for i in range(k):
                            u = plist[i]
                            for j in range(i + 1, k):
                                dm[u, plist[j]] += w_add
                    elif self.ht_keys.size > 0:
                        if self.ht_count + (k * (k - 1)) // 2 > self.e_max:
                            self.prune()
                        self.ht_count = int(ht_insert_pairs_nb(pos, k, w_add, self.ht_keys, self.ht_vals, self.ht_count))

    def marginals(self) -> Tuple[float, np.ndarray, np.ndarray]:
        inv_z = 1.0 / self.Z
        W_t = max(1.0, self.W_tilde * inv_z)
        N_t = self.N_tilde * inv_z
        return W_t, N_t, N_t / W_t

    def build_sparse_graph(
        self,
    ) -> Tuple[List[int], Dict[int, Dict[int, float]], Dict[Tuple[int, int], float]]:
        self.prune()
        _, N_t, _ = self.marginals()
        V_arr = (N_t >= self.n_c).nonzero()[0]
        V_t = V_arr.tolist()
        adj: Dict[int, Dict[int, float]] = {ell: {} for ell in V_t}
        edges: Dict[Tuple[int, int], float] = {}
        inv_z, eta_a, tau_e = 1.0 / self.Z, self.eta_A, self.tau_edge
        if self.use_dense_pairs:
            if V_arr.size >= 2:
                sub = self.D_mat[np.ix_(V_arr, V_arr)] * inv_z
                denom = np.sqrt(N_t[V_arr] + eta_a)
                och = sub / np.outer(denom, denom)
                rs, cs = np.triu(och >= tau_e, k=1).nonzero()
                for ri, ci in zip(rs.tolist(), cs.tolist()):
                    u, v = V_t[ri], V_t[ci]
                    a_val = float(och[ri, ci])
                    adj[u][v] = adj[v][u] = a_val
                    edges[(u, v)] = a_val
        else:
            V_set = set(V_t)
            for (u, v), dt in self.D_tilde.items():
                if u in V_set and v in V_set:
                    a_val = (dt * inv_z) / math.sqrt((N_t[u] + eta_a) * (N_t[v] + eta_a))
                    if a_val >= tau_e:
                        adj[u][v] = adj[v][u] = a_val
                        edges[(u, v)] = a_val
        return V_t, adj, edges

    def subgraph_edges(self, members: Sequence[int]) -> Dict[Tuple[int, int], float]:
        _, N_t, _ = self.marginals()
        inv_z, eta_a, tau_e, n_c = 1.0 / self.Z, self.eta_A, self.tau_edge, self.n_c
        edges: Dict[Tuple[int, int], float] = {}
        dm = self.D_mat
        d_tilde = self.D_tilde
        for i, u in enumerate(members):
            if N_t[u] < n_c:
                continue
            for v in members[i + 1 :]:
                if N_t[v] < n_c:
                    continue
                pair = (u, v) if u < v else (v, u)
                dt = float(dm[pair[0], pair[1]]) if self.use_dense_pairs else d_tilde.get(pair, 0.0)
                if dt > 0.0:
                    a_val = (dt * inv_z) / math.sqrt((N_t[u] + eta_a) * (N_t[v] + eta_a))
                    if a_val >= tau_e:
                        edges[pair] = a_val
        return edges

    def build_csr_graph(self) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray]:
        self.prune()
        _, N_t, _ = self.marginals()
        if self.use_dense_pairs:
            V_arr, indptr, indices, weights = dense_cooc_to_csr_nb(
                self.D_mat, N_t, 1.0 / self.Z, self.eta_A, self.n_c, self.tau_edge
            )
            return V_arr.tolist(), indptr, indices, weights
        if self.ht_keys.size > 0:
            V_arr, indptr, indices, weights = ht_to_csr_nb(
                self.ht_keys, self.ht_vals, N_t, 1.0 / self.Z, self.eta_A, self.n_c, self.tau_edge
            )
            return V_arr.tolist(), indptr, indices, weights
        V_t, _, edges = self.build_sparse_graph()
        if len(V_t) < 2 or not edges:
            return V_t, np.zeros(len(V_t) + 1, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        nodes = sorted(V_t)
        indptr, indices, weights, _ = _build_csr(nodes, edges)
        return nodes, indptr, indices, weights

    def subgraph_csr(self, members: Sequence[int], min_edge: float = 0.02) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray]:
        nodes = sorted(members)
        if len(nodes) < 2:
            return nodes, np.zeros(len(nodes) + 1, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        _, N_t, _ = self.marginals()
        m_arr = np.asarray(nodes, dtype=np.int64)
        if self.use_dense_pairs:
            indptr, indices, weights = dense_subgraph_to_csr_nb(
                m_arr, self.D_mat, N_t, 1.0 / self.Z, self.eta_A, self.n_c, max(self.tau_edge, min_edge)
            )
            return nodes, indptr, indices, weights
        if self.ht_keys.size > 0:
            indptr, indices, weights = ht_subgraph_to_csr_nb(
                m_arr, self.ht_keys, self.ht_vals, N_t, 1.0 / self.Z, self.eta_A, self.n_c, max(self.tau_edge, min_edge)
            )
            return nodes, indptr, indices, weights
        edges = self.subgraph_edges(nodes)
        if not edges:
            return nodes, np.zeros(len(nodes) + 1, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        indptr, indices, weights, _ = _build_csr(nodes, edges, min_edge=min_edge)
        return nodes, indptr, indices, weights


# ---------------------------------------------------------------------------
# Sparse Warm Louvain + Capacity-Balanced Splitting + Feature-Aligned Bucketing
# ---------------------------------------------------------------------------
def _build_csr(nodes: List[int], edges: Dict[Tuple[int, int], float], min_edge: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, int]]:
    n = len(nodes)
    node_to_i = {u: i for i, u in enumerate(nodes)}
    deg = np.zeros(n, dtype=np.int64)
    valid: List[Tuple[int, int, float]] = []
    for (u, v), w in edges.items():
        if w > min_edge and u in node_to_i and v in node_to_i and u != v:
            iu, iv = node_to_i[u], node_to_i[v]
            valid.append((iu, iv, w))
            deg[iu] += 1
            deg[iv] += 1
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(deg, out=indptr[1:])
    nnz = int(indptr[n])
    indices = np.empty(nnz, dtype=np.int64)
    weights = np.empty(nnz, dtype=np.float64)
    cur = indptr[:-1].copy()
    for iu, iv, w in valid:
        pu = cur[iu]
        indices[pu], weights[pu] = iv, w
        cur[iu] = pu + 1
        pv = cur[iv]
        indices[pv], weights[pv] = iu, w
        cur[iv] = pv + 1
    return indptr, indices, weights, node_to_i


def _comm_array_to_groups(nodes: List[int], comm: np.ndarray) -> List[List[int]]:
    groups: Dict[int, List[int]] = {}
    for i, c in enumerate(comm.tolist()):
        groups.setdefault(c, []).append(nodes[i])
    return [sorted(g) for g in groups.values()]


def _balanced_kmeans_split(
    members: List[int], rows: np.ndarray, m_max: int, seed: int = 42
) -> List[List[int]]:
    sz = len(members)
    if sz <= m_max:
        return [sorted(members)]
    k = int(math.ceil(sz / m_max))
    dists = kmeans_pp_dists_nb(rows, k, 20, seed)
    sd = np.sort(dists, axis=1)
    margin = sd[:, 1] - sd[:, 0] if k > 1 else np.zeros(sz)
    cap = int(math.ceil(sz / k))
    parts: List[List[int]] = [[] for _ in range(k)]
    for idx_p in np.argsort(-margin, kind="mergesort"):
        for ci in np.argsort(dists[idx_p], kind="mergesort"):
            if len(parts[int(ci)]) < cap:
                parts[int(ci)].append(members[int(idx_p)])
                break
    return [sorted(p) for p in parts if p]


def sparse_warm_louvain_from_csr(
    nodes: List[int],
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    prev_clusters: Sequence[Sequence[int]],
    m_max: int = 16,
    resolution: float = 1.0,
    seed: int = 42,
) -> Tuple[List[List[int]], float, float]:
    n = len(nodes)
    if n < 2 or weights.size == 0:
        return [[ell] for ell in nodes], 0.0, 0.0
    node_to_i = {u: i for i, u in enumerate(nodes)}
    prev_comm = np.full(n, -1, dtype=np.int64)
    cid_next = 0
    for c in prev_clusters:
        used = False
        for ell in c:
            idx = node_to_i.get(ell)
            if idx is not None and prev_comm[idx] < 0:
                prev_comm[idx] = cid_next
                used = True
        if used:
            cid_next += 1
    for i in range(n):
        if prev_comm[i] < 0:
            prev_comm[i] = cid_next
            cid_next += 1

    q_prev = float(modularity_csr_nb(indptr, indices, weights, prev_comm, resolution))
    fresh_c = louvain_csr_nb(indptr, indices, weights, np.arange(n, dtype=np.int64), resolution, False)
    warm_c = louvain_csr_nb(indptr, indices, weights, prev_comm, resolution, True)
    q_fresh = float(modularity_csr_nb(indptr, indices, weights, fresh_c, resolution))
    q_warm = float(modularity_csr_nb(indptr, indices, weights, warm_c, resolution))
    raw_groups = _comm_array_to_groups(nodes, warm_c if q_warm >= q_fresh - 1e-12 else fresh_c)

    post_split: List[List[int]] = []
    for members in raw_groups:
        if len(members) <= m_max:
            post_split.append(members)
        else:
            sz = len(members)
            loc_idx = {node_to_i[u]: i for i, u in enumerate(members)}
            A_sub = np.eye(sz, dtype=np.float64)
            for i, u in enumerate(members):
                gi = node_to_i[u]
                for e in range(int(indptr[gi]), int(indptr[gi + 1])):
                    j = loc_idx.get(int(indices[e]))
                    if j is not None:
                        A_sub[i, j] = float(weights[e])
            rn = np.linalg.norm(A_sub, axis=1, keepdims=True)
            np.divide(A_sub, rn, out=A_sub, where=rn > 1e-8)
            post_split.extend(_balanced_kmeans_split(members, A_sub, m_max=m_max, seed=seed))

    post_split.sort(key=lambda c: c[0])
    final_comm = np.empty(n, dtype=np.int64)
    for ci, grp in enumerate(post_split):
        for ell in grp:
            final_comm[node_to_i[ell]] = ci
    q_final = float(modularity_csr_nb(indptr, indices, weights, final_comm, resolution))
    return post_split, q_final, q_prev


def sparse_warm_louvain_and_split(
    V_t: List[int],
    adj: Dict[int, Dict[int, float]],
    edges: Dict[Tuple[int, int], float],
    prev_clusters: Sequence[Sequence[int]],
    m_max: int = 16,
    resolution: float = 1.0,
    seed: int = 42,
) -> Tuple[List[List[int]], float, float]:
    nodes = sorted(V_t)
    if len(nodes) < 2 or not edges:
        return [[ell] for ell in nodes], 0.0, 0.0
    indptr, indices, weights, _ = _build_csr(nodes, edges)
    return sparse_warm_louvain_from_csr(nodes, indptr, indices, weights, prev_clusters, m_max=m_max, resolution=resolution, seed=seed)


def local_louvain_split_csr(
    nodes: List[int], indptr: np.ndarray, indices: np.ndarray, weights: np.ndarray, resolution: float = 1.0
) -> List[List[int]]:
    if len(nodes) < 2 or weights.size == 0:
        return [[ell] for ell in nodes]
    comm = louvain_csr_nb(indptr, indices, weights, np.arange(len(nodes), dtype=np.int64), resolution, False)
    out = _comm_array_to_groups(nodes, comm)
    out.sort(key=lambda c: c[0])
    return out


def local_louvain_split(
    members: List[int],
    edges: Dict[Tuple[int, int], float],
    resolution: float = 1.0,
    seed: int = 42,
    min_edge: float = 0.02,
) -> List[List[int]]:
    nodes = sorted(members)
    if len(nodes) < 2 or not edges:
        return [[ell] for ell in nodes]
    indptr, indices, weights, _ = _build_csr(nodes, edges, min_edge=min_edge)
    return local_louvain_split_csr(nodes, indptr, indices, weights, resolution=resolution)


def inverted_index_aligned_bucketing(
    singletons: List[int],
    N_t: np.ndarray,
    pi_hat: np.ndarray,
    W_eff: np.ndarray,
    kappa_adm: float,
    m_buck: int = 16,
    tau_sim: float = 0.25,
    n_buck_min: float = 2.0,
    scan_order: str = "asc_pi",
    k_top: int = 16,
    p_max: int = 32,
    label_row_map: Optional[Dict[int, int]] = None,
) -> List[List[int]]:
    """Sublinear O(|S_t|) feature-aligned cost-aware rare-label bucketing."""
    if len(singletons) < 2 or m_buck < 2:
        return [[ell] for ell in sorted(singletons)]

    eligible = [
        ell for ell in singletons if N_t[ell] >= n_buck_min and (kappa_adm * pi_hat[ell]) < 0.50
    ]
    elig_set = set(eligible)
    untouched = [ell for ell in singletons if ell not in elig_set]
    if len(eligible) < 2:
        return [[ell] for ell in sorted(singletons)]

    eligible.sort(
        key=(lambda ell: (-float(N_t[ell]), ell)) if scan_order == "desc_N" else (lambda ell: (float(pi_hat[ell]), ell))
    )

    if label_row_map is None:
        W_sub = W_eff[eligible]
    else:
        W_sub = W_eff[[label_row_map[ell] for ell in eligible]]
    norms = np.linalg.norm(W_sub, axis=1)
    d = W_eff.shape[1]
    kk = min(int(k_top), d)
    n_el = len(eligible)
    U_mat = np.zeros((n_el, d), dtype=np.float64)
    nz_mask = norms > 1e-8
    if np.any(nz_mask):
        U_mat[nz_mask] = W_sub[nz_mask] / norms[nz_mask, None]
    topk_list: Optional[List[List[int]]] = None

    def _get_topk(idx_el: int) -> List[int]:
        nonlocal topk_list
        if topk_list is None:
            topk_list = [[] for _ in range(n_el)]
            nz_rows = np.flatnonzero(nz_mask)
            if nz_rows.size > 0:
                if kk < d:
                    U_abs = np.abs(U_mat[nz_rows])
                    t_mat = np.argpartition(-U_abs, kk - 1, axis=1)[:, :kk]
                    for r_pos, r_i in enumerate(nz_rows.tolist()):
                        row_u = U_abs[r_pos]
                        topk_list[r_i] = [int(j) for j in t_mat[r_pos].tolist() if row_u[j] > 1e-8]
                else:
                    for r_i in nz_rows.tolist():
                        row_u = U_mat[r_i]
                        topk_list[r_i] = np.flatnonzero(np.abs(row_u) > 1e-8).tolist()
        return topk_list[idx_el]

    buckets: List[List[int]] = []
    b_pi: List[float] = []
    b_sz: List[int] = []
    b_seed_el: List[int] = []
    cap_b = min(n_el, max(32, n_el // 2))
    B_sum = np.empty((cap_b, d), dtype=np.float64)
    B_unit = np.empty((cap_b, d), dtype=np.float64)
    inv_idx: Dict[int, List[int]] = {}
    inv_built = False

    def _cost(sz: int, pi_sum: float) -> float:
        return 1.0 if sz <= 1 else 1.0 + sz * min(1.0, kappa_adm * pi_sum)

    sim_floor = tau_sim - 1e-12
    full_scan_lim = k_top * p_max
    for i_el, ell in enumerate(eligible):
        u_l = U_mat[i_el]
        p_l = float(pi_hat[ell])
        best_bid, best_sim = -1, sim_floor
        nb = len(buckets)
        has_nz = bool(nz_mask[i_el])
        if has_nz and nb > 0:
            if nb <= full_scan_lim:
                sims = B_unit[:nb] @ u_l
                for bid in np.flatnonzero(sims >= sim_floor).tolist():
                    sz = b_sz[bid]
                    if sz < m_buck and _cost(sz + 1, b_pi[bid] + p_l) < _cost(sz, b_pi[bid]) + 1.0:
                        sim = float(sims[bid])
                        if sim >= best_sim:
                            best_sim, best_bid = sim, bid
            else:
                if not inv_built:
                    inv_built = True
                    for old_bid, seed_i in enumerate(b_seed_el):
                        if nz_mask[seed_i]:
                            for feat in _get_topk(seed_i):
                                lst = inv_idx.setdefault(feat, [])
                                if len(lst) < p_max:
                                    lst.append(old_bid)
                tk = _get_topk(i_el)
                cands = {bid for feat in tk for bid in inv_idx.get(feat, [])}
                if cands:
                    c_arr = np.fromiter(cands, dtype=np.int64, count=len(cands))
                    sims = B_unit[c_arr] @ u_l
                    for idx_c in np.flatnonzero(sims >= sim_floor).tolist():
                        bid = int(c_arr[idx_c])
                        sz = b_sz[bid]
                        if sz < m_buck and _cost(sz + 1, b_pi[bid] + p_l) < _cost(sz, b_pi[bid]) + 1.0:
                            sim = float(sims[idx_c])
                            if sim >= best_sim:
                                best_sim, best_bid = sim, bid

        if best_bid >= 0:
            buckets[best_bid].append(ell)
            b_sz[best_bid] += 1
            b_pi[best_bid] += p_l
            B_sum[best_bid] += u_l
            nrm_b = float(np.linalg.norm(B_sum[best_bid]))
            if nrm_b > 1e-8:
                B_unit[best_bid] = B_sum[best_bid] / nrm_b
        else:
            bid = nb
            if bid >= cap_b:
                new_cap = max(cap_b * 2, bid + 1)
                new_sum = np.empty((new_cap, d), dtype=np.float64)
                new_unit = np.empty((new_cap, d), dtype=np.float64)
                new_sum[:cap_b] = B_sum
                new_unit[:cap_b] = B_unit
                B_sum, B_unit, cap_b = new_sum, new_unit, new_cap
            buckets.append([ell])
            b_sz.append(1)
            b_pi.append(p_l)
            b_seed_el.append(i_el)
            B_sum[bid] = u_l
            B_unit[bid] = u_l
            if inv_built and has_nz:
                for feat in _get_topk(i_el):
                    lst = inv_idx.setdefault(feat, [])
                    if len(lst) < p_max:
                        lst.append(bid)

    out = [sorted(b) for b in buckets] + [[ell] for ell in untouched]
    out.sort(key=lambda c: c[0])
    return out


__all__ = [
    "ADWINV2",
    "BatchEBMonitor",
    "EBQuantileGateWidth",
    "LazyHistogramCalibrator",
    "LazySparseCooccurrence",
    "SparseRMSScalerV2",
    "inverted_index_aligned_bucketing",
    "local_louvain_split",
    "positive_label_mask",
    "sigmoid",
    "sigmoid_scalar",
    "sparse_warm_louvain_and_split",
    "validate_feature_vector",
]
