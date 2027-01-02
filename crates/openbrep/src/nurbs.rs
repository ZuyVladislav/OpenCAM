//! Rational & non-rational B-Spline / NURBS curves (2D/3D) and surfaces (3D).
//!
//! Implements Piegl & Tiller's Cox-de Boor span search, basis functions, first derivatives,
//! adaptive chord-tolerance tessellation, pole-safe surface normals, and Newton/Gauss-Newton projection.

use crate::math::{Vec2, Vec3};

/// Expand STEP `(knot_multiplicities, knots)` into a flat knot vector, or generate one from `knot_spec`.
pub fn build_knot_vector(
    n_ctrl: usize,
    degree: usize,
    multiplicities: Option<&[i64]>,
    unique_knots: Option<&[f64]>,
    knot_spec: Option<&str>,
) -> Option<Vec<f64>> {
    if n_ctrl < 2 || degree == 0 || degree >= n_ctrl {
        // Clamp degree safely if malformed STEP provides degree >= n_ctrl
        if n_ctrl < 2 {
            return None;
        }
    }
    let p = degree.min(n_ctrl - 1);
    let expected_len = n_ctrl + p + 1;

    if let (Some(mults), Some(knots)) = (multiplicities, unique_knots) {
        if !mults.is_empty() && mults.len() == knots.len() {
            let total: usize = mults
                .iter()
                .map(|&m| m.clamp(0, 64) as usize)
                .sum();
            if total == expected_len && total <= 65_536 {
                let mut flat = Vec::with_capacity(total);
                for (&m, &k) in mults.iter().zip(knots.iter()) {
                    if !k.is_finite() {
                        return None;
                    }
                    let count = m.clamp(0, 64) as usize;
                    for _ in 0..count {
                        flat.push(k);
                    }
                }
                if flat.len() == expected_len && is_non_decreasing(&flat) {
                    return Some(flat);
                }
            }
        }
    }

    // Fallback: synthesize knots from knot_spec
    let mut flat = Vec::with_capacity(expected_len);
    match knot_spec.unwrap_or("UNSPECIFIED") {
        "UNIFORM_KNOTS" => {
            for i in 0..expected_len {
                flat.push(i as f64);
            }
        }
        "PIECEWISE_BEZIER_KNOTS" => {
            let n_segs = (n_ctrl - 1) / p.max(1);
            if n_segs >= 1 && n_segs * p + 1 == n_ctrl {
                flat.resize(p + 1, 0.0);
                for seg in 1..n_segs {
                    flat.resize(flat.len() + p, seg as f64);
                }
                flat.resize(flat.len() + p + 1, n_segs as f64);
            } else {
                build_clamped_uniform(n_ctrl, p, &mut flat);
            }
        }
        _ => {
            build_clamped_uniform(n_ctrl, p, &mut flat);
        }
    }
    if flat.len() == expected_len {
        Some(flat)
    } else {
        None
    }
}

fn build_clamped_uniform(n_ctrl: usize, p: usize, flat: &mut Vec<f64>) {
    let n_internal = n_ctrl.saturating_sub(p + 1);
    for _ in 0..=p {
        flat.push(0.0);
    }
    for i in 1..=n_internal {
        flat.push(i as f64 / (n_internal + 1) as f64);
    }
    for _ in 0..=p {
        flat.push(1.0);
    }
}

fn is_non_decreasing(v: &[f64]) -> bool {
    v.windows(2).all(|w| w[1] >= w[0] - 1e-12)
}

/// Piegl & Tiller Algorithm A2.1: binary search for knot span index `i` in `[p, n - 1]`.
pub fn find_span(n_ctrl: usize, p: usize, u: f64, knots: &[f64]) -> usize {
    let n_last = n_ctrl - 1;
    let u_max = knots[n_ctrl];
    if u >= u_max - 1e-14 {
        // Step back past trailing repeated knots if needed
        let mut s = n_last;
        while s > p && (knots[s] - u_max).abs() < 1e-14 {
            s -= 1;
        }
        return s.max(p);
    }
    if u <= knots[p] {
        return p;
    }
    let mut low = p;
    let mut high = n_ctrl;
    let mut mid = (low + high) / 2;
    while u < knots[mid] || u >= knots[mid + 1] {
        if u < knots[mid] {
            high = mid;
        } else {
            low = mid;
        }
        let next_mid = (low + high) / 2;
        if next_mid == mid {
            break;
        }
        mid = next_mid;
    }
    mid.clamp(p, n_last)
}

/// Piegl & Tiller Algorithm A2.2: compute the `p + 1` non-vanishing B-spline basis functions at `u`.
pub fn basis_funs(span: usize, u: f64, p: usize, knots: &[f64], out: &mut [f64]) {
    let mut left = [0.0_f64; 32];
    let mut right = [0.0_f64; 32];
    let mut left_heap;
    let mut right_heap;
    let (l_buf, r_buf): (&mut [f64], &mut [f64]) = if p < 32 {
        (&mut left[..=p], &mut right[..=p])
    } else {
        left_heap = vec![0.0; p + 1];
        right_heap = vec![0.0; p + 1];
        (&mut left_heap, &mut right_heap)
    };

    out[0] = 1.0;
    for j in 1..=p {
        l_buf[j] = u - knots[span + 1 - j];
        r_buf[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = r_buf[r + 1] + l_buf[j - r];
            let temp = if denom.abs() > 1e-18 {
                out[r] / denom
            } else {
                0.0
            };
            out[r] = saved + r_buf[r + 1] * temp;
            saved = l_buf[j - r] * temp;
        }
        out[j] = saved;
    }
}

/// Piegl & Tiller Algorithm A2.3 (order 1): compute basis values `n0[0..=p]` and first derivatives `n1[0..=p]`.
pub fn basis_funs_and_deriv1(
    span: usize,
    u: f64,
    p: usize,
    knots: &[f64],
    n0: &mut [f64],
    n1: &mut [f64],
) {
    let stride = p + 1;
    let mut ndu = vec![0.0_f64; stride * stride];
    let mut left = vec![0.0_f64; stride];
    let mut right = vec![0.0_f64; stride];

    ndu[0] = 1.0;
    for j in 1..=p {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            // Lower triangle stores knot differences
            ndu[j * stride + r] = right[r + 1] + left[j - r];
            let denom = ndu[j * stride + r];
            let temp = if denom.abs() > 1e-18 {
                ndu[r * stride + (j - 1)] / denom
            } else {
                0.0
            };
            // Upper triangle stores basis functions
            ndu[r * stride + j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j * stride + j] = saved;
    }

    for j in 0..=p {
        n0[j] = ndu[j * stride + p];
    }

    if p == 0 {
        n1[0] = 0.0;
        return;
    }

    // Compute first derivatives from degree (p - 1) basis functions stored in column (p - 1)
    let pf = p as f64;
    for r in 0..=p {
        let mut d = 0.0;
        if r >= 1 {
            let denom = ndu[p * stride + (r - 1)];
            if denom.abs() > 1e-18 {
                d += ndu[(r - 1) * stride + (p - 1)] / denom;
            }
        }
        if r < p {
            let denom = ndu[p * stride + r];
            if denom.abs() > 1e-18 {
                d -= ndu[r * stride + (p - 1)] / denom;
            }
        }
        n1[r] = pf * d;
    }
}

/// 3D NURBS / B-Spline curve.
#[derive(Debug, Clone)]
pub struct BSplineCurve3D {
    pub degree: usize,
    pub control_points: Vec<Vec3>,
    pub weights: Option<Vec<f64>>,
    pub knots: Vec<f64>,
    pub closed: bool,
}

impl BSplineCurve3D {
    pub fn new(
        degree: usize,
        control_points: Vec<Vec3>,
        weights: Option<Vec<f64>>,
        knots: Vec<f64>,
        closed: bool,
    ) -> Option<Self> {
        let n = control_points.len();
        if n < 2 {
            return None;
        }
        let p = degree.min(n - 1);
        if knots.len() != n + p + 1 {
            return None;
        }
        let clean_weights = weights.filter(|w| w.len() == n && w.iter().all(|&x| x.is_finite() && x > 0.0));
        Some(Self {
            degree: p,
            control_points,
            weights: clean_weights,
            knots,
            closed,
        })
    }

    #[inline]
    pub fn domain(&self) -> (f64, f64) {
        (self.knots[self.degree], self.knots[self.control_points.len()])
    }

    pub fn eval(&self, u: f64) -> Vec3 {
        let (u_min, u_max) = self.domain();
        let u_clamped = u.clamp(u_min, u_max);
        let p = self.degree;
        let span = find_span(self.control_points.len(), p, u_clamped, &self.knots);
        let mut basis = vec![0.0_f64; p + 1];
        basis_funs(span, u_clamped, p, &self.knots, &mut basis);

        if let Some(ref weights) = self.weights {
            let mut sum = Vec3::ZERO;
            let mut w_sum = 0.0;
            for (k, &bk) in basis.iter().enumerate() {
                let idx = span - p + k;
                let bw = bk * weights[idx];
                sum = sum.add(self.control_points[idx].scale(bw));
                w_sum += bw;
            }
            if w_sum.abs() > 1e-15 {
                sum.scale(1.0 / w_sum)
            } else {
                self.control_points[span]
            }
        } else {
            let mut sum = Vec3::ZERO;
            for (k, &bk) in basis.iter().enumerate() {
                sum = sum.add(self.control_points[span - p + k].scale(bk));
            }
            sum
        }
    }

    /// Evaluate `(point, first_derivative)` at parameter `u`.
    pub fn eval_with_deriv(&self, u: f64) -> (Vec3, Vec3) {
        let (u_min, u_max) = self.domain();
        let u_clamped = u.clamp(u_min, u_max);
        let p = self.degree;
        let span = find_span(self.control_points.len(), p, u_clamped, &self.knots);
        let mut n0 = vec![0.0_f64; p + 1];
        let mut n1 = vec![0.0_f64; p + 1];
        basis_funs_and_deriv1(span, u_clamped, p, &self.knots, &mut n0, &mut n1);

        if let Some(ref weights) = self.weights {
            let mut a0 = Vec3::ZERO;
            let mut a1 = Vec3::ZERO;
            let mut w0 = 0.0;
            let mut w1 = 0.0;
            for k in 0..=p {
                let idx = span - p + k;
                let w = weights[idx];
                let pt = self.control_points[idx];
                a0 = a0.add(pt.scale(n0[k] * w));
                a1 = a1.add(pt.scale(n1[k] * w));
                w0 += n0[k] * w;
                w1 += n1[k] * w;
            }
            if w0.abs() > 1e-15 {
                let pos = a0.scale(1.0 / w0);
                let deriv = a1.sub(pos.scale(w1)).scale(1.0 / w0);
                (pos, deriv)
            } else {
                (self.control_points[span], Vec3::X)
            }
        } else {
            let mut pos = Vec3::ZERO;
            let mut deriv = Vec3::ZERO;
            for k in 0..=p {
                let pt = self.control_points[span - p + k];
                pos = pos.add(pt.scale(n0[k]));
                deriv = deriv.add(pt.scale(n1[k]));
            }
            (pos, deriv)
        }
    }

    /// Adaptive discretization of the curve on `[t0, t1]` with chord tolerance `chord_tol`.
    pub fn sample_adaptive(&self, t0: f64, t1: f64, chord_tol: f64, max_points: usize) -> Vec<Vec3> {
        let tol = chord_tol.max(1e-4);
        let max_pts = max_points.clamp(4, 512);
        let (dom0, dom1) = self.domain();
        let a = t0.min(t1).clamp(dom0, dom1);
        let b = t0.max(t1).clamp(dom0, dom1);
        let reversed = t1 < t0;

        // Seed with unique internal knots inside (a, b) so C0 corners are always respected
        let mut breaks = vec![a];
        for &k in &self.knots {
            if k > a + 1e-10 && k < b - 1e-10 && (k - *breaks.last().unwrap_or(&a)).abs() > 1e-10 {
                breaks.push(k);
            }
        }
        breaks.push(b);

        // Ensure at least a few initial spans for curved degree >= 2 splines
        if breaks.len() == 2 && self.degree >= 2 {
            let n_init = (self.degree * 2).clamp(3, 8);
            breaks.clear();
            for i in 0..=n_init {
                breaks.push(a + (b - a) * (i as f64 / n_init as f64));
            }
        }

        let mut pts = Vec::with_capacity(breaks.len() * 2);
        let p_first = self.eval(breaks[0]);
        pts.push(p_first);

        for seg in breaks.windows(2) {
            let u0 = seg[0];
            let u1 = seg[1];
            let p0 = *pts.last().unwrap_or(&p_first);
            let p1 = self.eval(u1);
            self.subdivide_segment(u0, p0, u1, p1, tol, 0, max_pts, &mut pts);
        }

        if reversed {
            pts.reverse();
        }
        pts
    }

    #[allow(clippy::too_many_arguments)]
    fn subdivide_segment(
        &self,
        u0: f64,
        p0: Vec3,
        u1: f64,
        p1: Vec3,
        tol: f64,
        depth: usize,
        max_pts: usize,
        out: &mut Vec<Vec3>,
    ) {
        if depth >= 6 || out.len() >= max_pts || (u1 - u0).abs() < 1e-12 {
            out.push(p1);
            return;
        }
        let um = 0.5 * (u0 + u1);
        let pm = self.eval(um);
        let chord = p1.sub(p0);
        let chord_len_sq = chord.norm_sq();
        let dev = if chord_len_sq > 1e-18 {
            let rel = pm.sub(p0);
            let proj = rel.dot(chord) / chord_len_sq;
            let closest = p0.add(chord.scale(proj.clamp(0.0, 1.0)));
            pm.dist(closest)
        } else {
            pm.dist(p0)
        };
        // Also check quarter-point deviation to avoid missing inflection points (S-curves)
        let need_split = if dev > tol {
            true
        } else if depth == 0 && self.degree >= 3 {
            let pq = self.eval(0.25 * u0 + 0.75 * u1);
            let mid_chord = p0.add(chord.scale(0.75));
            pq.dist(mid_chord) > tol * 1.5
        } else {
            false
        };

        if need_split {
            self.subdivide_segment(u0, p0, um, pm, tol, depth + 1, max_pts, out);
            self.subdivide_segment(um, pm, u1, p1, tol, depth + 1, max_pts, out);
        } else {
            out.push(p1);
        }
    }

    /// Project a 3D point onto the curve and return closest parameter `t`.
    pub fn project_t(&self, target: Vec3) -> f64 {
        let (u_min, u_max) = self.domain();
        let n_samples = (self.control_points.len() * 3).clamp(16, 96);
        let mut best_u = u_min;
        let mut best_d2 = f64::INFINITY;
        for i in 0..=n_samples {
            let u = u_min + (u_max - u_min) * (i as f64 / n_samples as f64);
            let d2 = self.eval(u).dist_sq(target);
            if d2 < best_d2 {
                best_d2 = d2;
                best_u = u;
            }
        }
        // Newton refinement
        let mut u = best_u;
        for _ in 0..8 {
            let (p, dp) = self.eval_with_deriv(u);
            let r = p.sub(target);
            let denom = dp.norm_sq();
            if denom < 1e-18 {
                break;
            }
            let step = r.dot(dp) / denom;
            let u_next = (u - step).clamp(u_min, u_max);
            let d2_next = self.eval(u_next).dist_sq(target);
            if d2_next <= best_d2 {
                best_d2 = d2_next;
                u = u_next;
            } else {
                break;
            }
            if step.abs() < 1e-10 * (u_max - u_min).max(1.0) {
                break;
            }
        }
        u
    }
}

/// 2D NURBS / B-Spline curve (used for STEP `PCURVE` parametric edge definitions).
#[derive(Debug, Clone)]
pub struct BSplineCurve2D {
    pub degree: usize,
    pub control_points: Vec<Vec2>,
    pub weights: Option<Vec<f64>>,
    pub knots: Vec<f64>,
}

impl BSplineCurve2D {
    pub fn new(
        degree: usize,
        control_points: Vec<Vec2>,
        weights: Option<Vec<f64>>,
        knots: Vec<f64>,
    ) -> Option<Self> {
        let n = control_points.len();
        if n < 2 {
            return None;
        }
        let p = degree.min(n - 1);
        if knots.len() != n + p + 1 {
            return None;
        }
        let clean_weights = weights.filter(|w| w.len() == n && w.iter().all(|&x| x.is_finite() && x > 0.0));
        Some(Self {
            degree: p,
            control_points,
            weights: clean_weights,
            knots,
        })
    }

    #[inline]
    pub fn domain(&self) -> (f64, f64) {
        (self.knots[self.degree], self.knots[self.control_points.len()])
    }

    pub fn eval(&self, u: f64) -> Vec2 {
        let (u_min, u_max) = self.domain();
        let u_clamped = u.clamp(u_min, u_max);
        let p = self.degree;
        let span = find_span(self.control_points.len(), p, u_clamped, &self.knots);
        let mut basis = vec![0.0_f64; p + 1];
        basis_funs(span, u_clamped, p, &self.knots, &mut basis);

        if let Some(ref weights) = self.weights {
            let mut sum = Vec2::default();
            let mut w_sum = 0.0;
            for (k, &bk) in basis.iter().enumerate() {
                let idx = span - p + k;
                let bw = bk * weights[idx];
                sum = sum.add(self.control_points[idx].scale(bw));
                w_sum += bw;
            }
            if w_sum.abs() > 1e-15 {
                sum.scale(1.0 / w_sum)
            } else {
                self.control_points[span]
            }
        } else {
            let mut sum = Vec2::default();
            for (k, &bk) in basis.iter().enumerate() {
                sum = sum.add(self.control_points[span - p + k].scale(bk));
            }
            sum
        }
    }

    pub fn sample_uniform(&self, n_steps: usize) -> Vec<Vec2> {
        let (u0, u1) = self.domain();
        let n = n_steps.clamp(2, 128);
        (0..=n)
            .map(|i| self.eval(u0 + (u1 - u0) * (i as f64 / n as f64)))
            .collect()
    }
}

/// 3D rational or non-rational B-Spline / NURBS surface.
#[derive(Debug, Clone)]
pub struct BSplineSurface3D {
    pub u_degree: usize,
    pub v_degree: usize,
    pub nu_ctrl: usize,
    pub nv_ctrl: usize,
    /// Row-major `control_points[i * nv_ctrl + j]` for `i in 0..nu_ctrl`, `j in 0..nv_ctrl`.
    pub control_points: Vec<Vec3>,
    pub weights: Option<Vec<f64>>,
    pub u_knots: Vec<f64>,
    pub v_knots: Vec<f64>,
    pub u_closed: bool,
    pub v_closed: bool,
}

impl BSplineSurface3D {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        u_degree: usize,
        v_degree: usize,
        nu_ctrl: usize,
        nv_ctrl: usize,
        control_points: Vec<Vec3>,
        weights: Option<Vec<f64>>,
        u_knots: Vec<f64>,
        v_knots: Vec<f64>,
        u_closed: bool,
        v_closed: bool,
    ) -> Option<Self> {
        if nu_ctrl < 2 || nv_ctrl < 2 || control_points.len() != nu_ctrl * nv_ctrl {
            return None;
        }
        let pu = u_degree.min(nu_ctrl - 1);
        let pv = v_degree.min(nv_ctrl - 1);
        if u_knots.len() != nu_ctrl + pu + 1 || v_knots.len() != nv_ctrl + pv + 1 {
            return None;
        }
        let clean_w = weights.filter(|w| {
            w.len() == control_points.len() && w.iter().all(|&x| x.is_finite() && x > 0.0)
        });
        Some(Self {
            u_degree: pu,
            v_degree: pv,
            nu_ctrl,
            nv_ctrl,
            control_points,
            weights: clean_w,
            u_knots,
            v_knots,
            u_closed,
            v_closed,
        })
    }

    #[inline]
    pub fn u_domain(&self) -> (f64, f64) {
        (self.u_knots[self.u_degree], self.u_knots[self.nu_ctrl])
    }

    #[inline]
    pub fn v_domain(&self) -> (f64, f64) {
        (self.v_knots[self.v_degree], self.v_knots[self.nv_ctrl])
    }

    pub fn eval(&self, u: f64, v: f64) -> Vec3 {
        let (u0, u1) = self.u_domain();
        let (v0, v1) = self.v_domain();
        let uc = u.clamp(u0, u1);
        let vc = v.clamp(v0, v1);
        let pu = self.u_degree;
        let pv = self.v_degree;
        let uspan = find_span(self.nu_ctrl, pu, uc, &self.u_knots);
        let vspan = find_span(self.nv_ctrl, pv, vc, &self.v_knots);
        let mut nu_stack = [0.0_f64; 16];
        let mut nv_stack = [0.0_f64; 16];
        let mut nu_heap;
        let mut nv_heap;
        let nu: &mut [f64] = if pu < 16 {
            &mut nu_stack[..=pu]
        } else {
            nu_heap = vec![0.0; pu + 1];
            &mut nu_heap
        };
        let nv: &mut [f64] = if pv < 16 {
            &mut nv_stack[..=pv]
        } else {
            nv_heap = vec![0.0; pv + 1];
            &mut nv_heap
        };
        basis_funs(uspan, uc, pu, &self.u_knots, nu);
        basis_funs(vspan, vc, pv, &self.v_knots, nv);

        if let Some(ref weights) = self.weights {
            let mut sum = Vec3::ZERO;
            let mut w_sum = 0.0;
            for (i, &nui) in nu.iter().enumerate() {
                let row = (uspan - pu + i) * self.nv_ctrl;
                for (j, &nvj) in nv.iter().enumerate() {
                    let idx = row + (vspan - pv + j);
                    let bw = nui * nvj * weights[idx];
                    sum = sum.add(self.control_points[idx].scale(bw));
                    w_sum += bw;
                }
            }
            if w_sum.abs() > 1e-15 {
                sum.scale(1.0 / w_sum)
            } else {
                self.control_points[uspan * self.nv_ctrl + vspan]
            }
        } else {
            let mut sum = Vec3::ZERO;
            for (i, &nui) in nu.iter().enumerate() {
                let row = (uspan - pu + i) * self.nv_ctrl;
                let mut tmp = Vec3::ZERO;
                for (j, &nvj) in nv.iter().enumerate() {
                    tmp = tmp.add(self.control_points[row + (vspan - pv + j)].scale(nvj));
                }
                sum = sum.add(tmp.scale(nui));
            }
            sum
        }
    }

    /// Evaluate `(point, dS/du, dS/dv)` at `(u, v)`.
    pub fn eval_with_derivs(&self, u: f64, v: f64) -> (Vec3, Vec3, Vec3) {
        let (u0, u1) = self.u_domain();
        let (v0, v1) = self.v_domain();
        let uc = u.clamp(u0, u1);
        let vc = v.clamp(v0, v1);
        let pu = self.u_degree;
        let pv = self.v_degree;
        let uspan = find_span(self.nu_ctrl, pu, uc, &self.u_knots);
        let vspan = find_span(self.nv_ctrl, pv, vc, &self.v_knots);

        let mut nu0 = vec![0.0_f64; pu + 1];
        let mut nu1 = vec![0.0_f64; pu + 1];
        let mut nv0 = vec![0.0_f64; pv + 1];
        let mut nv1 = vec![0.0_f64; pv + 1];
        basis_funs_and_deriv1(uspan, uc, pu, &self.u_knots, &mut nu0, &mut nu1);
        basis_funs_and_deriv1(vspan, vc, pv, &self.v_knots, &mut nv0, &mut nv1);

        if let Some(ref weights) = self.weights {
            let mut a00 = Vec3::ZERO;
            let mut a10 = Vec3::ZERO;
            let mut a01 = Vec3::ZERO;
            let mut w00 = 0.0;
            let mut w10 = 0.0;
            let mut w01 = 0.0;
            for i in 0..=pu {
                let row = (uspan - pu + i) * self.nv_ctrl;
                for j in 0..=pv {
                    let idx = row + (vspan - pv + j);
                    let w = weights[idx];
                    let pt = self.control_points[idx];
                    let c00 = nu0[i] * nv0[j] * w;
                    let c10 = nu1[i] * nv0[j] * w;
                    let c01 = nu0[i] * nv1[j] * w;
                    a00 = a00.add(pt.scale(c00));
                    a10 = a10.add(pt.scale(c10));
                    a01 = a01.add(pt.scale(c01));
                    w00 += c00;
                    w10 += c10;
                    w01 += c01;
                }
            }
            if w00.abs() > 1e-15 {
                let pos = a00.scale(1.0 / w00);
                let du = a10.sub(pos.scale(w10)).scale(1.0 / w00);
                let dv = a01.sub(pos.scale(w01)).scale(1.0 / w00);
                (pos, du, dv)
            } else {
                (self.control_points[uspan * self.nv_ctrl + vspan], Vec3::X, Vec3::Y)
            }
        } else {
            let mut pos = Vec3::ZERO;
            let mut du = Vec3::ZERO;
            let mut dv = Vec3::ZERO;
            for i in 0..=pu {
                let row = (uspan - pu + i) * self.nv_ctrl;
                for j in 0..=pv {
                    let pt = self.control_points[row + (vspan - pv + j)];
                    pos = pos.add(pt.scale(nu0[i] * nv0[j]));
                    du = du.add(pt.scale(nu1[i] * nv0[j]));
                    dv = dv.add(pt.scale(nu0[i] * nv1[j]));
                }
            }
            (pos, du, dv)
        }
    }

    /// Pole-safe unit surface normal at `(u, v)`.
    pub fn normal(&self, u: f64, v: f64) -> Vec3 {
        let (_, du, dv) = self.eval_with_derivs(u, v);
        if let Some(n) = du.cross(dv).normalize() {
            return n;
        }
        // Degenerate boundary / pole: nudge slightly toward domain interior
        let (u0, u1) = self.u_domain();
        let (v0, v1) = self.v_domain();
        let eps_u = (u1 - u0) * 1e-3;
        let eps_v = (v1 - v0) * 1e-3;
        let u_mid = 0.5 * (u0 + u1);
        let v_mid = 0.5 * (v0 + v1);
        let u_in = if u <= u_mid { (u + eps_u).min(u1) } else { (u - eps_u).max(u0) };
        let v_in = if v <= v_mid { (v + eps_v).min(v1) } else { (v - eps_v).max(v0) };
        let (_, du2, dv2) = self.eval_with_derivs(u_in, v_in);
        du2.cross(dv2).normalize_or(Vec3::Z)
    }

    /// Project a 3D point onto the NURBS surface via coarse grid + damped Gauss-Newton.
    pub fn project_uv(&self, target: Vec3) -> (f64, f64) {
        self.project_uv_hint(target, None)
    }

    /// Project a 3D point onto the NURBS surface using an optional `(u_hint, v_hint)` warm-start.
    pub fn project_uv_hint(&self, target: Vec3, hint: Option<(f64, f64)>) -> (f64, f64) {
        let (u0, u1) = self.u_domain();
        let (v0, v1) = self.v_domain();

        // Fast warm-start Gauss-Newton path when a nearby hint is provided
        if let Some((hu, hv)) = hint {
            let (u, v, d2) = self.refine_uv(target, hu.clamp(u0, u1), hv.clamp(v0, v1), 6);
            if d2 < 1e-4 {
                return (u, v);
            }
        }

        let gu = (self.nu_ctrl * 2).clamp(6, 14);
        let gv = (self.nv_ctrl * 2).clamp(6, 14);

        let mut best_u = 0.5 * (u0 + u1);
        let mut best_v = 0.5 * (v0 + v1);
        let mut best_d2 = f64::INFINITY;

        for i in 0..=gu {
            let u = u0 + (u1 - u0) * (i as f64 / gu as f64);
            for j in 0..=gv {
                let v = v0 + (v1 - v0) * (j as f64 / gv as f64);
                let d2 = self.eval(u, v).dist_sq(target);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_u = u;
                    best_v = v;
                }
            }
        }

        let (u, v, _) = self.refine_uv(target, best_u, best_v, 6);
        (u, v)
    }

    fn refine_uv(&self, target: Vec3, u_init: f64, v_init: f64, iters: usize) -> (f64, f64, f64) {
        let (u0, u1) = self.u_domain();
        let (v0, v1) = self.v_domain();
        let mut u = u_init.clamp(u0, u1);
        let mut v = v_init.clamp(v0, v1);
        let mut best_d2 = self.eval(u, v).dist_sq(target);

        for _ in 0..iters {
            let (p, du, dv) = self.eval_with_derivs(u, v);
            let r = p.sub(target);
            let a = du.dot(du) + 1e-12;
            let b = du.dot(dv);
            let c = dv.dot(dv) + 1e-12;
            let det = a * c - b * b;
            if det.abs() < 1e-18 {
                break;
            }
            let rhs_u = -r.dot(du);
            let rhs_v = -r.dot(dv);
            let step_u = (c * rhs_u - b * rhs_v) / det;
            let step_v = (-b * rhs_u + a * rhs_v) / det;
            let u_try = (u + step_u).clamp(u0, u1);
            let v_try = (v + step_v).clamp(v0, v1);
            let d2_try = self.eval(u_try, v_try).dist_sq(target);
            if d2_try <= best_d2 {
                best_d2 = d2_try;
                u = u_try;
                v = v_try;
            } else {
                let u_half = (u + 0.5 * step_u).clamp(u0, u1);
                let v_half = (v + 0.5 * step_v).clamp(v0, v1);
                let d2_half = self.eval(u_half, v_half).dist_sq(target);
                if d2_half < best_d2 {
                    best_d2 = d2_half;
                    u = u_half;
                    v = v_half;
                } else {
                    break;
                }
            }
            if step_u.abs() < 1e-8 * (u1 - u0).max(1.0) && step_v.abs() < 1e-8 * (v1 - v0).max(1.0)
            {
                break;
            }
        }
        (u, v, best_d2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rational_nurbs_quarter_circle_exact() {
        // Exact rational quadratic Bezier quarter-circle of radius 10
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let curve = BSplineCurve3D::new(
            2,
            vec![
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::new(10.0, 10.0, 0.0),
                Vec3::new(0.0, 10.0, 0.0),
            ],
            Some(vec![1.0, w, 1.0]),
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            false,
        )
        .expect("valid NURBS");

        for k in 0..=10 {
            let t = k as f64 / 10.0;
            let p = curve.eval(t);
            assert!((p.norm() - 10.0).abs() < 1e-12, "radius error at t={t}: {}", p.norm());
        }
        let (pm, dm) = curve.eval_with_deriv(0.5);
        assert!(pm.dot(dm).abs() < 1e-10, "tangent must be orthogonal to radius");
    }

    #[test]
    fn test_nurbs_bilinear_and_bicubic_surface_projection() {
        // Saddle surface z = x*y on [0, 10] x [0, 10]
        let ctrl = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 10.0, 0.0),
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(10.0, 10.0, 5.0),
        ];
        let surf = BSplineSurface3D::new(
            1,
            1,
            2,
            2,
            ctrl,
            None,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            false,
            false,
        )
        .expect("valid surface");

        let p = surf.eval(0.4, 0.7);
        assert!((p.x - 4.0).abs() < 1e-12);
        assert!((p.y - 7.0).abs() < 1e-12);
        assert!((p.z - 5.0 * 0.28).abs() < 1e-12);

        let (u, v) = surf.project_uv(p);
        assert!((u - 0.4).abs() < 1e-6);
        assert!((v - 0.7).abs() < 1e-6);
        assert!(surf.normal(0.4, 0.7).z > 0.8);
    }
}
