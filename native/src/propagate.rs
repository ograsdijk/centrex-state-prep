//! Propagation of the scan points through a run of timesteps.

use crate::eigen::eigh_real;
use crate::frame::Step;
use crate::problem::{Half, Problem};
use crate::simd::multiversion;
use num_complex::Complex64 as C;

/// Multiplies one level by `exp(-i energy dt)`, with the time scale of each point.
/// `row` holds `states` amplitudes per point.
#[inline(always)]
fn turn(row: &mut [C], energy_dt: f64, points: &[i64], states: usize, time_scales: &[f64]) {
    for (row, &b) in row.chunks_exact_mut(states).zip(points) {
        let phase = C::from_polar(1.0, -energy_dt * time_scales[b as usize]);
        for x in row {
            *x *= phase;
        }
    }
}

/// Mean and first moment of `exp(i w s)` over a step centred on `s = 0`, for `x = w dt / 2`.
/// Same as `_beat_moments` in Python; the first moment stands for `i` times the value.
fn beat_moments(x: f64) -> (f64, f64) {
    if x.abs() < 1e-2 {
        let y = x * x;
        (1.0 - y / 6.0 + y * y / 120.0, x * (1.0 / 6.0 - y / 60.0 + y * y / 1680.0))
    } else {
        (x.sin() / x, (x.sin() - x * x.cos()) / (2.0 * x * x))
    }
}

/// Turns `h`, averaged over a step of length `dt`, into `h + i dt [h, m]`, where `m`
/// holds the first moments. See `_beat_averaged_hamiltonian` in Python.
#[inline(always)]
fn add_commutator(k: usize, h: &mut [C], m: &[C], product: &mut [C], dt: f64) {
    product.fill(C::ZERO);
    for i in 0..k {
        let row = &mut product[i * k..(i + 1) * k];
        for l in 0..k {
            let a = m[i * k + l];
            // Most of `m` is zero: a tone connects one pair of manifolds.
            if a != C::ZERO {
                for (x, y) in row.iter_mut().zip(&h[l * k..(l + 1) * k]) {
                    *x += a * y;
                }
            }
        }
    }
    for i in 0..k {
        for j in 0..k {
            h[i * k + j] += C::new(0.0, dt) * (product[j * k + i].conj() - product[i * k + j]);
        }
    }
}

/// Adds the sum of `coefficients` times `parts` to `h`.
#[inline(always)]
fn add_parts(h: &mut [C], parts: &[Vec<C>], coefficients: &[C]) {
    for (part, &c) in parts.iter().zip(coefficients) {
        if c != C::ZERO {
            for (h, r) in h.iter_mut().zip(part) {
                *h += r * c;
            }
        }
    }
}

multiversion! {
/// Propagates points that differ only in velocity, so that they share every eigensolve.
///
/// `psi` has one row per slow level; a row holds `states` amplitudes for each point.
/// `first` is the index of the first step.
pub fn propagate(
    p: &Problem, steps: &[Step], first: usize, points: &[i64], states: usize, psi: &mut Vec<C>,
) -> Result<(), String> {
    let n = p.n;
    let width = points.len() * states;
    let b = points[0] as usize;
    let shifts = &p.shifts[b * n..(b + 1) * n];
    let scales: Vec<f64> = p.parts.iter().map(|part| p.scales[b * p.m + part.0]).collect();
    let mut coefficients: Vec<C> = scales.iter().map(|&x| C::new(x, 0.0)).collect();

    let mut other = vec![C::ZERO; n * width];
    let mut x = vec![C::ZERO; n * width];
    let (mut z, mut d, mut e) = (vec![0.0; n * n], vec![0.0; n], vec![0.0; n]);
    let mut h = vec![C::ZERO; n * n];
    let mut moments = vec![C::ZERO; scales.len()];
    let size = if p.average_beats { n * n } else { 0 };
    let (mut m, mut product) = (vec![C::ZERO; size], vec![C::ZERO; size]);
    let mut populated = vec![false; n];
    let row = |i: usize| i * width..(i + 1) * width;

    for (s, step) in steps.iter().enumerate() {
        let t = first + s;
        let dt = p.dt[t];
        for ((c, moment), (&scale, &(field, half))) in
            coefficients.iter_mut().zip(&mut moments).zip(scales.iter().zip(&p.parts))
        {
            let phase = p.beats[b * p.m + field] * p.times[t] * p.time_scales[b];
            match half {
                Half::Both => {}
                Half::Raising => *c = C::from_polar(scale, phase),
                Half::Lowering => *c = C::from_polar(scale, -phase),
            }
            if p.average_beats && half != Half::Both {
                let turn = p.beats[b * p.m + field] * dt * p.time_scales[b];
                let (mean, first) = beat_moments(0.5 * turn);
                let first = if half == Half::Raising { first } else { -first };
                *moment = *c * C::new(0.0, first);
                *c *= mean;
            }
        }

        // Into the slow eigenbasis of this step.
        for i in 0..n {
            populated[i] = psi[row(i)].iter().any(|x| *x != C::ZERO);
        }
        for (j, column) in step.change.iter().enumerate() {
            let out = &mut other[row(j)];
            out.fill(C::ZERO);
            for &(i, c) in column {
                if populated[i as usize] {
                    for (y, x) in out.iter_mut().zip(&psi[row(i as usize)]) {
                        *y += x * c;
                    }
                }
            }
        }
        std::mem::swap(psi, &mut other);

        for (i, diagonal) in &step.isolated {
            let coupling: f64 =
                diagonal.iter().zip(&coefficients).map(|(a, b)| (a * b).re).sum();
            let energy = step.energies[*i] + shifts[step.labels[*i]] + coupling;
            turn(&mut psi[row(*i)], energy * dt, points, states, p.time_scales);
        }

        for block in &step.blocks {
            let levels = &block.levels;
            // Exact, because the blocks do not mix.
            if levels.iter().all(|&i| psi[row(i)].iter().all(|x| *x == C::ZERO)) {
                continue;
            }
            let k = levels.len();
            let diagonal = |u: usize| step.energies[levels[u]] + shifts[step.labels[levels[u]]];
            let x = &mut x[..k * width];
            x.fill(C::ZERO);
            if block.complex.is_empty() {
                let z = &mut z[..k * k];
                z.fill(0.0);
                for (part, &c) in block.real.iter().zip(&scales) {
                    for (z, r) in z.iter_mut().zip(part) {
                        *z += c * r;
                    }
                }
                for u in 0..k {
                    z[u * k + u] += diagonal(u);
                }
                eigh_real(k, z, &mut d[..k], &mut e[..k])?;
                for u in 0..k {
                    let y = &psi[row(levels[u])];
                    for v in 0..k {
                        let a = z[u * k + v];
                        for (x, y) in x[row(v)].iter_mut().zip(y) {
                            *x += y * a;
                        }
                    }
                }
                for v in 0..k {
                    turn(&mut x[row(v)], d[v] * dt, points, states, p.time_scales);
                }
                for u in 0..k {
                    let y = &mut psi[row(levels[u])];
                    y.fill(C::ZERO);
                    for v in 0..k {
                        let a = z[u * k + v];
                        for (y, x) in y.iter_mut().zip(&x[row(v)]) {
                            *y += x * a;
                        }
                    }
                }
            } else {
                let h = &mut h[..k * k];
                h.fill(C::ZERO);
                add_parts(h, &block.complex, &coefficients);
                for u in 0..k {
                    h[u * k + u] += diagonal(u);
                }
                if p.average_beats {
                    let m = &mut m[..k * k];
                    m.fill(C::ZERO);
                    add_parts(m, &block.complex, &moments);
                    add_commutator(k, h, m, &mut product[..k * k], dt * p.time_scales[b]);
                }
                p.lapack.eigh(k, h, &mut d[..k])?;
                for v in 0..k {
                    let out = &mut x[row(v)];
                    for u in 0..k {
                        let a = h[v * k + u];
                        for (x, y) in out.iter_mut().zip(&psi[row(levels[u])]) {
                            *x += y * a;
                        }
                    }
                    turn(out, d[v] * dt, points, states, p.time_scales);
                }
                for u in 0..k {
                    let y = &mut psi[row(levels[u])];
                    y.fill(C::ZERO);
                    for v in 0..k {
                        let a = h[v * k + u].conj();
                        for (y, x) in y.iter_mut().zip(&x[row(v)]) {
                            *y += x * a;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
}
