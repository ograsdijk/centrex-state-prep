//! The time loop of `Simulator.run_microwave_scan(backend="rust")`.
//!
//! `state_prep.rust_backend` samples the fields and prepares the inputs; it is the only
//! caller. The physics follows `_time_evolve_mu_batched_shared_slow` and its multitone
//! version in `simulator.py`. The work is organized differently: timesteps are handled in
//! chunks, slow eigenstates are found in parallel over timesteps, and the scan points are
//! then propagated in parallel through the whole chunk.

mod eigen;
mod frame;
mod labels;
mod problem;
mod propagate;
mod simd;

use eigen::Lapack;
use frame::{link, slow_eigenstates, step, within_manifolds, Link, Slow, Step};
use num_complex::Complex64 as C;
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use problem::{sparse, Columns, Half, Problem};
use propagate::propagate;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::time::Instant;

const MAX_CHUNK: usize = 256;
const MIN_CHUNK: usize = 16;
/// Chunks are shortened towards this, so that Ctrl-C and progress stay responsive.
const CHUNK_SECONDS: f64 = 1.0;

/// Closest approach and crossings of each tracked label, as `LabelGapTracker`.
struct Gaps {
    crossings: Vec<i64>,
    min_gap: Vec<f64>,
    min_time: Vec<f64>,
    crossing_gap: Vec<f64>,
    crossing_time: Vec<f64>,
}

/// Tracked labels: the slow level each one is at, and its phase.
struct Tracking {
    columns: Vec<usize>,
    phases: Vec<C>,
    started: bool,
    gaps: Gaps,
}

impl Tracking {
    fn new(n: usize) -> Self {
        Self {
            columns: (0..n).collect(),
            phases: vec![C::ONE; n],
            started: false,
            gaps: Gaps {
                crossings: vec![0; n],
                min_gap: vec![f64::INFINITY; n],
                min_time: vec![f64::NAN; n],
                crossing_gap: vec![f64::INFINITY; n],
                crossing_time: vec![f64::NAN; n],
            },
        }
    }

    /// Follows the labels through one step and returns the label of each level.
    fn advance(&mut self, link: &Link, energies: &[f64], time: f64) -> Vec<usize> {
        let n = energies.len();
        let mut labels = vec![0; n];
        for l in 0..n {
            let old = self.columns[l];
            let new = link.columns[old];
            self.phases[l] *= link.phases[old];
            self.columns[l] = new;
            labels[new] = l;

            let mut gap = f64::INFINITY;
            if new > 0 {
                gap = energies[new] - energies[new - 1];
            }
            if new + 1 < n {
                gap = gap.min(energies[new + 1] - energies[new]);
            }
            let gaps = &mut self.gaps;
            if gap < gaps.min_gap[l] {
                gaps.min_gap[l] = gap;
                gaps.min_time[l] = time;
            }
            if self.started && new != old {
                gaps.crossings[l] += 1;
                if gap < gaps.crossing_gap[l] {
                    gaps.crossing_gap[l] = gap;
                    gaps.crossing_time[l] = time;
                }
            }
        }
        self.started = true;
        labels
    }
}

/// Shared work for steps `t0..t1`. Returns the steps and the last slow eigenvectors.
fn prepare_steps(
    p: &Problem,
    t0: usize,
    t1: usize,
    previous: &Columns,
    tracking: &mut Tracking,
) -> Result<(Vec<Step>, Columns), String> {
    let n = p.n;
    let mut slow: Vec<Slow> = (t0..t1)
        .into_par_iter()
        .map_init(|| vec![C::ZERO; n * n], |h, t| slow_eigenstates(p, t, h))
        .collect::<Result<_, _>>()?;
    let links: Vec<Link> = (0..slow.len())
        .into_par_iter()
        .map(|q| {
            let old = if q == 0 {
                previous
            } else {
                &slow[q - 1].vectors
            };
            link(n, old, &slow[q].vectors)
        })
        .collect();
    let manifolds = |labels: &[usize]| labels.iter().map(|&l| p.manifolds[l]).collect::<Vec<_>>();
    let mut start = vec![0; n];
    for (l, &c) in tracking.columns.iter().enumerate() {
        start[c] = l;
    }
    let labels: Vec<Vec<usize>> = links
        .iter()
        .enumerate()
        .map(|(q, link)| tracking.advance(link, &slow[q].energies, p.times[t0 + q]))
        .collect();
    // Manifold of each slow level, from the step before the first one.
    let of_level: Vec<Vec<i64>> = std::iter::once(&start)
        .chain(&labels)
        .map(|labels| manifolds(labels))
        .collect();
    let steps = links
        .into_par_iter()
        .zip(labels)
        .enumerate()
        .map_init(
            || (vec![C::ZERO; n * n], vec![C::ZERO; n]),
            |(h, y), (q, (link, labels))| {
                let change = within_manifolds(link.change, &of_level[q + 1], &of_level[q])?;
                Ok(step(p, t0 + q, &slow[q], change, labels, h, y))
            },
        )
        .collect::<Result<_, String>>()?;
    Ok((steps, slow.pop().expect("at least one step").vectors))
}

fn values<'a, T: Element + Copy>(
    name: &str,
    array: &'a PyReadonlyArrayDyn<'_, T>,
    shape: &[usize],
) -> PyResult<&'a [T]> {
    if array.shape() != shape {
        let found = array.shape();
        return Err(PyValueError::new_err(format!(
            "{name} has shape {found:?}, not {shape:?}"
        )));
    }
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous"
        )));
    }
    Ok(array.as_slice()?)
}

type Output<'py> = (
    Bound<'py, PyArray3<C>>,
    Bound<'py, PyArray2<C>>,
    (
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    ),
);

/// Propagates every scan point. Shapes use `n` levels, `m` fields, `b` points, `s`
/// initial states and `t` steps; `g` groups list the points that share their solves.
///
/// Returns the final states (b, s, n), the final tracked eigenvectors (n, n) and the
/// label gaps: crossings, smallest gap and its time, smallest crossing gap and its time.
#[pyfunction]
#[pyo3(signature = (*, zheevd, threads, tolerance, static_terms, couplings, static_fields,
    microwaves, times, dt, scales, shifts, time_scales, beating, average_beats, beats, manifolds,
    pairs, phases, block_of_state, initial_vectors, initial_levels, group_starts, group_points, progress))]
#[allow(clippy::too_many_arguments)]
fn scan<'py>(
    py: Python<'py>,
    zheevd: usize,
    threads: usize,
    tolerance: f64,
    static_terms: PyReadonlyArrayDyn<'py, C>,
    couplings: PyReadonlyArrayDyn<'py, C>,
    static_fields: PyReadonlyArrayDyn<'py, f64>,
    microwaves: PyReadonlyArrayDyn<'py, C>,
    times: PyReadonlyArrayDyn<'py, f64>,
    dt: PyReadonlyArrayDyn<'py, f64>,
    scales: PyReadonlyArrayDyn<'py, f64>,
    shifts: PyReadonlyArrayDyn<'py, f64>,
    time_scales: PyReadonlyArrayDyn<'py, f64>,
    beating: Vec<bool>,
    average_beats: bool,
    beats: PyReadonlyArrayDyn<'py, f64>,
    manifolds: PyReadonlyArrayDyn<'py, i64>,
    pairs: Vec<(i64, i64)>,
    phases: Option<PyReadonlyArrayDyn<'py, C>>,
    block_of_state: Vec<usize>,
    initial_vectors: PyReadonlyArrayDyn<'py, C>,
    initial_levels: Vec<usize>,
    group_starts: Vec<usize>,
    group_points: PyReadonlyArrayDyn<'py, i64>,
    progress: Option<Py<PyAny>>,
) -> PyResult<Output<'py>> {
    let (n, m) = (block_of_state.len(), beating.len());
    let (t, b, s) = (times.len(), time_scales.len(), initial_levels.len());
    let invalid = |message: &str| Err(PyValueError::new_err(message.to_string()));
    if n < 2 || n > u16::MAX as usize || m == 0 || t == 0 || b == 0 || s == 0 || threads == 0 {
        return invalid("empty or oversized scan input");
    }
    if pairs.len() != m {
        return invalid("pairs must have one entry for each field");
    }
    if initial_levels.iter().any(|&k| k >= n) || block_of_state.iter().any(|&k| k >= n) {
        return invalid("level index out of range");
    }
    let static_terms = values("static_terms", &static_terms, &[7, n, n])?;
    let couplings = values("couplings", &couplings, &[m, 6, n, n])?;
    let group_points = values("group_points", &group_points, &[b])?;
    let mut seen = vec![false; b];
    for &q in group_points {
        if q < 0 || q as usize >= b || std::mem::replace(&mut seen[q as usize], true) {
            return invalid("group_points must list every point once");
        }
    }
    if group_starts.first() != Some(&0)
        || group_starts.last() != Some(&b)
        || group_starts.windows(2).any(|w| w[0] >= w[1])
    {
        return invalid("group_starts must increase from 0 to the number of points");
    }
    let scales = values("scales", &scales, &[b, m])?;
    let shifts = values("shifts", &shifts, &[b, n])?;

    let n2 = n * n;
    let (mut shift_low, mut shift_high) = (vec![0.0; 0], vec![0.0; 0]);
    if tolerance > 0.0 {
        shift_low = vec![f64::INFINITY; n2];
        shift_high = vec![f64::NEG_INFINITY; n2];
        for row in shifts.chunks_exact(n) {
            for x in 0..n2 {
                let difference = row[x / n] - row[x % n];
                shift_low[x] = shift_low[x].min(difference);
                shift_high[x] = shift_high[x].max(difference);
            }
        }
    }
    let mut blocks = vec![vec![]; n];
    for (state, &block) in block_of_state.iter().enumerate() {
        blocks[block].push(state);
    }
    blocks.retain(|block| !block.is_empty());
    let parts = beating
        .iter()
        .enumerate()
        .flat_map(|(f, &beats)| match beats {
            true => vec![(f, Half::Raising), (f, Half::Lowering)],
            false => vec![(f, Half::Both)],
        })
        .collect();
    let p = Problem {
        n,
        m,
        tolerance,
        static_terms: static_terms
            .chunks_exact(n2)
            .map(|x| sparse(x, n))
            .collect(),
        couplings: couplings.chunks_exact(n2).map(|x| sparse(x, n)).collect(),
        static_fields: values("static_fields", &static_fields, &[t, 6])?,
        microwaves: values("microwaves", &microwaves, &[t, m, 4])?,
        times: values("times", &times, &[t])?,
        dt: values("dt", &dt, &[t])?,
        scales,
        shifts,
        time_scales: values("time_scales", &time_scales, &[b])?,
        beats: values("beats", &beats, &[b, m])?,
        parts,
        any_beat: beating.contains(&true),
        average_beats: average_beats && beating.contains(&true),
        manifolds: values("manifolds", &manifolds, &[n])?,
        pairs,
        phases: phases
            .as_ref()
            .map(|g| values("phases", g, &[n]))
            .transpose()?,
        blocks,
        largest_scales: (0..m)
            .map(|f| (0..b).map(|q| scales[q * m + f].abs()).fold(0.0, f64::max))
            .collect(),
        shift_low,
        shift_high,
        // SAFETY: the caller checks the published signature.
        lapack: unsafe { Lapack::new(zheevd, n) }.map_err(PyRuntimeError::new_err)?,
    };
    let initial = values("initial_vectors", &initial_vectors, &[n, n])?;

    let groups: Vec<&[i64]> = group_starts
        .windows(2)
        .map(|w| &group_points[w[0]..w[1]])
        .collect();
    let mut previous: Columns = (0..n)
        .map(|c| {
            (0..n)
                .map(|i| (i as u16, initial[i * n + c]))
                .filter(|x| x.1 != C::ZERO)
                .collect()
        })
        .collect();
    // States start as single levels, so their amplitudes in the slow basis are exact.
    let mut psi: Vec<Vec<C>> = groups
        .iter()
        .map(|points| {
            let width = points.len() * s;
            let mut psi = vec![C::ZERO; n * width];
            for column in 0..width {
                psi[initial_levels[column % s] * width + column] = C::ONE;
            }
            psi
        })
        .collect();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let mut tracking = Tracking::new(n);
    let (mut t0, mut chunk) = (0, MIN_CHUNK);
    while t0 < t {
        let t1 = (t0 + chunk).min(t);
        let clock = Instant::now();
        previous = py
            .detach(|| {
                pool.install(|| {
                    let (steps, last) = prepare_steps(&p, t0, t1, &previous, &mut tracking)?;
                    psi.par_iter_mut()
                        .zip(&groups)
                        .with_max_len(1)
                        .try_for_each(|(psi, points)| propagate(&p, &steps, t0, points, s, psi))?;
                    Ok::<_, String>(last)
                })
            })
            .map_err(PyRuntimeError::new_err)?;
        py.check_signals()?;
        if let Some(progress) = &progress {
            progress.call1(py, (t1 - t0,))?;
        }
        let per_step = clock.elapsed().as_secs_f64() / (t1 - t0) as f64;
        chunk = ((CHUNK_SECONDS / per_step) as usize).clamp(MIN_CHUNK, MAX_CHUNK);
        t0 = t1;
    }

    let mut final_vectors = vec![C::ZERO; n2];
    for l in 0..n {
        for &(i, x) in &previous[tracking.columns[l]] {
            final_vectors[i as usize * n + l] = x * tracking.phases[l];
        }
    }
    let mut states = vec![C::ZERO; b * s * n];
    for (psi, points) in psi.iter().zip(&groups) {
        let width = points.len() * s;
        for (c, vector) in previous.iter().enumerate() {
            for &(i, x) in vector {
                for (k, &q) in points.iter().enumerate() {
                    for state in 0..s {
                        states[(q as usize * s + state) * n + i as usize] +=
                            psi[c * width + k * s + state] * x;
                    }
                }
            }
        }
    }
    let gaps = tracking.gaps;
    Ok((
        states.into_pyarray(py).reshape([b, s, n])?,
        final_vectors.into_pyarray(py).reshape([n, n])?,
        (
            gaps.crossings.into_pyarray(py),
            gaps.min_gap.into_pyarray(py),
            gaps.min_time.into_pyarray(py),
            gaps.crossing_gap.into_pyarray(py),
            gaps.crossing_time.into_pyarray(py),
        ),
    ))
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(scan, module)?)
}
