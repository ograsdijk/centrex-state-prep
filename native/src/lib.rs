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
mod matrix;
mod problem;
mod propagate;
mod simd;

use eigen::Lapack;
use frame::{link, slow_eigenstates, step, Link, Scratch, Slow, Step};
use matrix::Matrix;
use num_complex::Complex64 as C;
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use problem::{sparse, Method, Order, Problem};
use propagate::Task;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use simd::{Cpu, LANES};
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
    levels: Vec<usize>,
    phases: Vec<C>,
    started: bool,
    gaps: Gaps,
}

impl Tracking {
    fn new(n: usize) -> Self {
        Self {
            levels: (0..n).collect(),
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

    /// Follows the labels through one step.
    fn advance(&mut self, link: &Link, energies: &[f64], time: f64) {
        let n = energies.len();
        for l in 0..n {
            let old = self.levels[l];
            let new = link.columns[old];
            self.phases[l] *= link.phases[old];
            self.levels[l] = new;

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
    }
}

/// Shared work for steps `t0..t1`. Returns the steps and the last slow eigenvectors.
fn prepare_steps(
    p: &Problem,
    t0: usize,
    t1: usize,
    previous: &Matrix,
    tracking: &mut Tracking,
) -> Result<(Vec<Step>, Matrix), String> {
    if t0 == t1 {
        return Ok((vec![], previous.clone()));
    }
    let mut slow: Vec<Slow> = (t0..t1)
        .into_par_iter()
        .map_init(
            || Scratch::new(p.n),
            |scratch, t| slow_eigenstates(p, t, scratch),
        )
        .collect::<Result<_, _>>()?;
    let links: Vec<Link> = (0..slow.len())
        .into_par_iter()
        .map(|q| {
            let old = if q == 0 { previous } else { &slow[q - 1].vectors };
            link(p, old, &slow[q].vectors)
        })
        .collect();
    // Slow level at each position, from the step before the first one.
    let at_positions = |tracking: &Tracking| -> Vec<usize> {
        p.order.labels.iter().map(|&l| tracking.levels[l]).collect()
    };
    let mut levels = vec![at_positions(tracking)];
    for (q, link) in links.iter().enumerate() {
        tracking.advance(link, &slow[q].energies, p.times[t0 + q]);
        levels.push(at_positions(tracking));
    }
    let steps = links
        .into_par_iter()
        .enumerate()
        .map(|(q, link)| step(p, t0 + q, &slow[q], &link.change, &levels[q + 1], &levels[q]))
        .collect::<Result<_, String>>()?;
    Ok((steps, slow.pop().expect("at least one step").vectors))
}

/// Whether to give every point its own lane, instead of every state.
///
/// Compares the time of the busiest thread, in units of one vector of states. Preparing the
/// matrices of a step takes as long as propagating a few vectors. Eight matrices at a time
/// take more memory than the fast caches have, unless the blocks are small. The numbers were
/// fitted to the cases of `benchmarks/bench_rust_backend.py` on a Zen 5 processor.
fn use_lanes(p: &Problem, points: usize, groups: &[&[i64]], states: usize, threads: usize) -> bool {
    const PREPARE_LANES: usize = 4;
    const PREPARE_STATES: usize = 8;
    let largest_block = p.blocks.iter().map(Vec::len).max().unwrap_or(0);
    let memory = 1.0 + (largest_block as f64 / 64.0).min(1.0);
    let packs = points.div_ceil(LANES).div_ceil(threads);
    let lanes = (packs * (states + PREPARE_LANES)) as f64 * memory;
    let work = groups.iter().map(|x| (x.len() * states).div_ceil(LANES) + PREPARE_STATES);
    let largest = work.clone().max().unwrap_or(0);
    let shared = largest.max(work.sum::<usize>().div_ceil(threads));
    lanes < shared as f64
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
///
/// `lanes` and `cpu` override how the vectors are used and the instruction set, for tests.
#[pyfunction]
#[pyo3(signature = (*, zheevd, dsyevd, threads, tolerance, static_terms, couplings, static_fields,
    microwaves, times, dt, scales, shifts, time_scales, beating, method, beats, manifolds,
    pairs, real, phases, block_of_state, initial_vectors, initial_levels, group_starts, group_points,
    progress, lanes=None, cpu=None))]
#[allow(clippy::too_many_arguments)]
fn scan<'py>(
    py: Python<'py>,
    zheevd: usize,
    dsyevd: usize,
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
    method: &str,
    beats: PyReadonlyArrayDyn<'py, f64>,
    manifolds: PyReadonlyArrayDyn<'py, i64>,
    pairs: Vec<(i64, i64)>,
    real: bool,
    phases: Option<PyReadonlyArrayDyn<'py, C>>,
    block_of_state: Vec<usize>,
    initial_vectors: PyReadonlyArrayDyn<'py, C>,
    initial_levels: Vec<usize>,
    group_starts: Vec<usize>,
    group_points: PyReadonlyArrayDyn<'py, i64>,
    progress: Option<Py<PyAny>>,
    lanes: Option<bool>,
    cpu: Option<&str>,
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
    if pairs.iter().any(|x| x.0 >= x.1) {
        return invalid("a field must connect a lower to a higher manifold");
    }
    let method = match method {
        "frozen" => Method::Frozen,
        "fourth" => Method::Fourth,
        "sixth" => Method::Sixth,
        _ => return invalid("unknown method"),
    };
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
    let manifolds = values("manifolds", &manifolds, &[n])?;
    let mut p = Problem {
        n,
        m,
        tolerance,
        static_terms: static_terms
            .chunks_exact(n2)
            .map(|x| sparse(x, n))
            .collect(),
        // Both triangles of the resonant part have the same polarization.
        couplings: (0..3 * m)
            .map(|x| {
                let (field, axis) = (x / 3, x % 3);
                let part = |half: usize| {
                    let start = (field * 6 + half * 3 + axis) * n2;
                    sparse(&couplings[start..start + n2], n)
                };
                [part(0), part(1)].concat()
            })
            .collect(),
        static_fields: values("static_fields", &static_fields, &[t, 6])?,
        microwaves: values("microwaves", &microwaves, &[t, m, 4])?,
        times: values("times", &times, &[t])?,
        dt: values("dt", &dt, &[t])?,
        scales,
        shifts,
        time_scales: values("time_scales", &time_scales, &[b])?,
        beats: values("beats", &beats, &[b, m])?,
        beating,
        method,
        order: Order::new(manifolds, &pairs),
        real,
        blocks,
        largest_scales: (0..m)
            .map(|f| (0..b).map(|q| scales[q * m + f].abs()).fold(0.0, f64::max))
            .collect(),
        shift_low,
        shift_high,
        // SAFETY: the caller checks the published signature.
        lapack: unsafe { Lapack::new(zheevd, dsyevd) }.map_err(PyRuntimeError::new_err)?,
        cpu: Cpu::detect(cpu).map_err(PyValueError::new_err)?,
    };
    // Given phases also make the couplings real; the others only the slow Hamiltonian.
    let phases = match (&phases, real) {
        (Some(g), true) => values("phases", g, &[n])?.to_vec(),
        (None, true) => p.find_phases(t / 2).unwrap_or(vec![C::ONE; n]),
        _ => vec![C::ONE; n],
    };
    p.rephase(&phases);
    let p = p;
    let initial = values("initial_vectors", &initial_vectors, &[n, n])?;

    let groups: Vec<&[i64]> = group_starts
        .windows(2)
        .map(|w| &group_points[w[0]..w[1]])
        .collect();
    let mut previous = Matrix::from_fn(n, n, |level, i| {
        (phases[i].conj() * initial[i * n + level]).conj()
    });
    // States start as single levels, so their amplitudes in the slow basis are exact.
    let initial_positions: Vec<usize> =
        initial_levels.iter().map(|&l| p.order.positions[l]).collect();
    let lanes = lanes.unwrap_or_else(|| use_lanes(&p, b, &groups, s, threads));
    let index = |points: &[i64]| points.iter().map(|&q| q as usize).collect::<Vec<_>>();
    let mut tasks: Vec<Task> = if lanes {
        let points = index(group_points);
        points.chunks(LANES).map(|x| Task::new(n, x.to_vec(), &initial_positions, true)).collect()
    } else {
        groups.iter().map(|x| Task::new(n, index(x), &initial_positions, false)).collect()
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let mut tracking = Tracking::new(n);
    let (mut start, mut chunk) = (0, MIN_CHUNK);
    let mut steps = (0, vec![]); // the first of them, and the steps
    while start < t || !steps.1.is_empty() {
        let end = (start + chunk).min(t);
        let clock = Instant::now();
        let done = steps.1.len();
        // The shared work does not depend on the states, so it runs one chunk ahead.
        let (next, last) = py
            .detach(|| {
                pool.install(|| {
                    let (first, current) = std::mem::take(&mut steps);
                    let (prepared, propagated) = rayon::join(
                        || prepare_steps(&p, start, end, &previous, &mut tracking),
                        || {
                            tasks
                                .par_iter_mut()
                                .with_max_len(1)
                                .try_for_each(|task| task.propagate(&p, &current, first))
                        },
                    );
                    propagated?;
                    // Returns the buffers to all threads.
                    current.into_par_iter().for_each(drop);
                    prepared
                })
            })
            .map_err(PyRuntimeError::new_err)?;
        py.check_signals()?;
        if let (Some(progress), true) = (&progress, done > 0) {
            progress.call1(py, (done,))?;
        }
        if done > 0 {
            let per_step = clock.elapsed().as_secs_f64() / done as f64;
            chunk = ((CHUNK_SECONDS / per_step) as usize).clamp(MIN_CHUNK, MAX_CHUNK);
        }
        steps = (start, next);
        previous = last;
        start = end;
    }

    // Row `l` is the final eigenvector with label `l`, before its phase is aligned.
    let vectors: Vec<Vec<C>> = tracking
        .levels
        .iter()
        .map(|&level| (0..n).map(|i| phases[i] * previous.at(level, i).conj()).collect())
        .collect();
    let mut final_vectors = vec![C::ZERO; n2];
    for (l, vector) in vectors.iter().enumerate() {
        for (i, x) in vector.iter().enumerate() {
            final_vectors[i * n + l] = x * tracking.phases[l];
        }
    }
    let mut states = vec![C::ZERO; b * s * n];
    for task in &tasks {
        for (k, &q) in task.points.iter().enumerate() {
            for (state, out) in states[q * s * n..(q + 1) * s * n].chunks_exact_mut(n).enumerate() {
                for (l, vector) in vectors.iter().enumerate() {
                    let amplitude = task.amplitude(p.order.positions[l], k, state);
                    for (y, x) in out.iter_mut().zip(vector) {
                        *y += amplitude * x;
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
