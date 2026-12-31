//! Work shared by all scan points at one timestep: slow eigenstates, labels, couplings.

use crate::eigen::eigh_small;
use crate::labels::{assign, components};
use crate::matrix::Matrix;
use crate::problem::Problem;
use crate::simd::{flat, flat_mut, LANES};
use num_complex::Complex64 as C;

/// Blocks up to this size are faster without LAPACK.
const SMALL: usize = 12;

/// Eigenvalues (ascending) and eigenvectors of the slow Hamiltonian. Row `v` of `vectors`
/// is the complex conjugate of eigenvector `v`.
pub struct Slow {
    pub energies: Vec<f64>,
    pub vectors: Matrix,
}

/// Change of slow eigenbasis from the previous step.
pub struct Link {
    /// `<new|old>` for all levels.
    pub change: Matrix,
    /// New level that continues each old one, and the phase aligning it.
    pub columns: Vec<usize>,
    pub phases: Vec<C>,
}

/// Nonzeros of a basis change, row by row. `im` is empty if it is real.
pub struct Change {
    pub start: Vec<usize>,
    pub index: Vec<u16>,
    pub re: Vec<f64>,
    pub im: Vec<f64>,
}

/// Coupling by one field between two manifolds of a block, the lower one as rows.
pub struct Coupling {
    pub field: usize,
    pub lower: usize,
    pub higher: usize,
    pub matrix: Matrix,
}

/// Levels coupled by the microwaves, solved together for each point.
pub struct Block {
    /// Positions of the levels; see `Order`.
    pub levels: Vec<usize>,
    /// First level and number of levels of each manifold in the block.
    pub manifolds: Vec<(usize, usize)>,
    pub couplings: Vec<Coupling>,
}

/// Everything a scan point needs at one timestep. Levels are in the order of `Order`.
pub struct Step {
    pub change: Change,
    pub energies: Vec<f64>,
    /// Levels that no microwave field couples.
    pub isolated: Vec<usize>,
    pub blocks: Vec<Block>,
}

/// Arrays reused from step to step.
pub struct Scratch {
    h: Vec<C>,
    real: Vec<f64>,
    complex: Vec<C>,
}

impl Scratch {
    pub fn new(n: usize) -> Self {
        Self { h: vec![C::ZERO; n * n], real: vec![], complex: vec![] }
    }
}

/// Diagonalizes the slow Hamiltonian at step `t`, block by block.
pub fn slow_eigenstates(p: &Problem, t: usize, scratch: &mut Scratch) -> Result<Slow, String> {
    let n = p.n;
    let Scratch { h, real, complex } = scratch;
    p.static_hamiltonian(t, h);
    let is_real = p.is_real(h);
    real.clear();
    complex.clear();
    // Energy, block, and where the vector starts.
    let mut found: Vec<(f64, usize, usize)> = Vec::with_capacity(n);
    for (number, block) in p.blocks.iter().enumerate() {
        let k = block.len();
        let mut d = vec![0.0; k];
        let start = if is_real { real.len() } else { complex.len() };
        for &i in block {
            let row = &h[i * n..(i + 1) * n];
            if is_real {
                real.extend(block.iter().map(|&j| row[j].re));
            } else {
                complex.extend(block.iter().map(|&j| row[j]));
            }
        }
        if !is_real {
            p.lapack.eigh(k, &mut complex[start..], &mut d)?;
        } else if k <= SMALL {
            eigh_small(k, &mut real[start..], &mut d)?;
        } else {
            p.lapack.eigh_real(k, &mut real[start..], &mut d)?;
        }
        found.extend(d.iter().enumerate().map(|(v, &energy)| (energy, number, start + v * k)));
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut vectors = Matrix::zeros(n, n, !is_real);
    for (level, &(_, number, start)) in found.iter().enumerate() {
        let block = &p.blocks[number];
        if is_real {
            let row = vectors.row_mut(level);
            for (x, &i) in real[start..].iter().zip(block) {
                row[i] = *x;
            }
        } else {
            for (x, &i) in complex[start..].iter().zip(block) {
                vectors.set(level, i, *x);
            }
        }
    }
    Ok(Slow { energies: found.iter().map(|x| x.0).collect(), vectors })
}

/// Overlaps between two sets of slow eigenvectors.
pub fn link(p: &Problem, old: &Matrix, new: &Matrix) -> Link {
    let n = p.n;
    let change = new.times(&old.adjoint(), p.cpu);
    let columns = assign(&change.magnitude().adjoint());
    let phases = (0..n)
        .map(|i| {
            let overlap = change.at(columns[i], i);
            // A vector orthogonal to its reference has no phase to align.
            if overlap == C::ZERO { C::ONE } else { overlap / overlap.norm() }
        })
        .collect();
    Link { change, columns, phases }
}

/// Keeps the part of a basis change within each J manifold and makes it unitary again.
///
/// The other part would act as a constant resonant drive while the DC field changes; see
/// `_basis_change` in `simulator.py`. `new` and `old` are the levels of each position.
fn within_manifolds(
    p: &Problem, change: &Matrix, new: &[usize], old: &[usize],
) -> Result<Change, String> {
    let mut parts = vec![];
    for range in &p.order.manifolds {
        let k = range.len();
        let part = Matrix::from_fn(k, k, |i, j| {
            change.at(new[range.start + i], old[range.start + j])
        });
        parts.push(unitary(p, part)?);
    }
    let complex = parts.iter().any(Matrix::complex);
    let mut out = Change { start: vec![0], index: vec![], re: vec![], im: vec![] };
    for (range, part) in p.order.manifolds.iter().zip(&parts) {
        for i in 0..part.rows {
            for j in 0..part.cols {
                let x = part.at(i, j);
                if x != C::ZERO {
                    out.index.push((range.start + j) as u16);
                    out.re.push(x.re);
                    if complex {
                        out.im.push(x.im);
                    }
                }
            }
            out.start.push(out.index.len());
        }
    }
    Ok(out)
}

/// The nearest unitary matrix, by Newton's method.
fn unitary(p: &Problem, mut x: Matrix) -> Result<Matrix, String> {
    for _ in 0..12 {
        // Excess of `x x^H` over the identity.
        let mut excess = x.times(&x.adjoint(), p.cpu);
        for i in 0..x.rows {
            let diagonal = excess.at(i, i);
            excess.set(i, i, diagonal - 1.0);
        }
        let largest = |x: &Matrix| {
            flat(&x.re).iter().chain(flat(&x.im)).fold(0.0f64, |a, x| a.max(x.abs()))
        };
        let error = largest(&excess);
        if error < 1e-15 {
            return Ok(x);
        }
        // `!(<=)` also catches NaN.
        if error.is_nan() || error > 0.9 {
            break;
        }
        let correction = excess.times(&x, p.cpu);
        let parts = [(&mut x.re, &correction.re), (&mut x.im, &correction.im)];
        for (x, y) in parts {
            for (x, y) in flat_mut(x).iter_mut().zip(flat(y)) {
                *x -= 0.5 * y;
            }
        }
        if error < 1e-8 {
            return Ok(x);
        }
    }
    Err("the DC field mixes J too differently in consecutive steps; use more steps".into())
}

/// Couplings of one field between the slow eigenstates of its two manifolds, `<lower|A|higher>`.
///
/// Only these elements are near resonance; see `_Drive` in `simulator.py`. `lower` and
/// `columns` are rows and columns of `Slow::vectors` and its adjoint.
fn field_coupling(p: &Problem, t: usize, field: usize, lower: &Matrix, columns: &Matrix) -> Matrix {
    let w = columns.width() * LANES;
    let mut product = Matrix::zeros(p.n, columns.cols, true);
    let (re, im) = (flat_mut(&mut product.re), flat_mut(&mut product.im));
    let add = |to: &mut [f64], from: &[f64], c: f64| {
        if c != 0.0 && !from.is_empty() {
            for (y, x) in to.iter_mut().zip(from) {
                *y += c * x;
            }
        }
    };
    let row = |x: &'_ [_], j: usize| if x.is_empty() { 0..0 } else { j * w..(j + 1) * w };
    p.resonant_hamiltonian(t, field, |i, j, x| {
        let (yr, yi) = (&mut re[i * w..(i + 1) * w], &mut im[i * w..(i + 1) * w]);
        let xr = &flat(&columns.re)[row(&columns.re, j)];
        let xi = &flat(&columns.im)[row(&columns.im, j)];
        add(yr, xr, x.re);
        add(yr, xi, -x.im);
        add(yi, xr, x.im);
        add(yi, xi, x.re);
    });
    lower.times(&product.simplified(), p.cpu).simplified()
}

/// Everything the scan points need at step `t`.
///
/// `new` and `old` give the slow level at each position, at this step and the one before.
pub fn step(
    p: &Problem, t: usize, slow: &Slow, change: &Matrix, new: &[usize], old: &[usize],
) -> Result<Step, String> {
    let n = p.n;
    let energies: Vec<f64> = new.iter().map(|&level| slow.energies[level]).collect();
    let rows: Vec<Matrix> =
        p.order.manifolds.iter().map(|range| slow.vectors.select(&new[range.clone()])).collect();
    let mut columns: Vec<Option<Matrix>> = rows.iter().map(|_| None).collect();
    let mut found = vec![];
    for (field, pair) in p.order.pairs.iter().enumerate() {
        if let (Some((lower, higher)), true) = (*pair, p.amplitude(t, field) != 0.0) {
            let columns = columns[higher].get_or_insert_with(|| rows[higher].adjoint());
            let matrix = field_coupling(p, t, field, &rows[lower], columns);
            found.push(Coupling { field, lower, higher, matrix });
        }
    }

    // Same rule as `_coupled_eigen_blocks`.
    let mut bound = Matrix::zeros(n, n, false);
    for x in &found {
        let (first, second) = (&p.order.manifolds[x.lower], &p.order.manifolds[x.higher]);
        let size = x.matrix.magnitude();
        for i in 0..size.rows {
            let row = &mut bound.row_mut(first.start + i)[second.clone()];
            for (y, x_) in row.iter_mut().zip(size.row(i)) {
                *y += p.largest_scales[x.field] * x_;
            }
        }
    }
    let mut coupled = vec![false; n * n];
    for i in 0..n {
        let row = bound.row(i);
        for j in i + 1..n {
            let bound = row[j];
            if bound == 0.0 {
                continue;
            }
            let keep = p.tolerance == 0.0 || {
                let gap = energies[i] - energies[j];
                let pair = p.order.labels[i] * n + p.order.labels[j];
                let (low, high) = (gap + p.shift_low[pair], gap + p.shift_high[pair]);
                let smallest =
                    if low <= 0.0 && high >= 0.0 { 0.0 } else { low.abs().min(high.abs()) };
                bound > p.tolerance * smallest
            };
            if keep {
                coupled[i * n + j] = true;
                coupled[j * n + i] = true;
            }
        }
    }
    let (mut isolated, mut blocks) = (vec![], vec![]);
    for levels in components(&coupled, n) {
        if levels.len() == 1 {
            isolated.push(levels[0]);
        } else {
            blocks.push(block(p, levels, &found));
        }
    }
    let change = within_manifolds(p, change, new, old)?;
    Ok(Step { change, energies, isolated, blocks })
}

fn block(p: &Problem, levels: Vec<usize>, couplings: &[Coupling]) -> Block {
    // Members of each manifold, relative to its start. `levels` is sorted.
    let members: Vec<Vec<usize>> = p
        .order
        .manifolds
        .iter()
        .map(|range| levels.iter().filter(|x| range.contains(x)).map(|x| x - range.start).collect())
        .collect();
    let (mut manifolds, mut number, mut start) = (vec![], vec![0; members.len()], 0);
    for (g, members) in members.iter().enumerate() {
        number[g] = manifolds.len();
        if !members.is_empty() {
            manifolds.push((start, members.len()));
            start += members.len();
        }
    }
    let couplings = couplings
        .iter()
        .filter(|x| !members[x.lower].is_empty() && !members[x.higher].is_empty())
        .map(|x| {
            let (rows, cols) = (&members[x.lower], &members[x.higher]);
            let matrix = if (rows.len(), cols.len()) == (x.matrix.rows, x.matrix.cols) {
                x.matrix.clone()
            } else {
                Matrix::from_fn(rows.len(), cols.len(), |i, j| x.matrix.at(rows[i], cols[j]))
            };
            Coupling { field: x.field, lower: number[x.lower], higher: number[x.higher], matrix }
        })
        .filter(|x| flat(&x.matrix.re).iter().chain(flat(&x.matrix.im)).any(|x| *x != 0.0))
        .collect();
    Block { levels, manifolds, couplings }
}
