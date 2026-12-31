//! Work shared by all scan points at one timestep: slow eigenstates, labels, couplings.

use crate::eigen::eigh_real;
use crate::labels::{assign, components};
use crate::problem::{Columns, Half, Problem};
use crate::simd::multiversion;
use num_complex::Complex64 as C;

/// Eigenvalues (ascending) and eigenvectors of the slow Hamiltonian.
pub struct Slow {
    pub energies: Vec<f64>,
    pub vectors: Columns,
}

/// Change of slow eigenbasis from the previous step.
pub struct Link {
    /// Nonzeros of `<new j|old i>`, by new level `j`.
    pub change: Columns,
    /// New column that continues each old column, and the phase aligning it.
    pub columns: Vec<usize>,
    pub phases: Vec<C>,
}

/// Levels coupled by the microwaves, solved together for each point. Holds the coupling
/// matrix of each microwave term, real if all of them are.
pub struct Block {
    pub levels: Vec<usize>,
    pub real: Vec<Vec<f64>>,
    pub complex: Vec<Vec<C>>,
}

/// Everything a scan point needs at one timestep.
pub struct Step {
    pub change: Columns,
    pub energies: Vec<f64>,
    /// Tracked label of each level, which selects its rotating-frame shift.
    pub labels: Vec<usize>,
    /// Uncoupled levels with the diagonal element of each microwave term.
    pub isolated: Vec<(usize, Vec<C>)>,
    pub blocks: Vec<Block>,
}

multiversion! {
/// Diagonalizes the slow Hamiltonian at step `t`, block by block. `h` is scratch.
pub fn slow_eigenstates(p: &Problem, t: usize, h: &mut [C]) -> Result<Slow, String> {
    let n = p.n;
    p.static_hamiltonian(t, h);
    // Checked exactly at every step: solve as real only what is real.
    let phases = p.phases.filter(|g| {
        (0..n * n).all(|x| h[x] == C::ZERO || (g[x / n].conj() * h[x] * g[x % n]).im == 0.0)
    });
    let mut pairs: Vec<(f64, Vec<(u16, C)>)> = Vec::with_capacity(n);
    for block in &p.blocks {
        let k = block.len();
        let mut d = vec![0.0; k];
        if let Some(g) = phases {
            let (mut z, mut e) = (vec![0.0; k * k], vec![0.0; k]);
            for (row, &i) in block.iter().enumerate() {
                for (col, &j) in block.iter().enumerate() {
                    z[row * k + col] = (g[i].conj() * h[i * n + j] * g[j]).re;
                }
            }
            eigh_real(k, &mut z, &mut d, &mut e)?;
            for v in 0..k {
                let vector = (0..k)
                    .filter(|&u| z[u * k + v] != 0.0)
                    .map(|u| (block[u] as u16, g[block[u]] * z[u * k + v]))
                    .collect();
                pairs.push((d[v], vector));
            }
        } else {
            let mut a: Vec<C> =
                (0..k * k).map(|x| h[block[x / k] * n + block[x % k]]).collect();
            p.lapack.eigh(k, &mut a, &mut d)?;
            for v in 0..k {
                let vector = (0..k)
                    .filter(|&u| a[v * k + u] != C::ZERO)
                    .map(|u| (block[u] as u16, a[v * k + u].conj()))
                    .collect();
                pairs.push((d[v], vector));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (energies, vectors) = pairs.into_iter().unzip();
    Ok(Slow { energies, vectors })
}
}

multiversion! {
/// Overlaps between two sets of slow eigenvectors.
pub fn link(n: usize, old: &Columns, new: &Columns) -> Link {
    let mut rows: Vec<Vec<(usize, C)>> = vec![vec![]; n];
    for (i, column) in old.iter().enumerate() {
        for &(k, x) in column {
            rows[k as usize].push((i, x));
        }
    }
    let mut change = Vec::with_capacity(n);
    let mut magnitude = vec![0.0; n * n];
    let mut y = vec![C::ZERO; n];
    for (j, column) in new.iter().enumerate() {
        y.fill(C::ZERO);
        for &(k, x) in column {
            for &(i, z) in &rows[k as usize] {
                y[i] += z * x.conj();
            }
        }
        for i in 0..n {
            magnitude[i * n + j] = y[i].norm();
        }
        change.push((0..n).filter(|&i| y[i] != C::ZERO).map(|i| (i as u16, y[i])).collect());
    }
    let columns = assign(&magnitude, n);
    let phases = (0..n)
        .map(|i| {
            let overlap = change_element(&change, i, columns[i]);
            // A vector orthogonal to its reference has no phase to align.
            if overlap == C::ZERO { C::ONE } else { overlap / overlap.norm() }
        })
        .collect();
    Link { change, columns, phases }
}
}

multiversion! {
/// Keeps the part of a basis change within each J manifold and makes it unitary again.
///
/// The other part would act as a constant resonant drive while the DC field changes; see
/// `_basis_change` in `simulator.py`. `new` and `old` are the manifolds of the levels.
pub fn within_manifolds(change: Columns, new: &[i64], old: &[i64]) -> Result<Columns, String> {
    let n = new.len();
    let mut change: Columns = change
        .into_iter()
        .zip(new)
        .map(|(row, m)| row.into_iter().filter(|x| old[x.0 as usize] == *m).collect())
        .collect();
    let mut y = vec![C::ZERO; n];
    for _ in 0..12 {
        let mut by_old: Columns = vec![vec![]; n];
        for (j, row) in change.iter().enumerate() {
            for &(i, x) in row {
                by_old[i as usize].push((j as u16, x));
            }
        }
        // Excess of `change * change^H` over the identity; tiny elements do not matter.
        let mut error = 0.0f64;
        let mut excess: Columns = Vec::with_capacity(n);
        for (j, row) in change.iter().enumerate() {
            y.fill(C::ZERO);
            for &(i, x) in row {
                for &(k, z) in &by_old[i as usize] {
                    y[k as usize] += x * z.conj();
                }
            }
            y[j] -= 1.0;
            error = y.iter().fold(error, |a, x| a.max(x.norm()));
            excess.push(
                (0..n).filter(|&k| y[k].norm() > 1e-17).map(|k| (k as u16, y[k])).collect(),
            );
        }
        if error < 1e-15 {
            return Ok(change);
        }
        if error > 0.9 {
            break;
        }
        let corrected = change
            .iter()
            .zip(&excess)
            .map(|(row, excess)| {
                y.fill(C::ZERO);
                for &(i, x) in row {
                    y[i as usize] = x;
                }
                for &(k, e) in excess {
                    for &(i, x) in &change[k as usize] {
                        y[i as usize] -= 0.5 * e * x;
                    }
                }
                (0..n).filter(|&i| y[i] != C::ZERO).map(|i| (i as u16, y[i])).collect()
            })
            .collect();
        change = corrected;
        if error < 1e-8 {
            return Ok(change);
        }
    }
    Err("the DC field mixes J too differently in consecutive steps; use more steps".into())
}
}

fn change_element(change: &Columns, i: usize, j: usize) -> C {
    change[j]
        .iter()
        .find(|x| x.0 as usize == i)
        .map_or(C::ZERO, |x| x.1)
}

multiversion! {
/// Microwave couplings between the slow eigenstates at step `t`, split into blocks.
///
/// `labels` gives the tracked label of each level. `h` (n x n) and `y` (n) are scratch.
pub fn step(
    p: &Problem, t: usize, slow: &Slow, change: Columns, labels: Vec<usize>, h: &mut [C],
    y: &mut [C],
) -> Step {
    let n = p.n;
    let vectors = &slow.vectors;
    let levels_of = |manifold: i64| -> Vec<usize> {
        (0..n).filter(|&c| p.manifolds[labels[c]] == manifold).collect()
    };

    let mut rotated = vec![vec![C::ZERO; n * n]; p.parts.len()];
    for q in 0..p.parts.len() {
        let (field, half) = p.parts[q];
        if p.amplitude(t, field) == 0.0 {
            continue;
        }
        if half == Half::Lowering {
            // Follows the raising half of the same field.
            let (before, after) = rotated.split_at_mut(q);
            for (x, a) in after[0].iter_mut().enumerate() {
                *a = before[q - 1][x % n * n + x / n].conj();
            }
            continue;
        }
        // Only elements between the field's own manifolds are near resonance; see `_Drive`.
        let (lower, higher) = (levels_of(p.pairs[field].0), levels_of(p.pairs[field].1));
        let out = &mut rotated[q];
        p.resonant_hamiltonian(t, field, h);
        let columns: Vec<Vec<(usize, C)>> = (0..n)
            .map(|i| {
                let element = |k: usize| h[k * n + i];
                (0..n).filter(|&k| element(k) != C::ZERO).map(|k| (k, element(k))).collect()
            })
            .collect();
        for &c in &higher {
            y.fill(C::ZERO);
            for &(i, x) in &vectors[c] {
                for &(k, z) in &columns[i as usize] {
                    y[k] += z * x;
                }
            }
            for &r in &lower {
                let mut a = C::ZERO;
                for &(k, x) in &vectors[r] {
                    a += x.conj() * y[k as usize];
                }
                out[r * n + c] = a;
                if half == Half::Both {
                    out[c * n + r] = a.conj();
                }
            }
        }
    }

    // Same rule as `_coupled_eigen_blocks`.
    let mut coupled = vec![false; n * n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let x = i * n + j;
            let bound: f64 = p
                .parts
                .iter()
                .zip(&rotated)
                .map(|(part, r)| p.largest_scales[part.0] * r[x].norm())
                .sum();
            let keep = if p.tolerance == 0.0 {
                bound > 0.0
            } else {
                let gap = slow.energies[i] - slow.energies[j];
                let pair = labels[i] * n + labels[j];
                let (low, high) = (gap + p.shift_low[pair], gap + p.shift_high[pair]);
                let smallest =
                    if low <= 0.0 && high >= 0.0 { 0.0 } else { low.abs().min(high.abs()) };
                bound > p.tolerance * smallest
            };
            if keep {
                coupled[x] = true;
                coupled[j * n + i] = true;
            }
        }
    }

    let real = !p.any_beat
        && p.phases.is_some()
        && rotated.iter().all(|r| r.iter().all(|x| x.im == 0.0));
    let (mut isolated, mut blocks) = (vec![], vec![]);
    for levels in components(&coupled, n) {
        let k = levels.len();
        if k == 1 {
            let i = levels[0];
            isolated.push((i, rotated.iter().map(|r| r[i * n + i]).collect()));
            continue;
        }
        let element = |r: &[C], x: usize| r[levels[x / k] * n + levels[x % k]];
        let block = if real {
            let part = |r: &Vec<C>| (0..k * k).map(|x| element(r, x).re).collect();
            Block { real: rotated.iter().map(part).collect(), complex: vec![], levels: levels.clone() }
        } else {
            let part = |r: &Vec<C>| (0..k * k).map(|x| element(r, x)).collect();
            Block { real: vec![], complex: rotated.iter().map(part).collect(), levels: levels.clone() }
        };
        blocks.push(block);
    }
    Step { change, energies: slow.energies.clone(), labels, isolated, blocks }
}
}
