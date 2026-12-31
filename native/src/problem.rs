//! Inputs of a scan, and the Hamiltonian terms at one timestep.

use crate::eigen::Lapack;
use crate::simd::Cpu;
use num_complex::Complex64 as C;
use std::ops::Range;

/// Exact nonzeros of a matrix: row, column, value.
pub type Sparse = Vec<(u16, u16, C)>;

pub fn sparse(matrix: &[C], n: usize) -> Sparse {
    (0..n * n)
        .filter(|&x| matrix[x] != C::ZERO)
        .map(|x| ((x / n) as u16, (x % n) as u16, matrix[x]))
        .collect()
}

/// Largest imaginary part of the slow Hamiltonian that counts as rounding, relative to its
/// largest element. Diagonalization itself makes errors of this size.
const REAL_TOLERANCE: f64 = 1e-14;

/// Tracked labels sorted by J manifold. The propagated amplitudes use this order, which
/// stays the same while the levels cross.
pub struct Order {
    /// Label at each position, and position of each label.
    pub labels: Vec<usize>,
    pub positions: Vec<usize>,
    /// Positions of each manifold.
    pub manifolds: Vec<Range<usize>>,
    /// Lower and higher manifold of each field; `None` if the basis lacks one of them.
    pub pairs: Vec<Option<(usize, usize)>>,
}

impl Order {
    /// `of_label` is the manifold of each label and `pairs` the two that a field connects.
    pub fn new(of_label: &[i64], pairs: &[(i64, i64)]) -> Self {
        let mut labels: Vec<usize> = (0..of_label.len()).collect();
        labels.sort_by_key(|&l| of_label[l]);
        let mut positions = vec![0; labels.len()];
        for (position, &l) in labels.iter().enumerate() {
            positions[l] = position;
        }
        let same = |a: &usize, b: &usize| of_label[*a] == of_label[*b];
        let (mut manifolds, mut names) = (vec![], vec![]);
        let mut start = 0;
        for chunk in labels.chunk_by(same) {
            manifolds.push(start..start + chunk.len());
            names.push(of_label[chunk[0]]);
            start += chunk.len();
        }
        let find = |name: i64| names.iter().position(|&x| x == name);
        let pairs = pairs.iter().map(|&(a, b)| Some((find(a)?, find(b)?))).collect();
        Self { labels, positions, manifolds, pairs }
    }
}

/// `n` levels, `m` microwave fields, `b` scan points.
pub struct Problem<'a> {
    pub n: usize,
    pub m: usize,
    /// Zero drops only couplings that are exactly absent.
    pub tolerance: f64,
    /// Zero-field, Ex, Ey, Ez, Bx, By, Bz terms, in rad/s.
    pub static_terms: Vec<Sparse>,
    /// For each field the x, y, z matrices.
    pub couplings: Vec<Sparse>,
    /// (steps, 6): Ex, Ey, Ez, Bx, By, Bz.
    pub static_fields: &'a [f64],
    /// (steps, m, 4): amplitude and polarization.
    pub microwaves: &'a [C],
    /// Sample time and length of each step.
    pub times: &'a [f64],
    pub dt: &'a [f64],
    /// (b, m) field prefactors and (b, n) rotating-frame shifts.
    pub scales: &'a [f64],
    pub shifts: &'a [f64],
    /// Time scale of each point: reference velocity over its velocity.
    pub time_scales: &'a [f64],
    /// (b, m) beat frequencies in rad/s, and whether each field has any.
    pub beats: &'a [f64],
    pub beating: Vec<bool>,
    pub method: Method,
    pub order: Order,
    /// Whether to solve real matrices as real.
    pub real: bool,
    /// Independent blocks of basis states.
    pub blocks: Vec<Vec<usize>>,
    /// Largest prefactor of each field, and range of shift differences, over the points.
    pub largest_scales: Vec<f64>,
    pub shift_low: Vec<f64>,
    pub shift_high: Vec<f64>,
    pub lapack: Lapack,
    pub cpu: Cpu,
}

/// How a step treats the beats between microwave tones.
#[derive(Clone, Copy, PartialEq)]
pub enum Method {
    /// Frozen at the midpoint.
    Frozen,
    /// Integrated over the step, to fourth or sixth order in the step length.
    Fourth,
    Sixth,
}

impl Problem<'_> {
    pub fn static_hamiltonian(&self, t: usize, h: &mut [C]) {
        h.fill(C::ZERO);
        for (k, term) in self.static_terms.iter().enumerate() {
            let field = if k == 0 { 1.0 } else { self.static_fields[t * 6 + k - 1] };
            if field != 0.0 {
                for &(i, j, x) in term {
                    h[i as usize * self.n + j as usize] += x * field;
                }
            }
        }
    }

    /// Whether `h` is real apart from rounding.
    pub fn is_real(&self, h: &[C]) -> bool {
        let largest = |f: fn(&C) -> f64| h.iter().map(f).fold(0.0, f64::max);
        self.real && largest(|x| x.im.abs()) <= REAL_TOLERANCE * largest(|x| x.re.abs())
    }

    pub fn amplitude(&self, t: usize, field: usize) -> f64 {
        self.microwaves[(t * self.m + field) * 4].re
    }

    /// Adds the part of a field's Hamiltonian that oscillates as `exp(+i w t)`, element by
    /// element; see `MicrowaveField.get_resonant_t_func`.
    pub fn resonant_hamiltonian(&self, t: usize, field: usize, mut add: impl FnMut(usize, usize, C)) {
        let amplitude = self.amplitude(t, field);
        for axis in 0..3 {
            let p = self.microwaves[(t * self.m + field) * 4 + 1 + axis];
            if p != C::ZERO {
                for &(i, j, x) in &self.couplings[field * 3 + axis] {
                    add(i as usize, j as usize, x * (p * amplitude));
                }
            }
        }
    }

    /// Basis phases `g` that make the slow Hamiltonian real at step `t`, if there are any.
    ///
    /// They exist whenever the DC fields lie in one plane with the z axis. The phases
    /// follow the couplings from state to state, strong ones first.
    pub fn find_phases(&self, t: usize) -> Option<Vec<C>> {
        let n = self.n;
        let mut h = vec![C::ZERO; n * n];
        self.static_hamiltonian(t, &mut h);
        let mut couplings: Vec<(f64, usize, usize)> = (0..n * n)
            .filter(|&x| x / n != x % n && h[x] != C::ZERO)
            .map(|x| (h[x].norm(), x / n, x % n))
            .collect();
        couplings.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut g = vec![C::ZERO; n];
        for start in 0..n {
            if g[start] != C::ZERO {
                continue;
            }
            g[start] = C::ONE;
            while let Some(&(size, i, j)) =
                couplings.iter().find(|&&(_, i, j)| g[i] != C::ZERO && g[j] == C::ZERO)
            {
                let phase = g[i] * h[j * n + i] / size;
                g[j] = phase / phase.norm();
            }
        }
        for x in 0..n * n {
            h[x] = g[x / n].conj() * h[x] * g[x % n];
        }
        self.is_real(&h).then_some(g)
    }

    /// Expresses the Hamiltonian in the basis with phases `g`.
    pub fn rephase(&mut self, g: &[C]) {
        for term in self.static_terms.iter_mut().chain(&mut self.couplings) {
            for (i, j, x) in term {
                *x = g[*i as usize].conj() * *x * g[*j as usize];
            }
        }
    }
}
