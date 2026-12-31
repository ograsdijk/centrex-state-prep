//! Inputs of a scan, and the Hamiltonian terms at one timestep.

use crate::eigen::Lapack;
use num_complex::Complex64 as C;

/// Exact nonzeros of a matrix: row, column, value.
pub type Sparse = Vec<(u16, u16, C)>;
/// Exact nonzeros of each column of a matrix: row, value.
pub type Columns = Vec<Vec<(u16, C)>>;

pub fn sparse(matrix: &[C], n: usize) -> Sparse {
    (0..n * n)
        .filter(|&x| matrix[x] != C::ZERO)
        .map(|x| ((x / n) as u16, (x % n) as u16, matrix[x]))
        .collect()
}

/// Which half of a coupling matrix a term uses. Tones that beat against the frame need
/// the raising and lowering halves apart, because they get opposite phases.
#[derive(Clone, Copy, PartialEq)]
pub enum Half {
    Both,
    Raising,
    Lowering,
}

/// `n` levels, `m` microwave fields, `b` scan points.
pub struct Problem<'a> {
    pub n: usize,
    pub m: usize,
    /// Zero drops only couplings that are exactly absent.
    pub tolerance: f64,
    /// Zero-field, Ex, Ey, Ez, Bx, By, Bz terms, in rad/s.
    pub static_terms: Vec<Sparse>,
    /// For each field the raising x, y, z and lowering x, y, z matrices.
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
    /// (b, m) beat frequencies in rad/s, used for fields with `Half` terms.
    pub beats: &'a [f64],
    /// Microwave terms: field and half.
    pub parts: Vec<(usize, Half)>,
    pub any_beat: bool,
    /// Average the beat phases over each step instead of freezing them at its midpoint.
    pub average_beats: bool,
    pub manifolds: &'a [i64],
    /// Basis phases that make the Hamiltonian real, if there are any.
    pub phases: Option<&'a [C]>,
    /// Independent blocks of basis states.
    pub blocks: Vec<Vec<usize>>,
    /// Largest prefactor of each field, and range of shift differences, over the points.
    pub largest_scales: Vec<f64>,
    pub shift_low: Vec<f64>,
    pub shift_high: Vec<f64>,
    pub lapack: Lapack,
}

impl Problem<'_> {
    pub fn static_hamiltonian(&self, t: usize, h: &mut [C]) {
        h.fill(C::ZERO);
        for (k, term) in self.static_terms.iter().enumerate() {
            let field = if k == 0 {
                1.0
            } else {
                self.static_fields[t * 6 + k - 1]
            };
            if field != 0.0 {
                for &(i, j, x) in term {
                    h[i as usize * self.n + j as usize] += x * field;
                }
            }
        }
    }

    pub fn amplitude(&self, t: usize, field: usize) -> f64 {
        self.microwaves[(t * self.m + field) * 4].re
    }

    pub fn microwave_hamiltonian(&self, t: usize, (field, half): (usize, Half), h: &mut [C]) {
        h.fill(C::ZERO);
        let amplitude = self.amplitude(t, field);
        for axis in 0..3 {
            let p = self.microwaves[(t * self.m + field) * 4 + 1 + axis];
            if p == C::ZERO {
                continue;
            }
            if half != Half::Lowering {
                for &(i, j, x) in &self.couplings[field * 6 + axis] {
                    h[i as usize * self.n + j as usize] += x * p * amplitude;
                }
            }
            if half != Half::Raising {
                for &(i, j, x) in &self.couplings[field * 6 + 3 + axis] {
                    h[i as usize * self.n + j as usize] += x * p.conj() * amplitude;
                }
            }
        }
    }
}
