//! Propagation of the scan points through a run of timesteps.
//!
//! A step applies `exp(-i H dt)` to the states as a Chebyshev series, which needs only
//! products of `H` with the states. The number of terms grows with the step length, so a
//! scan with few long steps costs no more than one with several times as many.
//!
//! The vectors of eight numbers are used in one of two ways; see [`Task`].

use crate::frame::{Block, Change, Step};
use crate::problem::{Method, Problem};
use crate::simd::{cos_sin, flat, flat_mut, Kernel, Line, Product, Simd, LANES};
use num_complex::Complex64 as C;

/// Terms of the series below this do not matter. The error of a scan is about ten times
/// larger than the sum of what is left out over the steps.
const SERIES_TOLERANCE: f64 = 1e-13;

/// Largest phase of a step, in radians. Scans that are accurate have a few tens at most.
const LONGEST_STEP: f64 = 1e7;

/// Points that are propagated together, and their states in the basis of `Order`.
pub struct Task {
    pub points: Vec<usize>,
    states: usize,
    /// With lanes, each of up to eight points has its own lane and vector `q` of a row holds
    /// state `q`. Without, the points differ only in velocity and share their matrices, and a
    /// row holds the states of the first point, then those of the second, and so on.
    lanes: bool,
    /// Vectors in a row.
    width: usize,
    re: Vec<Line>,
    im: Vec<Line>,
}

impl Task {
    /// `start` is the position of the level that each state starts in.
    pub fn new(n: usize, points: Vec<usize>, start: &[usize], lanes: bool) -> Self {
        assert!(!points.is_empty() && (!lanes || points.len() <= LANES));
        let states = start.len();
        let width = if lanes { states } else { (points.len() * states).div_ceil(LANES) };
        let zeros = vec![Line::ZERO; n * width];
        let mut task = Self { points, states, lanes, width, re: zeros.clone(), im: zeros };
        for (state, &position) in start.iter().enumerate() {
            for k in 0..task.points.len() {
                let x = task.index(position, k, state);
                flat_mut(&mut task.re)[x] = 1.0;
            }
        }
        task
    }

    fn index(&self, position: usize, point: usize, state: usize) -> usize {
        let row = position * self.width * LANES;
        row + if self.lanes { state * LANES + point } else { point * self.states + state }
    }

    /// Amplitude of a state of the `point`th point.
    pub fn amplitude(&self, position: usize, point: usize, state: usize) -> C {
        let x = self.index(position, point, state);
        C::new(flat(&self.re)[x], flat(&self.im)[x])
    }

    pub fn propagate(&mut self, p: &Problem, steps: &[Step], first: usize) -> Result<(), String> {
        if self.lanes {
            p.cpu.run(Run::<8> { p, steps, first, task: self })
        } else {
            p.cpu.run(Run::<1> { p, steps, first, task: self })
        }
    }
}

/// Moments of `exp(i w s)` over a step centred on `s = 0`, for `x = w dt / 2`: the spherical
/// Bessel functions `j0(x)`, `j1(x) / 2` and `j2(x)`. The first two are `_beat_moments` in
/// Python. The moments with the Legendre polynomials 0, 1 and 2 are `j0`, `i j1` and `-j2`.
fn beat_moments(x: f64) -> [f64; 3] {
    let y = x * x;
    let (sin, cos) = x.sin_cos();
    let (mean, first) = if x.abs() < 1e-2 {
        (1.0 - y / 6.0 + y * y / 120.0, x * (1.0 / 6.0 - y / 60.0 + y * y / 1680.0))
    } else {
        (sin / x, (sin - x * cos) / (2.0 * y))
    };
    let second = if x.abs() < 0.1 {
        y / 15.0 * (1.0 - y / 14.0 + y * y / 504.0)
    } else {
        ((3.0 / y - 1.0) * sin - 3.0 / x * cos) / x
    };
    [mean, first, second]
}

/// Bessel functions `J_0(x), J_1(x), ...` for `x > 0`, by downward recurrence. Returns how
/// many of them are above `tolerance`.
fn bessel(x: f64, tolerance: f64, out: &mut Vec<f64>) -> usize {
    let start = (x + 12.0 * x.cbrt() + 24.0) as usize & !1;
    out.clear();
    out.resize(start + 1, 0.0);
    let (mut above, mut now, mut sum) = (0.0, 1e-280, 0.0);
    for k in (0..=start).rev() {
        out[k] = now;
        if k % 2 == 0 {
            sum += if k == 0 { now } else { 2.0 * now };
        }
        let below = 2.0 * k as f64 / x * now - above;
        above = now;
        now = below;
        if now.abs() > 1e250 {
            for y in &mut out[k..] {
                *y *= 1e-250;
            }
            now *= 1e-250;
            above *= 1e-250;
            sum *= 1e-250;
        }
    }
    for y in out.iter_mut() {
        *y /= sum;
    }
    1 + out.iter().rposition(|y| y.abs() >= tolerance).unwrap_or(0)
}

/// Where the parts of a block's matrices are: one part for each pair of manifolds.
#[derive(Default)]
struct Layout {
    /// First level and number of levels of each manifold.
    manifolds: Vec<(usize, usize)>,
    /// First vector of each part, and the number of vectors in all.
    offsets: Vec<usize>,
    size: usize,
}

impl Layout {
    /// Vectors that hold `cols` elements of a row.
    #[inline(always)]
    fn vectors<const M: usize>(cols: usize) -> usize {
        if M == 1 { cols.div_ceil(LANES) } else { cols }
    }

    fn set<const M: usize>(&mut self, manifolds: &[(usize, usize)]) {
        self.manifolds.clear();
        self.manifolds.extend_from_slice(manifolds);
        self.offsets.clear();
        self.size = 0;
        for &(_, rows) in manifolds {
            for &(_, cols) in manifolds {
                self.offsets.push(self.size);
                self.size += rows * Self::vectors::<M>(cols);
            }
        }
    }

    fn count(&self) -> usize {
        self.manifolds.len()
    }

    #[inline(always)]
    fn part<const M: usize>(&self, g: usize, h: usize) -> Part {
        let (rows, cols) = (self.manifolds[g].1, self.manifolds[h].1);
        let width = Self::vectors::<M>(cols);
        let start = self.offsets[g * self.count() + h];
        Part { number: g * self.count() + h, start, rows, cols, width }
    }
}

#[derive(Clone, Copy)]
struct Part {
    number: usize,
    start: usize,
    rows: usize,
    cols: usize,
    width: usize,
}

impl Part {
    #[inline(always)]
    fn range(&self) -> std::ops::Range<usize> {
        self.start..self.start + self.rows * self.width
    }
}

/// A Hermitian matrix, or eight of them, without its diagonal; see `Layout`. Parts that are
/// not present are zero and hold leftovers.
#[derive(Default)]
struct Operator {
    re: Vec<Line>,
    im: Vec<Line>,
    present: Vec<bool>,
}

impl Operator {
    fn clear(&mut self, layout: &Layout) {
        if self.re.len() < layout.size {
            self.re.resize(layout.size, Line::ZERO);
            self.im.resize(layout.size, Line::ZERO);
        }
        self.present.clear();
        self.present.resize(layout.count() * layout.count(), false);
    }

    /// Makes a part present, as zero if it was not.
    #[inline(always)]
    fn require(&mut self, part: Part) {
        if !std::mem::replace(&mut self.present[part.number], true) {
            self.re[part.range()].fill(Line::ZERO);
            self.im[part.range()].fill(Line::ZERO);
        }
    }

    /// Adds `weight * other`.
    #[inline(always)]
    fn add<S: Simd, const M: usize>(&mut self, layout: &Layout, weight: f64, other: &Self) {
        let weight = S::splat(weight);
        for g in 0..layout.count() {
            for h in 0..layout.count() {
                let part = layout.part::<M>(g, h);
                if !other.present[part.number] {
                    continue;
                }
                self.require(part);
                for x in part.range() {
                    let re = weight.mul_add(S::load(&other.re[x]), S::load(&self.re[x]));
                    let im = weight.mul_add(S::load(&other.im[x]), S::load(&self.im[x]));
                    re.store(&mut self.re[x]);
                    im.store(&mut self.im[x]);
                }
            }
        }
    }

    /// Sets the parts below the diagonal from those above it.
    #[inline(always)]
    fn complete<S: Simd, const M: usize>(&mut self, layout: &Layout, complex: bool) {
        for g in 0..layout.count() {
            for h in g + 1..layout.count() {
                let (upper, lower) = (layout.part::<M>(g, h), layout.part::<M>(h, g));
                if !self.present[upper.number] {
                    continue;
                }
                self.present[lower.number] = true;
                // The part (g, h) comes first.
                let (from, to) = self.re.split_at_mut(lower.start);
                transpose::<S, M>(upper, &from[upper.range()], to, 1.0);
                if complex {
                    let (from, to) = self.im.split_at_mut(lower.start);
                    transpose::<S, M>(upper, &from[upper.range()], to, -1.0);
                }
            }
        }
    }
}

/// Writes `sign` times the transpose of a part, with zeros as padding.
#[inline(always)]
fn transpose<S: Simd, const M: usize>(part: Part, from: &[Line], to: &mut [Line], sign: f64) {
    let width = Layout::vectors::<M>(part.rows);
    if M == 1 {
        // The bounds of the eigenvalues include the padding.
        to[..part.cols * width].fill(Line::ZERO);
        let (from, to) = (flat(from), flat_mut(to));
        for i in 0..part.rows {
            let row = &from[i * part.width * LANES..][..part.cols];
            for (j, x) in row.iter().enumerate() {
                to[j * width * LANES + i] = sign * x;
            }
        }
    } else {
        let sign = S::splat(sign);
        for i in 0..part.rows {
            for j in 0..part.cols {
                (sign * S::load(&from[i * part.width + j])).store(&mut to[j * width + i]);
            }
        }
    }
}

/// Diagonal elements: `M` numbers for each level, and room to read whole vectors.
struct Diagonal(Vec<f64>);

impl Diagonal {
    #[inline(always)]
    fn read<S: Simd>(&self, at: usize) -> S {
        let mut x = Line::ZERO;
        x.0.copy_from_slice(&self.0[at..at + LANES]);
        S::load(&x)
    }

    /// The element of level `u`, the same in every lane if `M = 1`.
    #[inline(always)]
    fn row<S: Simd, const M: usize>(&self, u: usize) -> S {
        if M == 1 { S::splat(self.0[u]) } else { self.read(u * LANES) }
    }

    /// The elements that belong to vector `v` of a row of a part with columns from `start`.
    #[inline(always)]
    fn column<S: Simd, const M: usize>(&self, start: usize, v: usize) -> S {
        self.read(if M == 1 { start + v * LANES } else { (start + v) * LANES })
    }

    #[inline(always)]
    fn set<S: Simd, const M: usize>(&mut self, u: usize, x: S) {
        let x = x.line();
        self.0[u * M..(u + 1) * M].copy_from_slice(&x.0[..M]);
    }
}

/// Sets `out` to `i factor [x, y]`. The diagonal of `x` is `diagonal`, if it matters, and
/// that of `y` is zero.
#[inline(always)]
fn commutator<S: Simd, const M: usize>(
    layout: &Layout, x: &Operator, diagonal: Option<&Diagonal>, y: &Operator, factor: S,
    out: &mut Operator, scratch: &mut Vec<Line>,
) {
    let count = layout.count();
    out.clear(layout);
    for a in 0..count {
        for b in 0..count {
            let left = layout.part::<M>(a, b);
            if !x.present[left.number] {
                continue;
            }
            for c in 0..count {
                let (right, part) = (layout.part::<M>(b, c), layout.part::<M>(a, c));
                if !y.present[right.number] {
                    continue;
                }
                out.require(part);
                S::call(Product::<M, true, true>::new(
                    left.rows,
                    left.cols,
                    right.width,
                    left.width * LANES,
                    [flat(&x.re[left.range()]), flat(&x.im[left.range()])],
                    [&y.re[right.range()], &y.im[right.range()]],
                    [&mut out.re[part.range()], &mut out.im[part.range()]],
                ));
            }
        }
    }
    // The product `P` becomes `i factor (P - P^H)`, first above the diagonal.
    for a in 0..count {
        for c in a..count {
            let (part, mirror) = (layout.part::<M>(a, c), layout.part::<M>(c, a));
            let size = part.rows * part.width;
            if out.present[part.number] || out.present[mirror.number] {
                out.require(part);
                out.require(mirror);
                scratch.resize(2 * size, Line::ZERO);
                let (re, im) = scratch.split_at_mut(size);
                transpose::<S, M>(mirror, &out.re[mirror.range()], re, 1.0);
                transpose::<S, M>(mirror, &out.im[mirror.range()], im, -1.0);
                for k in 0..size {
                    let at = part.start + k;
                    let dr = S::load(&out.re[at]) - S::load(&re[k]);
                    let di = S::load(&out.im[at]) - S::load(&im[k]);
                    (-(factor * di)).store(&mut out.re[at]);
                    (factor * dr).store(&mut out.im[at]);
                }
            }
            if let (Some(d), true) = (diagonal, y.present[part.number]) {
                out.require(part);
                let (first, start) = (layout.manifolds[a].0, layout.manifolds[c].0);
                for i in 0..part.rows {
                    let own = d.row::<S, M>(first + i);
                    for v in 0..part.width {
                        let at = part.start + i * part.width + v;
                        let g = factor * (own - d.column::<S, M>(start, v));
                        let re = g.neg_mul_add(S::load(&y.im[at]), S::load(&out.re[at]));
                        let im = g.mul_add(S::load(&y.re[at]), S::load(&out.im[at]));
                        re.store(&mut out.re[at]);
                        im.store(&mut out.im[at]);
                    }
                }
            }
        }
    }
    out.complete::<S, M>(layout, true);
}

/// Coefficient of one field for its mean over the step and for its higher moments.
#[derive(Clone, Copy)]
struct Coefficients<S> {
    mean: (S, S),
    first: (S, S),
    second: (S, S),
}

struct Run<'a, const M: usize> {
    p: &'a Problem<'a>,
    steps: &'a [Step],
    first: usize,
    task: &'a mut Task,
}

impl<const M: usize> Run<'_, M> {
    /// One number for each matrix, in the lanes if there are eight.
    #[inline(always)]
    fn each<S: Simd>(&self, f: impl Fn(usize) -> f64) -> S {
        let points = &self.task.points;
        if M == 1 {
            S::splat(f(points[0]))
        } else {
            let last = points.len() - 1;
            S::load(&Line(std::array::from_fn(|l| f(points[l.min(last)]))))
        }
    }
}

/// Multiplies the vectors of a row by phases `(cos, sin)`, one for each vector or one for all.
#[inline(always)]
fn turn<S: Simd>(re: &mut [Line], im: &mut [Line], phases: &[(S, S)]) {
    for (v, (re, im)) in re.iter_mut().zip(im).enumerate() {
        let (cos, sin) = phases[if phases.len() == 1 { 0 } else { v }];
        let (x, y) = (S::load(re), S::load(im));
        (x * cos).mul_add(S::splat(1.0), -(y * sin)).store(re);
        x.mul_add(sin, y * cos).store(im);
    }
}

/// Change of the slow basis: `out = change * psi`.
#[inline(always)]
fn apply_change<S: Simd>(change: &Change, width: usize, psi: [&[Line]; 2], out: [&mut [Line]; 2]) {
    let [out_re, out_im] = out;
    let complex = !change.im.is_empty();
    for (row, range) in change.start.windows(2).enumerate() {
        let index = &change.index[range[0]..range[1]];
        let re = &change.re[range[0]..range[1]];
        let im = if complex { &change.im[range[0]..range[1]] } else { &[] };
        let mut v = 0;
        while v < width {
            let at = row * width + v;
            if v + 4 <= width {
                let (x, y) = combine::<S, 4>(index, re, im, width, v, psi);
                for w in 0..4 {
                    x[w].store(&mut out_re[at + w]);
                    y[w].store(&mut out_im[at + w]);
                }
                v += 4;
            } else {
                let (x, y) = combine::<S, 1>(index, re, im, width, v, psi);
                x[0].store(&mut out_re[at]);
                y[0].store(&mut out_im[at]);
                v += 1;
            }
        }
    }
}

#[inline(always)]
fn combine<S: Simd, const W: usize>(
    index: &[u16], re: &[f64], im: &[f64], width: usize, v: usize, psi: [&[Line]; 2],
) -> ([S; W], [S; W]) {
    let (mut x, mut y) = ([S::zero(); W], [S::zero(); W]);
    for (k, &i) in index.iter().enumerate() {
        let at = i as usize * width + v;
        let (from_re, from_im) = (&psi[0][at..at + W], &psi[1][at..at + W]);
        let a = S::splat(re[k]);
        for w in 0..W {
            x[w] = a.mul_add(S::load(&from_re[w]), x[w]);
            y[w] = a.mul_add(S::load(&from_im[w]), y[w]);
        }
        if !im.is_empty() {
            let b = S::splat(im[k]);
            for w in 0..W {
                x[w] = b.neg_mul_add(S::load(&from_im[w]), x[w]);
                y[w] = b.mul_add(S::load(&from_re[w]), y[w]);
            }
        }
    }
    (x, y)
}

impl<const M: usize> Kernel for Run<'_, M> {
    type Output = Result<(), String>;

    #[inline(always)]
    fn run<S: Simd>(self) -> Self::Output {
        let p = self.p;
        let (n, w) = (p.n, self.task.width);
        // Time scale of each vector; one for all if they are the same.
        let point_of = |v: usize, l: usize| {
            let points = &self.task.points;
            let k = if M == 1 { (v * LANES + l) / self.task.states } else { l };
            points[k.min(points.len() - 1)]
        };
        let shared = M != 1 || self.task.points.len() == 1;
        let time_scales: Vec<Line> = (0..if shared { 1 } else { w })
            .map(|v| Line(std::array::from_fn(|l| p.time_scales[point_of(v, l)])))
            .collect();
        let time_scale: S = self.each(|b| p.time_scales[b]);
        let shifts: Vec<S> =
            p.order.labels.iter().map(|&l| self.each(|b| p.shifts[b * n + l])).collect();
        let scales: Vec<S> = (0..p.m).map(|f| self.each(|b| p.scales[b * p.m + f])).collect();
        let beats: Vec<S> = (0..p.m).map(|f| self.each(|b| p.beats[b * p.m + f])).collect();
        let none = (S::zero(), S::zero());
        let mut coefficients: Vec<Coefficients<S>> = scales
            .iter()
            .map(|&x| Coefficients { mean: (x, S::zero()), first: none, second: none })
            .collect();

        let mut psi = [std::mem::take(&mut self.task.re), std::mem::take(&mut self.task.im)];
        let lines = || vec![Line::ZERO; n * w];
        let mut other = [lines(), lines()];
        let mut series = Series {
            now: [lines(), lines()],
            before: [lines(), lines()],
            out: [lines(), lines()],
            bessel: vec![],
        };
        let mut layout = Layout::default();
        let mut diagonal = Diagonal(vec![0.0; n * M + LANES]);
        let mut h = Operator::default();
        let mut average = Average::default();
        let mut angles: Vec<S> = vec![S::zero(); time_scales.len()];
        let mut phases: Vec<(S, S)> = vec![none; time_scales.len()];

        for (s, step) in self.steps.iter().enumerate() {
            let t = self.first + s;
            let dt = p.dt[t];
            for (angle, scale) in angles.iter_mut().zip(&time_scales) {
                *angle = S::splat(-dt) * S::load(scale);
            }
            for f in (0..p.m).filter(|&f| p.beating[f]) {
                let (cos, sin) = cos_sin(beats[f] * S::splat(p.times[t]) * time_scale);
                let c = (scales[f] * cos, scales[f] * sin);
                coefficients[f].mean = c;
                if p.method != Method::Frozen {
                    let half = (beats[f] * S::splat(0.5 * dt) * time_scale).line();
                    let mut moments = [Line::ZERO; 3];
                    for l in 0..M {
                        for (to, x) in moments.iter_mut().zip(beat_moments(half.0[l])) {
                            to.0[l] = x;
                        }
                    }
                    let [mean, first, second] = moments.map(|x| {
                        if M == 1 { S::splat(x.0[0]) } else { S::load(&x) }
                    });
                    coefficients[f] = Coefficients {
                        mean: (c.0 * mean, c.1 * mean),
                        first: (-(c.1 * first), c.0 * first),
                        second: (-(c.0 * second), -(c.1 * second)),
                    };
                }
            }

            let [out_re, out_im] = &mut other;
            apply_change::<S>(&step.change, w, [&psi[0], &psi[1]], [out_re, out_im]);
            std::mem::swap(&mut psi, &mut other);

            let [re, im] = &mut psi;
            for &i in &step.isolated {
                let energy = S::splat(step.energies[i]) + shifts[i];
                for (phase, &angle) in phases.iter_mut().zip(&angles) {
                    *phase = cos_sin(energy * angle);
                }
                turn(&mut re[i * w..(i + 1) * w], &mut im[i * w..(i + 1) * w], &phases);
            }

            for block in &step.blocks {
                let k = block.levels.len();
                for (u, &i) in block.levels.iter().enumerate() {
                    series.now[0][u * w..(u + 1) * w].copy_from_slice(&re[i * w..(i + 1) * w]);
                    series.now[1][u * w..(u + 1) * w].copy_from_slice(&im[i * w..(i + 1) * w]);
                    diagonal.set::<S, M>(u, S::splat(step.energies[i]) + shifts[i]);
                }
                // Exact, because the blocks do not mix.
                if series.now.iter().all(|x| flat(&x[..k * w]).iter().all(|x| *x == 0.0)) {
                    continue;
                }
                layout.set::<M>(&block.manifolds);
                let beating = block.couplings.iter().any(|x| p.beating[x.field]);
                let complex = beating || block.couplings.iter().any(|x| x.matrix.complex());
                assemble::<S, M>(&layout, block, |f| coefficients[f].mean, complex, &mut h);
                if beating && p.method != Method::Frozen {
                    average.apply::<S, M>(
                        p.method, &layout, block, &coefficients, &diagonal,
                        S::splat(dt) * time_scale, &mut h,
                    );
                }
                series.apply::<S, M>(&layout, k, w, &mut h, complex, &mut diagonal, &angles)?;
                for (u, &i) in block.levels.iter().enumerate() {
                    re[i * w..(i + 1) * w].copy_from_slice(&series.out[0][u * w..(u + 1) * w]);
                    im[i * w..(i + 1) * w].copy_from_slice(&series.out[1][u * w..(u + 1) * w]);
                }
            }
        }
        let [re, im] = psi;
        self.task.re = re;
        self.task.im = im;
        Ok(())
    }
}

/// Adds up the fields' couplings, each times its coefficient. Fields that beat but have no
/// moment of the wanted order must have a zero coefficient.
#[inline(always)]
fn assemble<S: Simd, const M: usize>(
    layout: &Layout, block: &Block, coefficient: impl Fn(usize) -> (S, S), complex: bool,
    out: &mut Operator,
) {
    out.clear(layout);
    for x in &block.couplings {
        let part = layout.part::<M>(x.lower, x.higher);
        let (cr, ci) = coefficient(x.field);
        out.require(part);
        let stored = x.matrix.width();
        for i in 0..part.rows {
            for v in 0..part.width {
                let read = |lines: &[Line]| {
                    if M == 1 {
                        S::load(&lines[i * stored + v])
                    } else {
                        S::splat(lines[i * stored + v / LANES].0[v % LANES])
                    }
                };
                let at = part.start + i * part.width + v;
                let a = read(&x.matrix.re);
                let mut re = cr.mul_add(a, S::load(&out.re[at]));
                if complex {
                    let mut im = ci.mul_add(a, S::load(&out.im[at]));
                    if x.matrix.complex() {
                        let b = read(&x.matrix.im);
                        re = ci.neg_mul_add(b, re);
                        im = cr.mul_add(b, im);
                    }
                    im.store(&mut out.im[at]);
                }
                re.store(&mut out.re[at]);
            }
        }
    }
    out.complete::<S, M>(layout, complex);
}

/// Beats integrated over the step with the Magnus series.
#[derive(Default)]
struct Average {
    first: Operator,
    second: Operator,
    a: Operator,
    b: Operator,
    c: Operator,
    x: Operator,
    scratch: Vec<Line>,
}

impl Average {
    /// Turns `h`, averaged over the step, into the effective Hamiltonian of the step.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn apply<S: Simd, const M: usize>(
        &mut self, method: Method, layout: &Layout, block: &Block,
        coefficients: &[Coefficients<S>], diagonal: &Diagonal, dt: S, h: &mut Operator,
    ) {
        let Self { first, second, a, b, c, x, scratch } = self;
        assemble::<S, M>(layout, block, |f| coefficients[f].first, true, first);
        if method == Method::Fourth {
            // h + i dt [h, first]; see `_beat_averaged_hamiltonian` in Python.
            commutator::<S, M>(layout, h, Some(diagonal), first, dt, a, scratch);
            h.add::<S, M>(layout, 1.0, a);
            return;
        }
        // The same function with `second`.
        assemble::<S, M>(layout, block, |f| coefficients[f].second, true, second);
        // x1 = h - 5/2 second, with the diagonal; x2 = 12 first; x3 = 30 second.
        x.clear(layout);
        x.add::<S, M>(layout, 1.0, h);
        x.add::<S, M>(layout, -2.5, second);
        // a = -i dt [x1, x2]
        commutator::<S, M>(layout, x, Some(diagonal), first, -(dt * S::splat(12.0)), a, scratch);
        // b = -i dt [x1, 2 x3 + a]
        second.add::<S, M>(layout, 1.0 / 60.0, a);
        commutator::<S, M>(layout, x, Some(diagonal), second, -(dt * S::splat(60.0)), b, scratch);
        second.add::<S, M>(layout, -1.0 / 60.0, a);
        // h += -i dt / 240 [-20 x1 - x3 + a, x2 - b / 60], as a commutator with x1 and one
        // with the rest, which has no diagonal.
        first.add::<S, M>(layout, -1.0 / 720.0, b);
        commutator::<S, M>(layout, x, Some(diagonal), first, dt, c, scratch);
        h.add::<S, M>(layout, 1.0, c);
        a.add::<S, M>(layout, -30.0, second);
        commutator::<S, M>(layout, a, None, first, -(dt * S::splat(0.05)), c, scratch);
        h.add::<S, M>(layout, 1.0, c);
    }
}

/// The states of a block, and what `exp(-i H dt)` needs.
struct Series {
    /// The states; on return garbage.
    now: [Vec<Line>; 2],
    before: [Vec<Line>; 2],
    /// The result.
    out: [Vec<Line>; 2],
    bessel: Vec<Vec<f64>>,
}

impl Series {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn apply<S: Simd, const M: usize>(
        &mut self, layout: &Layout, k: usize, w: usize, h: &mut Operator, complex: bool,
        diagonal: &mut Diagonal, angles: &[S],
    ) -> Result<(), String> {
        // Bounds of the eigenvalues, from Gershgorin circles, for each matrix. All of them
        // are then scaled by the same number, so that they share the Bessel functions.
        let (mut low, mut high) = ([f64::INFINITY; LANES], [f64::NEG_INFINITY; LANES]);
        for (g, &(start, rows)) in layout.manifolds.iter().enumerate() {
            for i in 0..rows {
                let mut sum = S::zero();
                for c in 0..layout.count() {
                    let part = layout.part::<M>(g, c);
                    if !h.present[part.number] {
                        continue;
                    }
                    let row = part.start + i * part.width;
                    for at in row..row + part.width {
                        let a = S::load(&h.re[at]);
                        sum = sum
                            + if complex {
                                let b = S::load(&h.im[at]);
                                a.mul_add(a, b * b).sqrt()
                            } else {
                                a.abs()
                            };
                    }
                }
                let mut sum = sum.line().0;
                if M == 1 {
                    sum[0] = sum.iter().sum();
                }
                for l in 0..M {
                    let d = diagonal.0[(start + i) * M + l];
                    low[l] = low[l].min(d - sum[l]);
                    high[l] = high[l].max(d + sum[l]);
                }
            }
        }
        let mut middle = [0.0; LANES];
        let mut radius = 1.0f64; // in rad/s; avoids dividing by zero
        for l in 0..M {
            middle[l] = 0.5 * (low[l] + high[l]);
            radius = radius.max(0.5 * (high[l] - low[l]));
        }
        let longest = angles.iter().flat_map(|x| x.line().0).fold(0.0, |a: f64, x| a.max(-x));
        let phase = radius * longest;
        if phase.is_nan() || phase > LONGEST_STEP {
            return Err("a timestep is far too long for this Hamiltonian; use more steps".into());
        }
        if M == 1 {
            middle = [middle[0]; LANES];
        }
        let middle = S::load(&Line(middle));

        // Bessel functions for each time step length: `angles` are minus `dt`.
        let mut found: Vec<f64> = vec![];
        let mut which = vec![[0u8; LANES]; angles.len()];
        for (angle, which) in angles.iter().zip(&mut which) {
            for (x, which) in angle.line().0.iter().zip(which) {
                let at = found.iter().position(|y| y == x).unwrap_or_else(|| {
                    found.push(*x);
                    found.len() - 1
                });
                *which = at as u8;
            }
        }
        self.bessel.resize_with(self.bessel.len().max(found.len()), Vec::new);
        let mut terms = 1;
        for (x, out) in found.iter().zip(&mut self.bessel) {
            terms = terms.max(bessel(-radius * x, SERIES_TOLERANCE, out));
        }

        // X = 2 (H - middle) / radius
        let scale = S::splat(2.0 / radius);
        for part in (0..layout.count().pow(2)).filter(|&x| h.present[x]) {
            let part = layout.part::<M>(part / layout.count(), part % layout.count());
            for at in part.range() {
                (scale * S::load(&h.re[at])).store(&mut h.re[at]);
                if complex {
                    (scale * S::load(&h.im[at])).store(&mut h.im[at]);
                }
            }
        }
        for u in 0..k {
            diagonal.set::<S, M>(u, (diagonal.row::<S, M>(u) - middle) * scale);
        }

        let mut weights: Vec<S> = vec![S::zero(); angles.len()];
        for q in 0..terms {
            if q > 0 {
                self.recur::<S, M>(layout, k, w, h, complex, diagonal, q == 1);
            }
            // (-i)^q, times two except for the first term
            let sign = [1.0, -1.0, -1.0, 1.0][q % 4] * if q == 0 { 1.0 } else { 2.0 };
            for (weight, which) in weights.iter_mut().zip(&which) {
                let x = which.map(|x| sign * self.bessel[x as usize].get(q).unwrap_or(&0.0));
                *weight = S::load(&Line(x));
            }
            let weight = |x: usize| weights[if weights.len() == 1 { 0 } else { x % w }];
            let [out_re, out_im] = &mut self.out;
            let [re, im] = &self.now;
            for x in 0..k * w {
                let c = weight(x);
                let (a, b) = (S::load(&re[x]), S::load(&im[x]));
                let (a, b) = if q == 0 {
                    (c * a, c * b)
                } else {
                    let (y, z) = (S::load(&out_re[x]), S::load(&out_im[x]));
                    if q % 2 == 0 {
                        (c.mul_add(a, y), c.mul_add(b, z))
                    } else {
                        (c.neg_mul_add(b, y), c.mul_add(a, z))
                    }
                };
                a.store(&mut out_re[x]);
                b.store(&mut out_im[x]);
            }
        }
        let phases: Vec<(S, S)> = angles.iter().map(|&a| cos_sin(middle * a)).collect();
        let [re, im] = &mut self.out;
        for (re, im) in re[..k * w].chunks_exact_mut(w).zip(im[..k * w].chunks_exact_mut(w)) {
            turn(re, im, &phases);
        }
        Ok(())
    }

    /// Next Chebyshev polynomial of `H`, applied to the states: `T_1 = X T_0 / 2` and then
    /// `T_{q+1} = X T_q - T_{q-1}`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn recur<S: Simd, const M: usize>(
        &mut self, layout: &Layout, k: usize, w: usize, h: &Operator, complex: bool,
        diagonal: &Diagonal, first: bool,
    ) {
        let [to_re, to_im] = &mut self.before;
        let [re, im] = &self.now;
        for u in 0..k {
            let d = diagonal.row::<S, M>(u);
            for x in u * w..(u + 1) * w {
                for (from, to) in [(re, &mut *to_re), (im, &mut *to_im)] {
                    let mut y = d * S::load(&from[x]);
                    if !first {
                        y = y - S::load(&to[x]);
                    }
                    y.store(&mut to[x]);
                }
            }
        }
        for (g, &(row, rows)) in layout.manifolds.iter().enumerate() {
            for (c, &(column, cols)) in layout.manifolds.iter().enumerate() {
                let part = layout.part::<M>(g, c);
                if !h.present[part.number] {
                    continue;
                }
                let (rows, columns) = (row * w..(row + rows) * w, column * w..(column + cols) * w);
                let stride = part.width * LANES;
                let a = [flat(&h.re[part.range()]), flat(&h.im[part.range()])];
                let x = [&re[columns.clone()], &im[columns]];
                let y = [&mut to_re[rows.clone()], &mut to_im[rows]];
                if complex {
                    S::call(Product::<M, true, true>::new(part.rows, part.cols, w, stride, a, x, y));
                } else {
                    S::call(Product::<M, false, true>::new(part.rows, part.cols, w, stride, a, x, y));
                }
            }
        }
        if first {
            for x in to_re[..k * w].iter_mut().chain(&mut to_im[..k * w]) {
                (S::splat(0.5) * S::load(x)).store(x);
            }
        }
        std::mem::swap(&mut self.now, &mut self.before);
    }
}
