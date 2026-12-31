//! Dense matrices for the work that the scan points share.

use crate::simd::{flat, flat_mut, Cpu, Line, Product, LANES};
use num_complex::Complex64 as C;
use std::cell::RefCell;

/// Buffers kept by each thread. Threads that allocate and free arrays of this size at every
/// step hold each other up.
const KEPT: usize = 256;

thread_local! {
    static BUFFERS: RefCell<Vec<Vec<Line>>> = const { RefCell::new(vec![]) };
}

fn buffer(size: usize) -> Vec<Line> {
    if size == 0 {
        return vec![];
    }
    let mut x = BUFFERS.with(|kept| kept.borrow_mut().pop()).unwrap_or_default();
    x.clear();
    x.resize(size, Line::ZERO);
    x
}

fn keep(x: Vec<Line>) {
    if x.capacity() > 0 {
        // A thread that is ending has no buffers any more.
        let _ = BUFFERS.try_with(|kept| {
            let mut kept = kept.borrow_mut();
            if kept.len() < KEPT {
                kept.push(x);
            }
        });
    }
}

/// A row-major matrix with rows padded to whole vectors. `im` is empty if it is real.
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub re: Vec<Line>,
    pub im: Vec<Line>,
}

impl Drop for Matrix {
    fn drop(&mut self) {
        keep(std::mem::take(&mut self.re));
        keep(std::mem::take(&mut self.im));
    }
}

impl Clone for Matrix {
    fn clone(&self) -> Self {
        let mut x = Self::zeros(self.rows, self.cols, self.complex());
        x.re.copy_from_slice(&self.re);
        x.im.copy_from_slice(&self.im);
        x
    }
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize, complex: bool) -> Self {
        let size = rows * cols.div_ceil(LANES);
        Self { rows, cols, re: buffer(size), im: buffer(if complex { size } else { 0 }) }
    }

    /// Fills a matrix from its elements, and stores it as real if they all are.
    pub fn from_fn(rows: usize, cols: usize, f: impl Fn(usize, usize) -> C) -> Self {
        let mut x = Self::zeros(rows, cols, true);
        for i in 0..rows {
            for j in 0..cols {
                x.set(i, j, f(i, j));
            }
        }
        x.simplified()
    }

    pub fn complex(&self) -> bool {
        !self.im.is_empty()
    }

    /// Vectors in a row.
    pub fn width(&self) -> usize {
        self.cols.div_ceil(LANES)
    }

    pub fn at(&self, i: usize, j: usize) -> C {
        let x = i * self.width() * LANES + j;
        C::new(flat(&self.re)[x], if self.complex() { flat(&self.im)[x] } else { 0.0 })
    }

    /// Sets an element. The imaginary part of a real matrix is not stored.
    pub fn set(&mut self, i: usize, j: usize, value: C) {
        let x = i * self.width() * LANES + j;
        flat_mut(&mut self.re)[x] = value.re;
        if self.complex() {
            flat_mut(&mut self.im)[x] = value.im;
        }
    }

    /// Drops an imaginary part that is exactly zero.
    pub fn simplified(mut self) -> Self {
        if flat(&self.im).iter().all(|x| *x == 0.0) {
            keep(std::mem::take(&mut self.im));
        }
        self
    }

    pub fn adjoint(&self) -> Self {
        let mut y = Self::zeros(self.cols, self.rows, self.complex());
        let (from, to) = (self.width() * LANES, y.width() * LANES);
        let parts = [(&self.re, &mut y.re, 1.0), (&self.im, &mut y.im, -1.0)];
        for (x, y, sign) in parts {
            if x.is_empty() {
                continue;
            }
            let (x, y) = (flat(x), flat_mut(y));
            // In small tiles, so that the writes stay in cache.
            for start in (0..self.rows).step_by(LANES) {
                for i in start..(start + LANES).min(self.rows) {
                    let row = &x[i * from..][..self.cols];
                    for (x, y) in row.iter().zip(y[i..].iter_mut().step_by(to)) {
                        *y = sign * x;
                    }
                }
            }
        }
        y
    }

    /// The real part of a row.
    pub fn row(&self, i: usize) -> &[f64] {
        &flat(&self.re)[i * self.width() * LANES..][..self.cols]
    }

    pub fn row_mut(&mut self, i: usize) -> &mut [f64] {
        let start = i * self.width() * LANES;
        let cols = self.cols;
        &mut flat_mut(&mut self.re)[start..][..cols]
    }

    /// Absolute values of the elements.
    pub fn magnitude(&self) -> Self {
        let mut y = Self::zeros(self.rows, self.cols, false);
        for (y, x) in flat_mut(&mut y.re).iter_mut().zip(flat(&self.re)) {
            *y = x.abs();
        }
        if self.complex() {
            for (y, x) in flat_mut(&mut y.re).iter_mut().zip(flat(&self.im)) {
                *y = (*y * *y + x * x).sqrt();
            }
        }
        y
    }

    /// The given rows, in that order.
    pub fn select(&self, rows: &[usize]) -> Self {
        let w = self.width();
        let mut y = Self::zeros(rows.len(), self.cols, self.complex());
        for (x, y) in [(&self.re, &mut y.re), (&self.im, &mut y.im)] {
            for (y, &i) in y.chunks_exact_mut(w).zip(rows) {
                y.copy_from_slice(&x[i * w..(i + 1) * w]);
            }
        }
        y
    }

    pub fn times(&self, x: &Self, cpu: Cpu) -> Self {
        assert!(self.cols == x.rows);
        let mut y = Self::zeros(self.rows, x.cols, self.complex() || x.complex());
        let (rows, inner, width, stride) = (self.rows, x.rows, x.width(), self.width() * LANES);
        let (a, b) = ([flat(&self.re), flat(&self.im)], [&x.re[..], &x.im[..]]);
        let c = [&mut y.re[..], &mut y.im[..]];
        match (self.complex(), x.complex()) {
            (false, false) => {
                cpu.run(Product::<1, false, false>::new(rows, inner, width, stride, a, b, c))
            }
            (false, true) => {
                cpu.run(Product::<1, false, true>::new(rows, inner, width, stride, a, b, c))
            }
            (true, false) => {
                cpu.run(Product::<1, true, false>::new(rows, inner, width, stride, a, b, c))
            }
            (true, true) => {
                cpu.run(Product::<1, true, true>::new(rows, inner, width, stride, a, b, c))
            }
        }
        y
    }
}
