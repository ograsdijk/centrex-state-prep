//! Eigensolvers: a small real symmetric one, and LAPACK's `zheevd` and `dsyevd` from SciPy.

use num_complex::Complex64 as C;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_char;

/// QL iterations allowed per eigenvalue. Two or three are normal.
const MAX_ITERATIONS: usize = 60;

/// Eigenvalues and eigenvectors of a real symmetric matrix, unsorted.
///
/// Householder reduction followed by implicit QL (EISPACK `tred2` and `tql2`). For the
/// blocks of up to about 12 states it is faster than a LAPACK call. `z` is the
/// row-major matrix and returns the eigenvectors in its columns; `e` is scratch.
#[inline(always)]
pub fn eigh_columns(n: usize, z: &mut [f64], d: &mut [f64], e: &mut [f64]) -> Result<(), String> {
    let at = |i: usize, j: usize| i * n + j;
    if n == 1 {
        d[0] = z[0];
        z[0] = 1.0;
        return Ok(());
    }

    // Reduction to tridiagonal form.
    for j in 0..n {
        d[j] = z[at(n - 1, j)];
    }
    for i in (1..n).rev() {
        let mut h = 0.0;
        let scale: f64 = d[..i].iter().map(|x| x.abs()).sum();
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = z[at(i - 1, j)];
                z[at(i, j)] = 0.0;
                z[at(j, i)] = 0.0;
            }
        } else {
            for x in d[..i].iter_mut() {
                *x /= scale;
                h += *x * *x;
            }
            let f = d[i - 1];
            let g = if f > 0.0 { -h.sqrt() } else { h.sqrt() };
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            e[..i].fill(0.0);
            for j in 0..i {
                let f = d[j];
                z[at(j, i)] = f;
                let mut g = e[j] + z[at(j, j)] * f;
                for k in j + 1..i {
                    g += z[at(k, j)] * d[k];
                    e[k] += z[at(k, j)] * f;
                }
                e[j] = g;
            }
            let mut f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let half = f / (h + h);
            for j in 0..i {
                e[j] -= half * d[j];
            }
            for j in 0..i {
                let (f, g) = (d[j], e[j]);
                for k in j..i {
                    z[at(k, j)] -= f * e[k] + g * d[k];
                }
                d[j] = z[at(i - 1, j)];
                z[at(i, j)] = 0.0;
            }
        }
        d[i] = h;
    }

    // Accumulate the transformations.
    for i in 0..n - 1 {
        z[at(n - 1, i)] = z[at(i, i)];
        z[at(i, i)] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = z[at(k, i + 1)] / h;
            }
            for j in 0..=i {
                let mut g = 0.0;
                for k in 0..=i {
                    g += z[at(k, i + 1)] * z[at(k, j)];
                }
                for k in 0..=i {
                    z[at(k, j)] -= g * d[k];
                }
            }
        }
        for k in 0..=i {
            z[at(k, i + 1)] = 0.0;
        }
    }
    for j in 0..n {
        d[j] = z[at(n - 1, j)];
        z[at(n - 1, j)] = 0.0;
    }
    z[at(n - 1, n - 1)] = 1.0;

    // QL iterations on the tridiagonal matrix.
    e.copy_within(1..n, 0);
    e[n - 1] = 0.0;
    let mut shift = 0.0;
    let mut size = 0.0f64;
    for l in 0..n {
        size = size.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n - 1 && e[m].abs() > f64::EPSILON * size {
            m += 1;
        }
        if m > l {
            let mut iterations = 0;
            loop {
                iterations += 1;
                if iterations > MAX_ITERATIONS {
                    return Err("the real eigensolver did not converge".into());
                }
                let g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let h = g - d[l];
                for x in d[l + 2..n].iter_mut() {
                    *x -= h;
                }
                shift += h;
                p = d[m];
                let (mut c, mut c2, mut c3) = (1.0, 1.0, 1.0);
                let (mut s, mut s2) = (0.0, 0.0);
                let el1 = e[l + 1];
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    let g = c * e[i];
                    let h = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    for k in 0..n {
                        let h = z[at(k, i + 1)];
                        let q = z[at(k, i)];
                        z[at(k, i + 1)] = s * q + c * h;
                        z[at(k, i)] = c * q - s * h;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= f64::EPSILON * size {
                    break;
                }
            }
        }
        d[l] += shift;
        e[l] = 0.0;
    }
    Ok(())
}

/// The same with the eigenvectors in the rows, as from LAPACK.
pub fn eigh_small(n: usize, z: &mut [f64], d: &mut [f64]) -> Result<(), String> {
    eigh_columns(n, z, d, &mut vec![0.0; n])?;
    for i in 0..n {
        for j in 0..i {
            z.swap(i * n + j, j * n + i);
        }
    }
    Ok(())
}

/// `zheevd` as published by `scipy.linalg.cython_lapack`: 32-bit integers and no
/// hidden string lengths.
type Zheevd = unsafe extern "C" fn(
    *mut c_char,
    *mut c_char,
    *mut i32,
    *mut C,
    *mut i32,
    *mut f64,
    *mut C,
    *mut i32,
    *mut f64,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut i32,
);

/// `dsyevd` from the same place.
type Dsyevd = unsafe extern "C" fn(
    *mut c_char,
    *mut c_char,
    *mut i32,
    *mut f64,
    *mut i32,
    *mut f64,
    *mut f64,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut i32,
);

/// Work arrays, kept by each thread for each matrix type and size.
struct Workspace {
    work: Vec<C>,
    rwork: Vec<f64>,
    iwork: Vec<i32>,
}

thread_local! {
    static WORKSPACES: RefCell<HashMap<(bool, usize), Workspace>> = RefCell::new(HashMap::new());
}

pub struct Lapack {
    zheevd: Zheevd,
    dsyevd: Dsyevd,
}

impl Lapack {
    /// # Safety
    /// The addresses must be SciPy's `zheevd` and `dsyevd`; Python checks the signatures.
    pub unsafe fn new(zheevd: usize, dsyevd: usize) -> Result<Self, String> {
        if zheevd == 0 || dsyevd == 0 {
            return Err("no address for a LAPACK routine".into());
        }
        Ok(Self {
            zheevd: std::mem::transmute::<usize, Zheevd>(zheevd),
            dsyevd: std::mem::transmute::<usize, Dsyevd>(dsyevd),
        })
    }

    fn call(&self, k: usize, mut a: Entries, d: &mut [f64], ws: &mut Workspace, query: bool) -> i32 {
        let size = match &a {
            Entries::Complex(a) => a.len(),
            Entries::Real(a) => a.len(),
        };
        assert!(size == k * k && d.len() == k);
        let (mut jobz, mut uplo) = (b'V' as c_char, b'U' as c_char);
        let (mut n, mut lda, mut info) = (k as i32, k as i32, 0);
        let length = |size: usize| if query { -1 } else { size as i32 };
        let mut lwork = length(ws.work.len());
        let mut lrwork = length(ws.rwork.len());
        let mut liwork = length(ws.iwork.len());
        // SAFETY: the array lengths are asserted above or passed along.
        unsafe {
            match &mut a {
                Entries::Complex(a) => (self.zheevd)(
                    &mut jobz,
                    &mut uplo,
                    &mut n,
                    a.as_mut_ptr(),
                    &mut lda,
                    d.as_mut_ptr(),
                    ws.work.as_mut_ptr(),
                    &mut lwork,
                    ws.rwork.as_mut_ptr(),
                    &mut lrwork,
                    ws.iwork.as_mut_ptr(),
                    &mut liwork,
                    &mut info,
                ),
                Entries::Real(a) => (self.dsyevd)(
                    &mut jobz,
                    &mut uplo,
                    &mut n,
                    a.as_mut_ptr(),
                    &mut lda,
                    d.as_mut_ptr(),
                    ws.rwork.as_mut_ptr(),
                    &mut lrwork,
                    ws.iwork.as_mut_ptr(),
                    &mut liwork,
                    &mut info,
                ),
            }
        }
        info
    }

    fn workspace(&self, k: usize, real: bool) -> Workspace {
        let mut ws = Workspace { work: vec![C::ZERO; 1], rwork: vec![0.0; 1], iwork: vec![0; 1] };
        // At least the documented minimum, whatever the query returns.
        let mut sizes = (2 * k + k * k, 1 + 6 * k + 2 * k * k, 3 + 5 * k);
        let (mut a, mut b) = (vec![C::ZERO; k * k], vec![0.0; k * k]);
        let entries = if real { Entries::Real(&mut b) } else { Entries::Complex(&mut a) };
        if self.call(k, entries, &mut vec![0.0; k], &mut ws, true) == 0 {
            sizes.0 = sizes.0.max(ws.work[0].re as usize);
            sizes.1 = sizes.1.max(ws.rwork[0] as usize);
            sizes.2 = sizes.2.max(ws.iwork[0] as usize);
        }
        Workspace {
            work: vec![C::ZERO; sizes.0],
            rwork: vec![0.0; sizes.1],
            iwork: vec![0; sizes.2],
        }
    }

    fn solve(&self, k: usize, a: Entries, d: &mut [f64]) -> Result<(), String> {
        let real = matches!(a, Entries::Real(_));
        WORKSPACES.with(|all| {
            let mut all = all.borrow_mut();
            let ws = all.entry((real, k)).or_insert_with(|| self.workspace(k, real));
            match self.call(k, a, d, ws, false) {
                0 => Ok(()),
                info => Err(format!("LAPACK failed for a block of {k} states (info = {info})")),
            }
        })
    }

    /// Eigen-decomposition of a row-major Hermitian matrix, eigenvalues ascending.
    ///
    /// LAPACK reads the matrix by columns, so it sees the complex conjugate. On return
    /// row `v` of `a` is therefore the complex conjugate of eigenvector `v`.
    pub fn eigh(&self, k: usize, a: &mut [C], d: &mut [f64]) -> Result<(), String> {
        self.solve(k, Entries::Complex(a), d)
    }

    /// The same for a real symmetric matrix.
    pub fn eigh_real(&self, k: usize, a: &mut [f64], d: &mut [f64]) -> Result<(), String> {
        self.solve(k, Entries::Real(a), d)
    }
}

enum Entries<'a> {
    Complex(&'a mut [C]),
    Real(&'a mut [f64]),
}
