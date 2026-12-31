//! Vectors of eight doubles, for the instruction set found at run time.
//!
//! Code that uses them is generic over [`Simd`] and implements [`Kernel`]. [`Cpu::run`]
//! compiles it for each instruction set and calls the right version. Everything a kernel
//! calls with a `Simd` type must be `#[inline(always)]`, because only then it is compiled
//! for that instruction set too.

use std::ops::{Add, Mul, Neg, Sub};

pub const LANES: usize = 8;

/// Storage of one vector, aligned to a cache line.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Line(pub [f64; LANES]);

impl Line {
    pub const ZERO: Self = Self([0.0; LANES]);
}

/// The doubles in `lines`.
pub fn flat(lines: &[Line]) -> &[f64] {
    // SAFETY: a `Line` is eight doubles without padding.
    unsafe { std::slice::from_raw_parts(lines.as_ptr().cast(), lines.len() * LANES) }
}

pub fn flat_mut(lines: &mut [Line]) -> &mut [f64] {
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts_mut(lines.as_mut_ptr().cast(), lines.len() * LANES) }
}

pub trait Simd:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
{
    /// Whether there are 32 registers of this width, instead of 16 of half of it.
    const WIDE: bool;

    fn splat(x: f64) -> Self;
    fn load(x: &Line) -> Self;
    fn store(self, x: &mut Line);
    /// `self * b + c`
    fn mul_add(self, b: Self, c: Self) -> Self;
    /// `c - self * b`
    fn neg_mul_add(self, b: Self, c: Self) -> Self;
    /// Nearest integer.
    fn round(self) -> Self;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    /// Runs a kernel as a separate function compiled for this instruction set.
    fn call<K: Kernel>(kernel: K) -> K::Output;

    #[inline(always)]
    fn zero() -> Self {
        Self::splat(0.0)
    }

    #[inline(always)]
    fn line(self) -> Line {
        let mut x = Line::ZERO;
        self.store(&mut x);
        x
    }
}

pub trait Kernel {
    type Output;
    /// Must be `#[inline(always)]`.
    fn run<S: Simd>(self) -> Self::Output;
}

/// Instruction set to use.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Cpu {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

impl Cpu {
    /// The best one this processor has, or the one asked for by name.
    pub fn detect(name: Option<&str>) -> Result<Self, String> {
        let mut available = vec![(Self::Portable, "portable")];
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::is_x86_feature_detected as has;
            if has!("avx2") && has!("fma") {
                available.push((Self::Avx2, "avx2"));
                if has!("avx512f") {
                    available.push((Self::Avx512, "avx512"));
                }
            }
        }
        match name {
            None => Ok(available[available.len() - 1].0),
            Some(name) => available
                .iter()
                .find(|x| x.1 == name)
                .map(|x| x.0)
                .ok_or_else(|| format!("this processor cannot run {name:?} code")),
        }
    }

    pub fn run<K: Kernel>(self, kernel: K) -> K::Output {
        match self {
            Self::Portable => Portable::call(kernel),
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => x86::Avx2::call(kernel),
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => x86::Avx512::call(kernel),
        }
    }
}

macro_rules! operators {
    ($type:ty, $($trait:ident $method:ident |$a:ident, $b:ident| $body:expr;)*) => {
        $(impl $trait for $type {
            type Output = Self;
            #[inline(always)]
            fn $method(self, other: Self) -> Self {
                let ($a, $b) = (self, other);
                $body
            }
        })*
        impl Neg for $type {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                Self::zero() - self
            }
        }
    };
}

/// Plain arrays, which the compiler turns into whatever the target always has.
#[derive(Clone, Copy)]
pub struct Portable([f64; LANES]);

impl Portable {
    #[inline(always)]
    fn map(self, f: impl Fn(f64) -> f64) -> Self {
        Self(self.0.map(f))
    }
    #[inline(always)]
    fn zip(self, other: Self, f: impl Fn(f64, f64) -> f64) -> Self {
        Self(std::array::from_fn(|l| f(self.0[l], other.0[l])))
    }
}

operators! { Portable,
    Add add |a, b| a.zip(b, |x, y| x + y);
    Sub sub |a, b| a.zip(b, |x, y| x - y);
    Mul mul |a, b| a.zip(b, |x, y| x * y);
}

impl Simd for Portable {
    const WIDE: bool = false;
    #[inline(always)]
    fn splat(x: f64) -> Self {
        Self([x; LANES])
    }
    #[inline(always)]
    fn load(x: &Line) -> Self {
        Self(x.0)
    }
    #[inline(always)]
    fn store(self, x: &mut Line) {
        x.0 = self.0;
    }
    #[inline(always)]
    fn mul_add(self, b: Self, c: Self) -> Self {
        self * b + c
    }
    #[inline(always)]
    fn neg_mul_add(self, b: Self, c: Self) -> Self {
        c - self * b
    }
    #[inline(always)]
    fn round(self) -> Self {
        self.map(f64::round_ties_even)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        self.map(f64::abs)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        self.map(f64::sqrt)
    }
    #[inline(never)]
    fn call<K: Kernel>(kernel: K) -> K::Output {
        kernel.run::<Self>()
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    // SAFETY of this module: `Cpu::detect` returns `Avx2` and `Avx512` only if the
    // processor has the features, and only `Cpu::run` leads to these types. Loads and
    // stores go through references to `Line`, which is aligned to 64 bytes.

    #[derive(Clone, Copy)]
    pub struct Avx512(__m512d);

    operators! { Avx512,
        Add add |a, b| Self(unsafe { _mm512_add_pd(a.0, b.0) });
        Sub sub |a, b| Self(unsafe { _mm512_sub_pd(a.0, b.0) });
        Mul mul |a, b| Self(unsafe { _mm512_mul_pd(a.0, b.0) });
    }

    impl Simd for Avx512 {
        const WIDE: bool = true;
        #[inline(always)]
        fn splat(x: f64) -> Self {
            Self(unsafe { _mm512_set1_pd(x) })
        }
        #[inline(always)]
        fn load(x: &Line) -> Self {
            Self(unsafe { _mm512_load_pd(x.0.as_ptr()) })
        }
        #[inline(always)]
        fn store(self, x: &mut Line) {
            unsafe { _mm512_store_pd(x.0.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn mul_add(self, b: Self, c: Self) -> Self {
            Self(unsafe { _mm512_fmadd_pd(self.0, b.0, c.0) })
        }
        #[inline(always)]
        fn neg_mul_add(self, b: Self, c: Self) -> Self {
            Self(unsafe { _mm512_fnmadd_pd(self.0, b.0, c.0) })
        }
        #[inline(always)]
        fn round(self) -> Self {
            Self(unsafe { _mm512_roundscale_pd::<8>(self.0) })
        }
        #[inline(always)]
        fn abs(self) -> Self {
            Self(unsafe { _mm512_abs_pd(self.0) })
        }
        #[inline(always)]
        fn sqrt(self) -> Self {
            Self(unsafe { _mm512_sqrt_pd(self.0) })
        }
        fn call<K: Kernel>(kernel: K) -> K::Output {
            #[target_feature(enable = "avx512f,avx2,fma")]
            fn compiled<K: Kernel>(kernel: K) -> K::Output {
                kernel.run::<Avx512>()
            }
            unsafe { compiled(kernel) }
        }
    }

    #[derive(Clone, Copy)]
    pub struct Avx2([__m256d; 2]);

    macro_rules! both {
        (|$i:ident| $body:expr) => {
            Self([
                { let $i = 0; unsafe { $body } },
                { let $i = 1; unsafe { $body } },
            ])
        };
    }

    operators! { Avx2,
        Add add |a, b| both!(|i| _mm256_add_pd(a.0[i], b.0[i]));
        Sub sub |a, b| both!(|i| _mm256_sub_pd(a.0[i], b.0[i]));
        Mul mul |a, b| both!(|i| _mm256_mul_pd(a.0[i], b.0[i]));
    }

    impl Simd for Avx2 {
        const WIDE: bool = false;
        #[inline(always)]
        fn splat(x: f64) -> Self {
            Self([unsafe { _mm256_set1_pd(x) }; 2])
        }
        #[inline(always)]
        fn load(x: &Line) -> Self {
            both!(|i| _mm256_load_pd(x.0.as_ptr().add(4 * i)))
        }
        #[inline(always)]
        fn store(self, x: &mut Line) {
            unsafe {
                _mm256_store_pd(x.0.as_mut_ptr(), self.0[0]);
                _mm256_store_pd(x.0.as_mut_ptr().add(4), self.0[1]);
            }
        }
        #[inline(always)]
        fn mul_add(self, b: Self, c: Self) -> Self {
            both!(|i| _mm256_fmadd_pd(self.0[i], b.0[i], c.0[i]))
        }
        #[inline(always)]
        fn neg_mul_add(self, b: Self, c: Self) -> Self {
            both!(|i| _mm256_fnmadd_pd(self.0[i], b.0[i], c.0[i]))
        }
        #[inline(always)]
        fn round(self) -> Self {
            both!(|i| _mm256_round_pd::<8>(self.0[i]))
        }
        #[inline(always)]
        fn abs(self) -> Self {
            both!(|i| _mm256_andnot_pd(_mm256_set1_pd(-0.0), self.0[i]))
        }
        #[inline(always)]
        fn sqrt(self) -> Self {
            both!(|i| _mm256_sqrt_pd(self.0[i]))
        }
        fn call<K: Kernel>(kernel: K) -> K::Output {
            #[target_feature(enable = "avx2,fma")]
            fn compiled<K: Kernel>(kernel: K) -> K::Output {
                kernel.run::<Avx2>()
            }
            unsafe { compiled(kernel) }
        }
    }
}

/// Cosine and sine, accurate to a few units in the last place of the angle.
#[inline(always)]
#[allow(clippy::excessive_precision)] // coefficients as published
pub fn cos_sin<S: Simd>(x: S) -> (S, S) {
    let s = S::splat;
    // x = turns * pi + 2 h, with |h| <= pi / 4.
    let turns = (x * s(std::f64::consts::FRAC_1_PI)).round();
    let r = turns.neg_mul_add(s(std::f64::consts::PI), x);
    let r = turns.neg_mul_add(s(1.2246467991473532e-16), r);
    let h = r * s(0.5);
    let z = h * h;
    // Coefficients of the sine of Cephes.
    let coefficients = [
        -2.50507477628578072866e-8,
        2.75573136213857245213e-6,
        -1.98412698295895385996e-4,
        8.33333333332211858878e-3,
        -1.66666666666666307295e-1,
    ];
    let mut sin = s(1.58962301576546568060e-10);
    for c in coefficients {
        sin = sin.mul_add(z, s(c));
    }
    let sin = (sin * z).mul_add(h, h);
    let coefficients = [
        2.08757008419747316778e-9,
        -2.75573141792967388112e-7,
        2.48015872888517045348e-5,
        -1.38888888888730564116e-3,
        4.16666666666665929218e-2,
        -0.5,
        1.0,
    ];
    let mut cos = s(-1.13585365213876817300e-11);
    for c in coefficients {
        cos = cos.mul_add(z, s(c));
    }
    // Double angle, and a sign change for every odd number of half turns.
    let half = turns * s(0.5);
    let odd = (half - half.round()).abs(); // 0 or 1/2
    let sign = odd.neg_mul_add(s(4.0), s(1.0));
    let (twice, one) = (sin * s(2.0), s(1.0));
    (sign * twice.neg_mul_add(sin, one), sign * twice * cos)
}

/// `y += a x` for a stack of matrices.
///
/// With `M = 1` there is one matrix `a`, and the vectors of a row of `x` hold its columns.
/// With `M = 8` there are eight independent products, one in each lane. `IA` and `IX`
/// state whether `a` and `x` have imaginary parts; `y` has one if either does.
pub struct Product<const M: usize, const IA: bool, const IX: bool> {
    pub rows: usize,
    pub inner: usize,
    /// Vectors in each row of `x` and `y`.
    pub width: usize,
    /// Doubles between the rows of `a`.
    pub stride: usize,
    pub a: [*const f64; 2],
    pub x: [*const Line; 2],
    pub y: [*mut Line; 2],
}

impl<const M: usize, const IA: bool, const IX: bool> Product<M, IA, IX> {
    /// Checks the sizes. `im` parts that are not used may be empty.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rows: usize, inner: usize, width: usize, stride: usize, a: [&[f64]; 2],
        x: [&[Line]; 2], y: [&mut [Line]; 2],
    ) -> Self {
        assert!(M == 1 || M == LANES);
        assert!(stride >= inner * M);
        let used = |k: usize, flag: bool| k == 0 || flag;
        for k in 0..2 {
            assert!(!used(k, IA) || a[k].len() >= rows * stride);
            assert!(!used(k, IX) || x[k].len() >= inner * width);
            assert!(!used(k, IA || IX) || y[k].len() >= rows * width);
        }
        let [y0, y1] = y;
        Self {
            rows,
            inner,
            width,
            stride,
            a: a.map(<[f64]>::as_ptr),
            x: x.map(<[Line]>::as_ptr),
            y: [y0.as_mut_ptr(), y1.as_mut_ptr()],
        }
    }

    /// Handles `R` rows and `W` vectors of the result.
    ///
    /// # Safety
    /// `row + R <= rows` and `column + W <= width`.
    #[inline(always)]
    unsafe fn tile<S: Simd, const R: usize, const W: usize>(&self, row: usize, column: usize) {
        let mut re = [[S::zero(); W]; R];
        let mut im = re;
        for j in 0..self.inner {
            let at = j * self.width + column;
            for r in 0..R {
                let element = |part: usize| {
                    let x = self.a[part].add((row + r) * self.stride + j * M);
                    if M == 1 { S::splat(*x) } else { S::load(&*x.cast()) }
                };
                let a = element(0);
                for w in 0..W {
                    re[r][w] = a.mul_add(S::load(&*self.x[0].add(at + w)), re[r][w]);
                    if IX {
                        im[r][w] = a.mul_add(S::load(&*self.x[1].add(at + w)), im[r][w]);
                    }
                }
                if IA {
                    let b = element(1);
                    for w in 0..W {
                        im[r][w] = b.mul_add(S::load(&*self.x[0].add(at + w)), im[r][w]);
                        if IX {
                            re[r][w] = b.neg_mul_add(S::load(&*self.x[1].add(at + w)), re[r][w]);
                        }
                    }
                }
            }
        }
        for r in 0..R {
            for w in 0..W {
                let at = (row + r) * self.width + column + w;
                let y = &mut *self.y[0].add(at);
                (S::load(y) + re[r][w]).store(y);
                if IA || IX {
                    let y = &mut *self.y[1].add(at);
                    (S::load(y) + im[r][w]).store(y);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn tiles<S: Simd, const R: usize, const W: usize>(&self) {
        let mut column = 0;
        while column + W <= self.width {
            let mut row = 0;
            while row + R <= self.rows {
                self.tile::<S, R, W>(row, column);
                row += R;
            }
            while row < self.rows {
                self.tile::<S, 1, W>(row, column);
                row += 1;
            }
            column += W;
        }
        while column < self.width {
            let mut row = 0;
            while row + 4 <= self.rows && S::WIDE {
                self.tile::<S, 4, 1>(row, column);
                row += 4;
            }
            while row < self.rows {
                self.tile::<S, 1, 1>(row, column);
                row += 1;
            }
            column += 1;
        }
    }
}

impl<const M: usize, const IA: bool, const IX: bool> Kernel for Product<M, IA, IX> {
    type Output = ();
    #[inline(always)]
    fn run<S: Simd>(self) {
        // Tiles that fill the registers without spilling.
        // SAFETY: the lengths were checked in `new`; matrices with `M = 8` are made of
        // `Line`s, so their elements are aligned.
        unsafe {
            match (S::WIDE, M) {
                (true, 1) => self.tiles::<S, 4, 2>(),
                (true, _) => self.tiles::<S, 2, 4>(),
                (false, 1) => self.tiles::<S, 3, 1>(),
                (false, _) => self.tiles::<S, 1, 2>(),
            }
        }
    }
}
