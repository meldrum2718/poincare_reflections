use std::ops::{Add, Mul, Div, Sub};


use crate::arr::{Scalar, Arr};

type Vec2 = Arr<Scalar<f32>, 2>;

pub trait Sqrt { fn sqrt(self) -> Self; }
impl Sqrt for f32 { fn sqrt(self) -> Self { self.sqrt() } }
impl Sqrt for f64 { fn sqrt(self) -> Self { self.sqrt() } }
impl<S> Sqrt for Scalar<S> where S: Sqrt { fn sqrt(self) -> Self { Scalar(self.0.sqrt()) } }



pub trait NormSq {
    type Output;
    fn norm_sq(self) -> Self::Output;
}


impl<S, const D: usize> NormSq for Arr<Scalar<S>, D>
where S: Copy + Add<Output = S> + Mul<Output = S>,
{
    type Output = Scalar<S>;
    fn norm_sq(self) -> Scalar<S> {
        (self * self).sum()
    }
}



pub trait Norm {
    type Output;
    fn norm(self) -> Self::Output;
}

impl<S, const D: usize> Norm for Arr<Scalar<S>, D>
where Arr<Scalar<S>, D>: NormSq<Output = Scalar<S>>,
      S: Sqrt,
{
    type Output = Scalar<S>;
    fn norm(self) -> Scalar<S> {
        self.norm_sq().sqrt()
    }
}



#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Sphere<S, const D: usize> {
    pub c: Arr<Scalar<S>, D>,
    pub r: Scalar<S>
}

impl<S, const D: usize> Sphere<S, D>
where S: Copy + Add<Output = S> + Mul<Output = S> + Sub<Output = S> + Div<Output = S> + Sqrt
{
    pub fn invert(&self, x: Arr<Scalar<S>, D>) -> Arr<Scalar<S>, D> {
        let x1 = x - self.c;
        self.c + x1 * (self.r * self.r) / x1.norm_sq()
    }

    pub fn proj_to_sphere(&self, x: Arr<Scalar<S>, D>) -> Arr<Scalar<S>, D> {
        let x1 = x - self.c;
        self.c + (self.r * x1 / x1.norm())
    }
}




pub fn poincare_geodesic_sphere_centered_at<S, const D: usize>(c: Arr<Scalar<S>, D>) -> Sphere<S, D>
where S: Copy + Add<Output = S> + Sub<Output = S> + Mul<Output = S> + Div<Output = S> + Sqrt,
{
    let c_norm_sq = c.norm_sq();
    let one = c_norm_sq / c_norm_sq;
    let r = (c_norm_sq - one).sqrt();
    Sphere{ c: c, r: r }
}


/// Return the unique sphere that:
///     . contains x
///     . is orthogonal to the unit sphere
///     . has center c in span(x) (i.e. (0, x, c) are co-linear)
///
/// require 0 < |x| < 1 . in the case |x|=1, the geodesic we want is in fact a plane. this requires
/// specifying an additional normal vector since x=0 does not contain the required directional
/// information. todo clean interface for working with general geodesics.
pub fn poincare_geodesic_sphere_containing<S, const D: usize>(x: Arr<Scalar<S>, D>) -> Sphere<S, D>
where S: Copy + Add<Output = S> + Sub<Output = S> + Mul<Output = S> + Div<Output = S> + Sqrt,
{
    let x_norm_sq = x.norm_sq();
    let one = x_norm_sq / x_norm_sq;
    let two = one + one;

    let x_inv = x / x_norm_sq;
    let c = (x + x_inv) / two;
    let r = (c.norm_sq() - one).sqrt();
    Sphere{ c: c, r: r }
}



#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sum() {
        let x = Arr([Scalar(1.0_f32); 5]);
        assert_eq!(x.sum(), 5.0_f32.into());
        let y = Arr([1.0_f32; 5]);
        assert_eq!(y.sum(), 5.0_f32);
    }

    #[test]
    fn test_norm() {
        let x = Arr([Scalar(1.0); 16]);
        assert_eq!(x.norm(), 4.0.into());
        assert_eq!((x-x).norm(), 0.0.into());
        assert_eq!(Arr([Scalar(3.0_f32), Scalar(4.0_f32)]).norm(), Scalar(5.0_f32));
    }

    #[test]
    fn test_sphere() {
        let c: Arr<Scalar<f32>, 2> = [1.0_f32, 1.0_f32].into();
        let r = (c.norm_sq() - Scalar(1.0_f32)).sqrt();
        let s = Sphere{ c: c, r: r };
        let x1: Arr<Scalar<f32>, 2> = [0.0, 0.0].into();
        assert_eq!((x1 - s.invert(s.invert(x1))).norm(), Scalar(0.0_f32));
    }

    #[test]
    fn test_poincare_geodesic_sphere() {
        let x: Arr<Scalar<f32>, 2> = [0.0_f32, 0.1_f32].into();
        let s = poincare_geodesic_sphere_containing(x);

        let n: Arr<Scalar<f32>, 2> = [0.21_f32, 1.23_f32].into();
        let n = n / n.norm();

        assert!((n.norm() - Scalar(1.0_f32)).0.abs() < 1e-5_f32, "n should have norm 1"); // TODO write ergonimic assert close to zero function ... also at this point i think it might be good to work with ndarray / nalgebra now that ive done a bit of implementing from basics . next project!
        assert!((s.invert(n).norm() - Scalar(1.0_f32)).0.abs() < 1e-5_f32, "s.invert(n) should have norm 1");
    }
}
