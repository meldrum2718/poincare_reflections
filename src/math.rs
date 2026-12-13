use std::ops::{Add, Mul, Div, Sub};


use crate::arr::{Scalar, Arr};

type Vec2 = Arr<Scalar<f32>, 2>;

pub trait Sqrt { fn sqrt(self) -> Self; }
impl Sqrt for f32 { fn sqrt(self) -> Self { self.sqrt() } }
impl Sqrt for f64 { fn sqrt(self) -> Self { self.sqrt() } }
impl<S> Sqrt for Scalar<S> where S: Sqrt { fn sqrt(self) -> Self { Scalar(self.0.sqrt()) } }


trait Norm {
    type Output;
    fn norm(self) -> Self::Output;
}

impl<S, const D: usize> Norm for Arr<Scalar<S>, D>
where S: Copy + Add<Output = S> + Mul<Output = S> + Sqrt,
{
    type Output = Scalar<S>;
    fn norm(self) -> Scalar<S> {
        //self.0[0]
        // (self * self).0.iter().sum().sqrt()
        (self * self).sum().sqrt()
    }
}



// pub struct Sphere<S, const D: usize> {
//     c: Arr<Scalar<S>, D>,
//     r: Scalar<S>
// }
// 
// impl<S, D> Sphere<S, D>




#[cfg(test)]
mod test {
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
    }
}

