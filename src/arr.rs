///
/// Generic Scalar and Arr types, which allow for arithmetic between:
///   - Scalar<S> OP Scalar<S>                if S OP S is defined
///
///   - Scalar<S> OP Arr<R, D>                if Scalar<S> OP R         is defined
///   - Arr<R, D> OP Scalar<S>                if R         OP Scalar<S> is defined
///
///   - Arr<Scalar<S>, D0> OP Arr<R, D>       if Arr<Scalar<S>, D0> OP R                  is defined
///   - Arr<R, D>      OP Arr<Scalar<S>, D0>  if R                  OP Arr<Scalar<S>, D0> is defined
///
///
/// Arr<R, D> is a tuple struct that wraps the builtin array type [R; D]
///
/// This enables stack based nd arrays and arithmetic, albeit with a bit of syntax restriction /
/// messiness which might come from rust or more likely comes from my lack of experience with the
/// language. At very least, a nice way to learn about how to work with generics and traits in
/// rust.
///
/// TODO For performance, compare with nalgebra and ndarray and numpy and other libraries and other
/// implementations -- im curious how it all stacks up . For now this provides a simple way for me
/// to write some code for moving vectors around.
///
///
/// TODO: - consider implementing ops using references . might be nicer for memory usage (?)
///
/// TODO learn about rust slice syntax / functionality . 
///
/// TODO compare performance of this impl with ndarray, and with numpy for good measure
///
///
/// questions :
///   - can this stack based approach be used on the heap ?
///   - are there downsides to putting shapes into generic params
///     (eg: does this approach cleanly extend to other 'ndarray' operations such as einsum,
///     index permutation, advanced indexing, reshaping, etc..)
///



use std::{
        ops::{
            Index, Neg,
            Add, Mul, Div, Sub,
        },
};



/// ----------------------------------------------------------------------------
/// A Scalar<S> : an element of S
/// ----------------------------------------------------------------------------
#[derive(Debug, Copy, Clone, PartialEq, PartialOrd)]
pub struct Scalar<S>( pub S );

/// Convert S -> Scalar<S>
/// note : cant implement From in the other direction due to orphan rules
impl<S> From<S> for Scalar<S>
where
    S: Copy,
{
    fn from(s: S) -> Scalar<S> {
        Scalar(s)
    }
}
// -----------------------------------------------------------------------------




/// ----------------------------------------------------------------------------
/// An Arr<R, D> : an element of R^D
/// ----------------------------------------------------------------------------
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Arr<R, const D: usize>(pub [R; D]);

/// Index into Arr
impl<R, const D: usize> Index<usize> for Arr<R, D> {
    type Output = R;

    fn index(&self, idx: usize) -> &Self::Output {
        &self.0[idx]
    }
}

/// Build an Arr from a function f: usize -> R
///
/// i.e. return Arr([f(0), f(1), ..., f(D)])
impl<R, const D: usize> Arr<R, D>
where
    R: Copy,
{
    pub fn from_fn<F>(mut f: F) -> Self
    where
        F: FnMut(usize) -> R,
    {
        Arr(std::array::from_fn(|i| f(i)))
    }
}

/// Convert [T; D] -> Arr<R, D>
impl<T, R, const D: usize> From<[T; D]> for Arr<R, D>
where
    T: Copy,
    R: Copy,
    R: From<T>,
{
    fn from(a: [T; D]) -> Arr<R, D> {
        Arr::from_fn(|i| a[i].into())
    }
}

/// Convert Arr<R, D> -> [T; D]
impl<T, R, const D: usize> From<Arr<R, D>> for [T; D]
where
    T: Copy,
    R: Copy,
    T: From<R>,
{
    fn from(a: Arr<R, D>) -> [T; D] {
        std::array::from_fn(|i| a[i].into())
    }
}


/// Sum along the first axis
/// if x in R^D with x = [x1, ..., xd]
/// then x.sum() = x1 + ... + xd
impl<R, const D: usize> Arr<R, D>
where R: Copy + Add<R, Output=R>
{
    pub fn sum(self) -> R {
        let mut acc: R = self.0[0];
        for i in 1..D { acc = acc + self.0[i]; };
        acc
    }
}
// -----------------------------------------------------------------------------



/// ----------------------------------------------------------------------------
/// Neg: Scalar<S> -> Scalar<S>
/// ----------------------------------------------------------------------------
impl<S> Neg for Scalar<S>
where
    S: Copy,
    S: Neg<Output = S>,
{
    type Output = Self;
    fn neg(self) -> Self::Output {
        Scalar(-self.0)
    }
}
// -----------------------------------------------------------------------------

/// ----------------------------------------------------------------------------
/// Neg: Arr<R, D> -> Arr<R, D>
/// ----------------------------------------------------------------------------
impl<R, const D: usize> Neg for Arr<R, D>
where
    R: Copy,
    R: Neg<Output = R>,
{
    type Output = Self;
    fn neg(self) -> Self::Output {
        Arr::from_fn(|i| -self[i])
    }
}
// -----------------------------------------------------------------------------


macro_rules! impl_scalarr_ops {
    ($trait:ident, $method:ident, $op:tt) => {

        /// ----------------------------------------------------------------------------
        /// +, -, *, /: (Scalar<S>  x  Scalar<S>) -> Scalar<S>
        /// ----------------------------------------------------------------------------
        impl<S> $trait<Scalar<S>> for Scalar<S>
        where
            S: Copy,
            S: $trait<S, Output = S>,
        {
            type Output = Scalar<S>;
            fn $method(self, rhs: Scalar<S>) -> Self::Output {
                Scalar(self.0 $op rhs.0)
            }
        }
        // -----------------------------------------------------------------------------

        /// ----------------------------------------------------------------------------
        /// +, -, *, /: (Arr<R, D>  x  Arr<R, D>) -> Arr<R, D>
        /// ----------------------------------------------------------------------------
        impl<R, const D: usize> $trait<Arr<R, D>> for Arr<R, D>
        where
            R: $trait<R, Output = R> + Copy,
        {
            type Output = Arr<R, D>;

            fn $method(self, rhs: Arr<R, D>) -> Self::Output {
                Arr::from_fn(|i| self[i] $op rhs[i])
            }
        }
        // -----------------------------------------------------------------------------

        /// ----------------------------------------------------------------------------
        /// +, -, *, /: (Scalar<S>  x  Arr<R, D> -> Arr<R, D>
        /// ----------------------------------------------------------------------------
        impl<R, S, const D: usize> $trait<Arr<R, D>> for Scalar<S>
        where
            R: Copy,
            S: Copy,
            R:         $trait<Scalar<S>, Output = R>,
            Scalar<S>: $trait<R,         Output = R>,
        {
            type Output = Arr<R, D>;

            fn $method(self, rhs: Arr<R, D>) -> Self::Output {
                Arr::<R, D>::from_fn(|i| self $op rhs[i])
            }
        }

        /// ----------------------------------------------------------------------------
        /// +, -, *, /: (Arr<R, D>  x  Scalar<S>) -> Arr<R, D>
        /// ----------------------------------------------------------------------------
        impl<R, S, const D: usize> $trait<Scalar<S>> for Arr<R, D>
        where
            R: Copy,
            S: Copy,
            R:         $trait<Scalar<S>, Output = R>,
            Scalar<S>: $trait<R,         Output = R>,
        {
            type Output = Arr<R, D>;

            fn $method(self, rhs: Scalar<S>) -> Self::Output {
                Arr::<R, D>::from_fn(|i| self[i] $op rhs)
            }
        }
        // -----------------------------------------------------------------------------

        /// ----------------------------------------------------------------------------
        /// +, -, *, /: (Arr<Scalar<S>, D0>  x  Arr<R, D>) -> Arr<R, D>
        /// ----------------------------------------------------------------------------
        impl<R, S, const D0: usize, const D: usize> $trait<Arr<R, D>> for Arr<Scalar<S>, D0>
        where
            R: Copy,
            S: Copy,
            R:                  $trait<Arr<Scalar<S>, D0>, Output = R>,
            Arr<Scalar<S>, D0>: $trait<R,                  Output = R>,
        {
            type Output = Arr<R, D>;

            fn $method(self, rhs: Arr<R, D>) -> Self::Output {
                Arr::<R, D>::from_fn(|i| self $op rhs[i])
            }
        }

        /// ----------------------------------------------------------------------------
        /// +, -, *, /: (Arr<R, D>  x  Arr<Scalar<S>, D0>) -> Arr<R, D>
        /// ----------------------------------------------------------------------------
        impl<R, S, const D0: usize, const D: usize> $trait<Arr<Scalar<S>, D0>> for Arr<R, D>
        where
            R: Copy,
            S: Copy,
            R:                  $trait<Arr<Scalar<S>, D0>, Output = R>,
            Arr<Scalar<S>, D0>: $trait<R,                  Output = R>,
        {
            type Output = Arr<R, D>;

            fn $method(self, rhs: Arr<Scalar<S>, D0>) -> Self::Output {
                Arr::<R, D>::from_fn(|i| self[i] $op rhs)
            }
        }
        // -----------------------------------------------------------------------------
    };
}


impl_scalarr_ops!(Add, add, +);
impl_scalarr_ops!(Sub, sub, -);
impl_scalarr_ops!(Mul, mul, *);
impl_scalarr_ops!(Div, div, /);


// -------------------------------------------------------
// ------------------- unit tests ------------------------
// -------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn test_scalar() {
        let x: Scalar::<i8> = Into::<Scalar::<i8>>::into(Into::<Scalar::<i8>>::into(2));
        let y = Scalar::<i8>(4);
        let z = x + y;
        assert_eq!(z.0, 6);
        assert_eq!(z, 6.into());
        assert_eq!(z, Scalar(6));
        assert_ne!(z, Scalar(7));

        assert_eq!(Scalar(0), 0.into());
        // assert_eq!(0.into(), Scalar(0)); // error[E0283]: type annotation needed
        assert_eq!(Into::<Scalar<u32>>::into(0), Scalar(0));

    }

    #[test]
    fn test_arr() {
        let zero = Arr([0, 0, 0]);
        let x = Arr([1, 2, 3]);
        let y = x.clone() + zero;
        let z: Arr::<i32, 3> = Arr::from_fn(|i| 1 + i as i32); // test from_fn
        assert_eq!(x, y);
        assert_eq!(x, z);

        let x2 = Arr([x, x]);
        assert_eq!(x, x2[0]); // test indexing

        // test casting builtin array to Arr and nested Arr<Arr< ...
        let _: Arr<f32, 3> = [1.0_f32, 2.0_f32, 3.0_f32].into();
        let _: Arr<Scalar<f32>, 3> = [1.0_f32, 2.0_f32, 3.0_f32].into();
        let _: Arr<Arr<Scalar<f32>, 3>, 1> = [[1.0_f32, 2.0_f32, 3.0_f32]].into();
        let x: Arr<Arr<Arr<Scalar<f32>, 3>, 1>, 1> = [[[1.0_f32, 2.0_f32, 3.0_f32]]].into();

        let _: [[[Scalar<f32>; 3]; 1]; 1] = x.into();
        // let _: [[[f32; 3]; 1]; 1] = x.into(); // this errors due to implementation details --
                                                 // rust compiler complains about orphan rules if
                                                 // try to `impl From<Scalar<S>> for S`, and
                                                 // without that it cant generate the required
                                                 // code. could hardcode it for selected scalars,
                                                 // but prefer for now to keep impl generic and
                                                 // state any specific casts needed explicitly on a
                                                 // case by case basis.
    }


    #[test]
    fn test_negation() {
        let a = Scalar(5.0_f32);
        let x = Arr([a; 24]);
        let x2 = Arr([x, x]);
        let x4 = Arr([x2, x2]);

        assert_eq!(a + -a, 0.0.into());
        assert_eq!(x + -x, [0.0; 24].into());
        assert_eq!(x4, -(-x4)); // check negation is an involution - and that it works on nested Arr
    }


    #[test]
    fn test_arr_rd_x_arr_rd_addition() {
        let x: Arr<Scalar<u32>, 3> = [3, 3, 3].into();
        let x2 = Arr([x, x]);
        let x4 = Arr([x2, x2]);

        let y: Arr<Scalar<u32>, 3> = [6, 6, 6].into();
        let y2 = Arr([y, y]);
        let y4 = Arr([y2, y2]);

        assert_eq!(x + x, y);
        assert_eq!(x2 + x2, y2);
        assert_eq!(x4 + x4, y4);

        assert_eq!(x + x + x, x + y);
    }

    #[test]
    fn test_scalar_x_arr_rd_addition() {
        let a = Scalar::<u32>(3);
        let one = Scalar::<u32>(1);

        let x: Arr<Scalar<u32>, 3> = [3, 3, 3].into();
        let x2 = Arr([x, x]);
        let x4 = Arr([x2, x2]);

        let y: Arr<Scalar<u32>, 3> = [6, 6, 6].into();


        assert_eq!(a + x, y); // Scalar + Arr<Scalar>
        assert_eq!(x + a, y); // Arr<Scalar> + Scalar

        // test Scalar + Arr<R, D> and Arr<R, D> + scalar
        assert_eq!(one + x, x + one);
        assert_eq!(one + x2, x2 + one);
        assert_eq!(one + x4, x4 + one);
    }

    #[test]
    fn test_arr_scalar_x_arr_rd_addition() {
        let x: Arr<Scalar<u32>, 3> = [3, 3, 3].into();
        let x2 = Arr([x, x]);
        let x4 = Arr([x2, x2]);

        // test Arr<Scalar> + Arr<R, D> and Arr<R, D> + Arr<Scalar>
        assert_eq!(x + x, x + x);
        assert_eq!(x + x2, x2 + x);
        assert_eq!(x + x4, x4 + x);
    }

    #[test]
    fn test_scalarr_arithmetic() {
        let zero: Scalar<f32> = 0.0_f32.into();
        let two: Scalar<f32> = 2.0_f32.into();
        let half: Scalar<f32> = 0.5_f32.into();
        let five: Scalar<f32> = 5.0_f32.into();
        let z_24: Arr<Scalar<f32>, 24> = [zero; 24].into();

        let x: Arr<Scalar<f32>, 24> = [five; 24].into();

        assert_eq!(x - x, z_24);
        assert_eq!(x + x, two * x);
        assert_eq!(x, two * x * half);
        assert_eq!(x, two * half * x);
        assert_eq!(Scalar::<f32>(1.0_f32) / x, [0.2_f32; 24].into());
    }
}
