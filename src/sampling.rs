/// Some code for generating random samples.


use rand::prelude::*;
use rand_distr::{Distribution, StandardUniform, Normal};


use crate::arr::{Scalar, Arr};
use crate::vector_geometry::{Norm};

// TODO run some speed tests on rust array manipulation, how to best batch things

 
/// Uniform sample from [0, 1]^D
pub fn std_uniform_vec<const D: usize>() -> Arr<Scalar<f32>, D> {
    let mut thread_rng = rand::rng();
    Arr::from_fn(|_| {
        Scalar(thread_rng.sample(StandardUniform))
    } )
}


/// Sample from the standard normal distribution in R^D
pub fn std_normal_vec<const D: usize>() -> Arr<Scalar<f32>, D> {
    let mut thread_rng = rand::rng();
    let normal = Normal::new(0.0_f64, 1.0_f64).expect("get a sample from N(0, 1)");
    Arr::from_fn(|_| Scalar(normal.sample(&mut thread_rng) as f32))
}


/// Sample a batch of B iid D dim standard normal multivariate gaussians
pub fn iid_mv_std_normal<const D: usize, const B: usize>() -> Arr<Arr<Scalar<f32>, D>, B> {
    Arr::from_fn(|_| std_normal_vec::<D>())
}


/// Sample a batch of B iid uniform samples on the D-1 sphere {z in R^d : |z| = 1}
pub fn iid_uniform_sphere<const D: usize, const B: usize>() -> Arr<Arr<Scalar<f32>, D>, B> {
    let x: Arr<Arr<Scalar<f32>, D>, B> = iid_mv_std_normal();
    Arr::from_fn(|i| x[i] / x[i].norm())
}



/// Sample a batch of B iid uniform samples on the D ball {z in R^d : |z| <= 1}
pub fn iid_uniform_ball<const D: usize, const B: usize>() -> Arr<Arr<Scalar<f32>, D>, B> {
    let x = iid_uniform_sphere::<D, B>();
    let d_inv: f32 = 1.0 / D as f32;
    let mut thread_rng = rand::rng();
    Arr::from_fn(|i| {
        let r_i = Scalar(thread_rng.sample::<f32, StandardUniform>(StandardUniform).powf(d_inv));
        r_i * x[i]
    })
}


#[cfg(test)]
mod tests {
    use super::*;

    const D: usize = 24;
    const B: usize = 1e3 as usize;


    #[test]
    fn run_samplers() {
        std_uniform_vec::<D>();
        std_normal_vec::<D>();
        iid_mv_std_normal::<D, B>();
        iid_uniform_sphere::<D, B>();
        iid_uniform_ball::<D, B>();
    }
}
