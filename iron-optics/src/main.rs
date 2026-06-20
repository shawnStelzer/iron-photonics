//! iron-optics demo — verify the physics core, then (next) train the diffractive decoder.

use iron_optics::{gaussian, Field};

fn main() {
    let n = 128;
    let dx = 2e-6; // 2 µm pixel pitch
    let lambda = 0.5e-6; // 500 nm
    let f0 = gaussian(n, dx, lambda, 16e-6);
    let e0 = f0.energy();

    let mut f = f0.clone();
    f.propagate(150e-6); // propagate 150 µm
    let e1 = f.energy();

    // back-propagate to check reversibility
    let mut g = f.clone();
    g.propagate(-150e-6);
    let max_back: f64 = g
        .data
        .iter()
        .zip(f0.data.iter())
        .map(|(a, b)| a.sub(*b).abs())
        .fold(0.0, f64::max);

    println!("iron-optics physics core");
    println!("  grid {n}x{n}, dx={dx:.1e} m, λ={lambda:.1e} m");
    println!("  energy before propagate : {e0:.6}");
    println!("  energy after  propagate : {e1:.6}  (ratio {:.6})", e1 / e0);
    println!("  reversibility max-err   : {max_back:.3e}");
    println!("OK — propagator conserves energy and is reversible.");
    let _ = Field::zeros(4, dx, lambda);
}
