//! The pair space of the optics (the dielectric function, the Bethe-Salpeter operator and the
//! real-time run) in the scalar of the crystal's precision. A float64 crystal is the arithmetic it
//! always was: each test prints the bits of its results, so a change of the code that must not
//! move them shows the same line before and after. A float32 crystal runs the pair space in float32
//! and follows the float64 calculation of the same cell with the measured differences printed.
//! Needs `MANDACARU_PAW_PATH`.
use crate::berry_support::*;
use mandacaru_math::{Context, C64};
use mandacaru_models::realtime::Kernel as RtKernel;
use mandacaru_periodic::{
    bloch_mesh::MeshIndex,
    optics::bse,
    optics::dielectric::{dielectric, Dielectric, Kernel, Request},
    optics::realtime::{propagate, Request as RtRequest},
};

/// A running hash of the bits of a sequence of numbers.
#[derive(Default)]
struct Bits(u64);

impl Bits {
    fn real(&mut self, x: f64) {
        self.0 = self.0.rotate_left(7) ^ x.to_bits();
    }
    fn complex(&mut self, z: C64) {
        self.real(z.re);
        self.0 = self.0.rotate_left(31) ^ z.im.to_bits();
    }
    fn tensor(&mut self, t: &[[C64; 3]; 3]) {
        t.iter().flatten().for_each(|z| self.complex(*z));
    }
    fn dielectric(&mut self, d: &Dielectric) {
        d.tensor.iter().for_each(|t| self.tensor(t));
        d.static_tensor.iter().flatten().for_each(|x| self.real(*x));
        d.sum_rule.iter().flatten().for_each(|x| self.real(*x));
        d.plasma_frequency
            .iter()
            .flatten()
            .for_each(|x| self.real(*x));
        for x in [d.onset, d.residual, d.volume, d.electrons] {
            self.real(x);
        }
    }
}

fn request(kernel: Kernel) -> Request {
    let mut request = Request::new(vec![0.0, 0.15, 0.3], 0.05, kernel);
    request.cutoff = 1.5;
    request
}

#[test]
fn float64_dielectric_bits_of_every_kernel_on_lih() {
    let solved = lih_solved();
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    for kernel in [
        Kernel::Independent,
        Kernel::Hartree,
        Kernel::Adiabatic,
        Kernel::LongRange,
    ] {
        let d = dielectric(&sampler, &mesh, &request(kernel)).unwrap();
        let mut bits = Bits::default();
        bits.dielectric(&d);
        eprintln!(
            "bits LiH dielectric {}: {:016x} ({} k, {} operations, {} transitions, {} vectors)",
            kernel.name(),
            bits.0,
            d.kpoints,
            d.operations,
            d.transitions,
            d.vectors
        );
    }
}

#[test]
fn float64_dielectric_bits_on_silicon_over_the_stars() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, solved) = silicon_scf(
        &ctx,
        [2, 2, 2],
        true,
        "lda",
        None,
        ScfTolerance {
            energy: 1e-11,
            density: 1e-9,
        },
    );
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 2, 2], [0.; 3]).unwrap();
    for (kernel, reduce) in [(Kernel::Independent, true), (Kernel::Independent, false)] {
        let mut request = request(kernel);
        request.reduce = reduce;
        request.window = Some((4, 4));
        let d = dielectric(&sampler, &mesh, &request).unwrap();
        let mut bits = Bits::default();
        bits.dielectric(&d);
        eprintln!(
            "bits Si dielectric {} reduce={reduce}: {:016x} ({} k of {}, {} operations, whole because {:?})",
            kernel.name(),
            bits.0,
            d.kpoints,
            d.mesh.iter().product::<usize>(),
            d.operations,
            d.whole_because
        );
    }
}

#[test]
fn float64_bse_bits_on_lih() {
    let solved = lih_solved();
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    let mut request = bse::Request::new(Kernel::Bse, bse::Spin::Singlet);
    request.cutoff = 1.5;
    request.scissor = 0.25;
    request.coupling = true;
    let op = bse::operator(&sampler, &mesh, &request).unwrap();
    let mut bits = Bits::default();
    op.hamiltonian.iter().for_each(|z| bits.complex(*z));
    op.energies.iter().for_each(|x| bits.real(*x));
    op.dipoles.iter().flatten().for_each(|z| bits.complex(*z));
    for x in [op.hermiticity, op.head, op.onset, op.scale] {
        bits.real(x);
    }
    eprintln!("bits LiH BSE operator: {:016x}", bits.0);
    let lowest = op.lowest(2, 1e-8, 200).unwrap();
    let mut bits = Bits::default();
    lowest.energies.iter().for_each(|x| bits.real(*x));
    lowest.vectors.iter().for_each(|z| bits.complex(*z));
    eprintln!(
        "bits LiH BSE exciton energies: {:016x} (E0 = {:.10})",
        bits.0, lowest.energies[0]
    );
    let dense = op.dense().unwrap();
    let mut bits = Bits::default();
    dense.energies.iter().for_each(|x| bits.real(*x));
    eprintln!("bits LiH BSE dense energies: {:016x}", bits.0);
    let coupled = op.coupled().unwrap();
    let mut bits = Bits::default();
    coupled.energies.iter().for_each(|x| bits.real(*x));
    coupled
        .antiresonant
        .iter()
        .flat_map(|y| y.iter())
        .for_each(|z| bits.complex(*z));
    eprintln!("bits LiH BSE coupled energies: {:016x}", bits.0);
    let mut bits = Bits::default();
    for w in [0., 0.1, 0.25] {
        bits.tensor(&op.tensor(&dense, C64::new(w, 0.05)));
    }
    eprintln!("bits LiH BSE tensor: {:016x}", bits.0);
    let mut optical = request_as_optical();
    optical.kernel = Kernel::Bse;
    let d = dielectric(&sampler, &mesh, &optical).unwrap();
    let mut bits = Bits::default();
    bits.dielectric(&d);
    eprintln!("bits LiH BSE dielectric: {:016x}", bits.0);
}

fn request_as_optical() -> Request {
    request(Kernel::Bse)
}

#[test]
fn float64_realtime_bits_on_lih() {
    let solved = lih_solved();
    let sampler = solved.sampler();
    for kernel in [
        RtKernel::Adiabatic,
        RtKernel::Independent,
        RtKernel::Hartree,
    ] {
        let mut request = RtRequest::new([1., 0., 0.], 0.01, 0.2, 4);
        request.kernel = kernel;
        let run = propagate(&sampler, &request).unwrap();
        let mut bits = Bits::default();
        run.current
            .iter()
            .flatten()
            .chain(&run.along)
            .chain(&run.corrected)
            .chain(&run.energy)
            .for_each(|x| bits.real(*x));
        for x in [
            run.ground_energy,
            run.kick_energy,
            run.band_sum,
            run.diamagnetic,
        ] {
            bits.real(x);
        }
        eprintln!(
            "bits LiH real time {kernel:?}: {:016x} ({} builds)",
            bits.0, run.builds
        );
    }
}
