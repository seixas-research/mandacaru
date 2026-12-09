//! TEMPORARY bridge between the float32 molecule and the routes that are not generic in the
//! scalar yet.
//!
//! It lets a float32 calculation run its SCF in float32
//! (`MolecularIntegrals::<f32>::mean_field`) while the consumers of a converged state
//! (the model, the forces, the excitations, the real-time propagation, DFT+U, spinor
//! Kohn-Sham, the local correlation) still take the float64-typed [`MolecularIntegrals`] and
//! [`MeanField`]: [`MolecularIntegrals::widened`] is the float32 integrals as the float64-typed
//! object (the same orbital stacks, shared; the one-body matrices and the frame widened
//! exactly, so both objects live in one Lowdin frame; the Coulomb factors taken over from the
//! float32 object when nothing else holds them) and [`MeanField::widened`] is the state in it.
//! The bridge is deleted when the last consumer is generic in the scalar.
use super::*;

impl MolecularIntegrals<f32> {
    /// TEMPORARY: these integrals as the float64-typed object the consumers take.
    pub fn widened(self: &Arc<Self>) -> Result<MolecularIntegrals<f64>> {
        self.widened_with(Some(self.clone()))
    }

    /// The Coulomb factors of these integrals, taken out of the cache for the float64-typed
    /// object that was widened from them; `None` when another holder still shares them (a state
    /// still running on them). The float64-typed object then factors on its own, which is correct
    /// and costs a second factorization only: the factors are a function of the stored orthonormal
    /// stack, shared by both objects, and of the pivots, so both factor the same matrix. The
    /// factors are moved, not shared, because a float64-typed `Eri` owns its rows; the bridge goes
    /// when the consumers take the float32 ones.
    fn take_eri_float64(&self) -> Result<Option<Arc<Eri<f64>>>> {
        let factors = self.grid_eri()?;
        let mut cache = self.eri.lock().unwrap_or_else(|e| e.into_inner());
        *cache = None;
        drop(cache);
        match Arc::try_unwrap(factors) {
            Ok(owned) => Ok(Some(Arc::new(owned.into_float64()?))),
            Err(shared) => {
                *self.eri.lock().unwrap_or_else(|e| e.into_inner()) = Some(shared);
                Ok(None)
            }
        }
    }
}

impl MolecularIntegrals<f64> {
    /// The Coulomb factors of the float32 integrals this object was widened from, if it has
    /// them and they are not shared ([`MolecularIntegrals::widened`]).
    pub(super) fn eri_from_seed(&self) -> Result<Option<Arc<Eri<f64>>>> {
        let seed = self.seed.lock().unwrap_or_else(|e| e.into_inner()).clone();
        match seed {
            Some(narrow) => narrow.take_eri_float64(),
            None => Ok(None),
        }
    }
}
