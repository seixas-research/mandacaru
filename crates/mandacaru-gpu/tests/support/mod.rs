//! Shared helpers of the device tests: a seeded generator, so that every run draws the same data.
use mandacaru_gpu::Device;

/// The system device, or `None` (the test then has nothing to check on this machine).
pub fn device() -> Option<&'static Device> {
    Device::system()
}

/// A xorshift generator of numbers in `[-1, 1)`.
pub struct Draw(u64);

impl Draw {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / (1u64 << 23) as f32 - 1.
    }
    #[allow(dead_code)] // each test file uses its own subset of this module
    pub fn vector(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }
}
