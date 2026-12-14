//! Three-dimensional complex transforms and the fused Poisson solve on the device, by MPSGraph.
//!
//! Data is a row-major float32 complex array of `shape` (the first axis slowest), the layout the
//! host transform uses. A forward transform is unscaled; an inverse one carries the factor `1/N`.
use super::{Buf, Device};
use crate::{Error, Result, Source, Target};
use num_complex::Complex32;
use objc2::rc::Retained;
use objc2::AllocAnyThread;
use objc2_foundation::{NSArray, NSDictionary, NSNumber};
use objc2_metal::MTLBuffer;
use objc2_metal_performance_shaders::MPSDataType;
use objc2_metal_performance_shaders_graph::{
    MPSGraph, MPSGraphFFTDescriptor, MPSGraphFFTScalingMode, MPSGraphTensor, MPSGraphTensorData,
};
use std::sync::Arc;

/// The graphs of one transform shape: forward, inverse and the fused solve
/// `ifft(fft(x) * kernel)` over one input placeholder.
pub struct Fft3Plan {
    shape: [usize; 3],
    graph: Retained<MPSGraph>,
    input: Retained<MPSGraphTensor>,
    kernel: Retained<MPSGraphTensor>,
    forward: Retained<MPSGraphTensor>,
    inverse: Retained<MPSGraphTensor>,
    solve: Retained<MPSGraphTensor>,
}

// SAFETY: a plan is a set of immutable graph nodes; every run of it happens under the device's
// `gate`, so no two threads use the graph at once.
unsafe impl Send for Fft3Plan {}
unsafe impl Sync for Fft3Plan {}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Which {
    Forward,
    Inverse,
    Solve,
}

fn numbers(values: &[usize]) -> Retained<NSArray<NSNumber>> {
    let numbers: Vec<Retained<NSNumber>> = values
        .iter()
        .map(|&v| NSNumber::numberWithInteger(v as isize))
        .collect();
    NSArray::from_retained_slice(&numbers)
}

impl Fft3Plan {
    /// The transform's shape.
    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }
    /// Complex numbers per array.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    /// Whether the plan has no points (never: a plan has positive extents).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn fft_node(
    graph: &MPSGraph,
    tensor: &MPSGraphTensor,
    axes: &NSArray<NSNumber>,
    inverse: bool,
) -> Result<Retained<MPSGraphTensor>> {
    // SAFETY: a descriptor and a graph node over live objects; the descriptor is copied by the
    // graph when the node is made.
    unsafe {
        let descriptor = MPSGraphFFTDescriptor::descriptor()
            .ok_or_else(|| Error("MPSGraph refused an FFT descriptor".into()))?;
        descriptor.setInverse(inverse);
        descriptor.setScalingMode(if inverse {
            MPSGraphFFTScalingMode::Size
        } else {
            MPSGraphFFTScalingMode::None
        });
        Ok(graph.fastFourierTransformWithTensor_axes_descriptor_name(
            tensor,
            axes,
            &descriptor,
            None,
        ))
    }
}

impl Device {
    /// The plan of a transform of `shape` (first axis slowest), made once per process and shape.
    ///
    /// The plan is proved on a trial transform of zeros. A shape the device cannot transform is
    /// `Ok(None)`, decided here once and remembered: the caller runs that shape on the host's
    /// float32 transform, so which route a shape takes depends on the shape alone.
    pub fn fft3_plan(&self, shape: [usize; 3]) -> Result<Option<Arc<Fft3Plan>>> {
        if shape.contains(&0) {
            return Err(Error("FFT extents must be positive".into()));
        }
        let plans = self
            .plans
            .lock()
            .map_err(|_| Error("the plan cache was poisoned".into()))?;
        if let Some(plan) = plans.get(&shape) {
            return Ok(plan.clone());
        }
        let points = shape
            .iter()
            .try_fold(1usize, |p, &n| p.checked_mul(n))
            .filter(|p| p.checked_mul(8).is_some())
            .ok_or_else(|| Error("the transform is too large".into()))?;
        let dims = numbers(&shape);
        let axes = numbers(&[0, 1, 2]);
        // SAFETY: placeholders and nodes of a graph this function owns; the shape and axes arrays
        // are live for each call, and the data type is the complex float32 the buffers hold.
        let plan = unsafe {
            let graph = MPSGraph::new();
            let input = graph.placeholderWithShape_dataType_name(
                Some(&dims),
                MPSDataType::ComplexFloat32,
                None,
            );
            let kernel = graph.placeholderWithShape_dataType_name(
                Some(&dims),
                MPSDataType::ComplexFloat32,
                None,
            );
            let forward = fft_node(&graph, &input, &axes, false)?;
            let inverse = fft_node(&graph, &input, &axes, true)?;
            let product =
                graph.multiplicationWithPrimaryTensor_secondaryTensor_name(&forward, &kernel, None);
            let solve = fft_node(&graph, &product, &axes, true)?;
            Fft3Plan {
                shape,
                graph,
                input,
                kernel,
                forward,
                inverse,
                solve,
            }
        };
        drop(plans);
        let mut trial = vec![Complex32::new(0., 0.); points];
        let proved = self
            .run_plan(&plan, Which::Forward, &mut Target::Host(&mut trial), None)
            .is_ok();
        let plan = proved.then(|| Arc::new(plan));
        self.plans
            .lock()
            .map_err(|_| Error("the plan cache was poisoned".into()))?
            .insert(shape, plan.clone());
        Ok(plan)
    }

    /// The transform of `data` in place (`inverse` carries the factor `1/N`).
    pub fn fft3(
        &self,
        plan: &Fft3Plan,
        mut data: Target<'_, Complex32>,
        inverse: bool,
    ) -> Result<()> {
        let which = if inverse {
            Which::Inverse
        } else {
            Which::Forward
        };
        self.run_plan(plan, which, &mut data, None)
    }

    /// The fused solve `data <- ifft(fft(data) * kernel)` in place; `kernel` is the whole
    /// multiplier (every scale factor included).
    pub fn poisson(
        &self,
        plan: &Fft3Plan,
        mut data: Target<'_, Complex32>,
        kernel: Source<'_, Complex32>,
    ) -> Result<()> {
        self.run_plan(plan, Which::Solve, &mut data, Some(&kernel))
    }

    /// One run of a plan, inside an autorelease pool: MPSGraph and Metal hand back objects the
    /// run's thread would otherwise release only when it exits (a Rust thread has no pool), which
    /// kept every transform's input and output buffers alive and grew the process by the size of
    /// each (measured: 0.9 GB over 449 transforms of 2 MiB).
    fn run_plan(
        &self,
        plan: &Fft3Plan,
        which: Which,
        data: &mut Target<'_, Complex32>,
        kernel: Option<&Source<'_, Complex32>>,
    ) -> Result<()> {
        objc2::rc::autoreleasepool(|_| self.run_plan_in_pool(plan, which, data, kernel))
    }

    fn run_plan_in_pool(
        &self,
        plan: &Fft3Plan,
        which: Which,
        data: &mut Target<'_, Complex32>,
        kernel: Option<&Source<'_, Complex32>>,
    ) -> Result<()> {
        let bytes = plan.len() * 8;
        if data.as_slice().len() != plan.len() {
            return Err(Error("FFT data does not match its plan".into()));
        }
        if let Some(kernel) = kernel {
            if kernel.as_slice().len() != plan.len() {
                return Err(Error("the kernel does not match its plan".into()));
            }
        }
        let (input, _) = self.bind_target(data, bytes, true)?;
        let output = self.empty(bytes)?;
        let kernel_buffer = match kernel {
            Some(kernel) => Some(self.bind_source(kernel, bytes)?),
            None => None,
        };
        let dims = numbers(&plan.shape);
        let tensor_data = |buffer: &Buf| -> Retained<MPSGraphTensorData> {
            // SAFETY: the buffer is live for the run and holds `plan.len()` complex float32
            // numbers (at least `bytes` bytes), the extent of `dims`.
            unsafe {
                MPSGraphTensorData::initWithMTLBuffer_shape_dataType(
                    MPSGraphTensorData::alloc(),
                    buffer,
                    &dims,
                    MPSDataType::ComplexFloat32,
                )
            }
        };
        let input_data = tensor_data(&input);
        let output_data = tensor_data(&output);
        let kernel_data = kernel_buffer.as_ref().map(tensor_data);
        let target = match which {
            Which::Forward => &plan.forward,
            Which::Inverse => &plan.inverse,
            Which::Solve => &plan.solve,
        };
        let feeds = match &kernel_data {
            Some(kernel_data) => NSDictionary::from_retained_objects(
                &[&*plan.input, &*plan.kernel],
                &[input_data.clone(), kernel_data.clone()],
            ),
            None => NSDictionary::from_retained_objects(
                &[&*plan.input],
                std::slice::from_ref(&input_data),
            ),
        };
        let results =
            NSDictionary::from_retained_objects(&[&**target], std::slice::from_ref(&output_data));
        let operations: Retained<NSArray<_>> =
            // SAFETY: the node belongs to the plan's live graph.
            NSArray::from_retained_slice(&[unsafe { target.operation() }]);
        let _turn = self
            .gate
            .lock()
            .map_err(|_| Error("the device lock was poisoned".into()))?;
        // SAFETY: the graph runs synchronously on the device's queue over buffers that stay alive
        // until it returns; the feeds name the plan's own placeholders, and the results dictionary
        // names its own output node with a buffer of the output's extent.
        unsafe {
            plan.graph
                .runWithMTLCommandQueue_feeds_targetOperations_resultsDictionary(
                    &self.queue,
                    &feeds,
                    Some(&operations),
                    &results,
                );
        }
        // The graph completed: copy the result over the caller's array.
        let values = data.as_mut_slice();
        // SAFETY: `output` holds `bytes` bytes of finished shared memory and `values` is the same
        // number of bytes; the input buffer is no longer read.
        unsafe {
            std::ptr::copy_nonoverlapping(
                output.contents().as_ptr().cast::<u8>(),
                values.as_mut_ptr().cast::<u8>(),
                bytes,
            );
        }
        drop(input);
        Ok(())
    }
}
