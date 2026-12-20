# Plugin Review

- Check that tensor layouts, backend operation semantics, and memory reuse
  remain consistent across primitive selection and execution.
- Check threading and synchronization against the backend's execution model.
- Check that device-specific tests run on hardware supporting the changed
  precision, instruction set, or kernel.
- In new C++ operator code, prefer the `ov::op::vX::OpName` namespace style
  used by current runtime APIs.
- For Intel GPU OpenCL kernels that use DPAS or 2D block IO (`.cl` under
  `src/plugins/intel_gpu/`) and the host code that gates, tiles or dispatches
  them, check the change against the matching chapters of the
  [Intel Xe OpenCL kernel development guide](../../../../src/plugins/intel_gpu/docs/ocl_perf_guide/README.md).
