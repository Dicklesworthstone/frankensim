# Safety of the Jacobi FMA dispatch

The safe `try_solve` facade checks the running CPU for `fma` immediately
before calling the target-feature function. Builds for other architectures
and Miri use the portable kernel. There are no raw pointers or intrinsics.

The public solver checks the matrix shape and workspace bound before either
path runs. Both paths compile the same safe slice arithmetic. Each fused
operation remains `f64::mul_add`, with the same operands and evaluation
order. Sorting, allocations and output ownership stay in the shared body.
The existing trusted Jacobi kernel has no internal cancellation points.

The focused regression compares the output bits of the portable and FMA
bodies on a signed-zero scalar and a coupled symmetric matrix with repeated
diagonal entries. It also checks an empty matrix and exercises the public
fallback where FMA is unavailable.
