# Strict paired sine and cosine CPU dispatch

The safe entry point calls the specialized x86-64 function only after the
standard library detects FMA support. The leaf takes and returns floating-point
values by value. It uses the shared strict kernel and has no pointer or memory
preconditions. CPU feature availability is the only unsafe precondition.

The two paths use the same range reduction, polynomial evaluation order, and
quadrant mapping. Hardware FMA evaluates the same correctly rounded
`f64::mul_add` operations. Other architectures and x86-64 hosts without FMA use
the portable path.

`dispatched_pair_matches_portable_bits_across_reduction_boundaries` exercises
signed zeros, subnormals, the two range reduction seams, large arguments, and
nonfinite inputs. The strict conformance battery and native acoustic replays
cover the shared numerical contract.
