# Two-phase scaling case

This is a stripped-down derivative of `bubblyFlow` for strong and resolution
weak scaling. It retains the Navier--Stokes, TLS/CLS, reinitialization,
variable-property, surface-tension, gravity, and flow-forcing paths. It removes
the temperature solve and all statistics, spectra, budgets, diagnostics, and
checkpoint I/O from the timed interval.

The default `channel.par` configuration is:

- 18% void fraction with deterministic bubble placement (seed 12345);
- polynomial order 9;
- `hRefine = 2, 2` (5,242,880 elements);
- target CFL 0.4, with initial `dt=1e-5` and maximum `dt=1e-3`;
- exactly 1000 timesteps;
- no checkpoint interval configured during those 1000 steps.

Place the saved single-phase restart at `channel.fld`. The phase fields in a
restart are deliberately replaced so every run begins with the same generated
18% bubble distribution. Generate `box.re2` from `channel.box` before the first
run, for example with `genbox` and `channel.box` as the requested input file.

## Scaling configurations

Strong scaling uses the default `hRefine = 2, 2` at 768, 1152, 1536, and 1920
accelerator ranks.

Resolution weak scaling uses:

| Level | `hRefine` setting | Ranks |
|---:|---|---:|
| 0 | comment out `hRefine` | 24 |
| 1 | `hRefine = 2` | 192 |
| 2 | `hRefine = 2, 2` | 1536 |

Copy `channel.par` into a separate run directory and change only the
`hRefine` setting for each weak-scaling level. Keep separate cache directories
or prebuild each configuration before collecting timings so JIT compilation is
not included.
