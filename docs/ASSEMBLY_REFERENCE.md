# FrankenSim Assembly Reference (`.fsim` / JSON)

This reference documents every declarative clause accepted by the `.fsim` assembly loader (`fs-fsim`), every lowering slot registered in `fs-system::lowering::LoweringRegistry` (kernel defaults plus physics owners), and one minimal example per construct.

The registry tables below are **generated directly from `LoweringRegistry`** and checked by `xtask check-docs` and `fs-system`'s live registry sync test. Any change to `LoweringRegistry` defaults or owners without regenerating this file fails `xtask check-docs`.

> **Regenerate tables after editing `LoweringRegistry`:**
> ```bash
> FRANKENSIM_UPDATE_ASSEMBLY_REFERENCE=1 cargo ltest --offline --jobs 2 -p fs-system --lib \
>   --features slices,plate-slices,conduction-slices,cht-slices,nuclear-slices,aero-slices,machine-slices,solid-slices \
>   assembly_reference_generated_tables_match_live_registry
> ```

---

## 1. File Envelope & Five Explicits

Every `.fsim` assembly begins with `(assembly "<name>" ...)` (or the isomorphic JSON object) and must state the **Five Explicits**:

1. **Version & Units**: `(version 1)` and `(units "SI")`.
2. **Deterministic Seed**: `(seed 0x22)` (explicit `u64`).
3. **Versions**: `(versions (constellation "2026-07") (workspace "..."))`.
4. **Budgets & Capabilities**: `(budget (wall 60s) (mem 64MiB))` and `(capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))`.
5. **Reference State, Environment & Time Plan**:
   - `(reference-state unloaded | assembled | operating)`
   - `(environment earth-lab-air)` or `(environment [earth-lab-air] [:ambient-temp 293.15K] [:ambient-pressure 101325Pa] [:relative-humidity 0.45] [:wind (0m/s 0m/s 0m/s)] [:gravity (0m/s^2 0m/s^2 -9.80665m/s^2)])`
   - `(time-plan :horizon 0.05s :dt 0.001s :sample-rate 1000Hz [:scheme explicit|backward-euler|sdirk2])` or adaptive stepping `:adaptive (:dt-initial ... :dt-min ... :dt-max ... :relative-tol ... :order ...)`.

Optional top-level clauses:
- `(precision f64 | f32 | mixed)` — declared block arithmetic precision.
- `(analysis-options :harmonic-frequencies (1.0 2.0 5.0) :modal-max 4)` — options for `--analysis modal|harmonic|stationary`.
- `(requirement "<name>" [:analysis transient|stationary|modal|harmonic] :probe "<probe>" :stat min|max|final|mean|rms :relation at-most|at-least :limit <qty>)` — QoI check evaluated by `fs-checker`.
- `(envelope ...)` — explicit geometry/BC half-widths and measurement/model-form uncertainty terms for determinate QoI verdicts.
- `(envelope product-tolerance :property "thermal_conductivity")` asks the
  requirement budget to vary each consumed conductivity claim by its supplier
  tolerance. Repeat the clause for other properties. A claim used more than
  once moves together. `explain` reports the effect on the probe separately
  from source uncertainty under `parameters`. With no clause the budget uses
  only source uncertainty for these claims. An unused property, an unstated
  tolerance or a standard deviation alone leaves the requested bound unknown.
  The [Firepanel example](MATERIAL_DATA_INVENTORY.md#a-board-with-a-declared-density-tolerance)
  shows the resulting speed change when density varies.

### Quantity Units & Six-Base SI Dimensions

Every numeric input carries explicit units (`m`, `mm`, `um`, `m^2`, `m^3`, `kg`, `s`, `ms`, `us`, `Hz`, `kHz`, `K`, `Pa`, `kPa`, `MPa`, `N`, `N/m`, `N*s/m`, `N*m`, `N*m/rad`, `W`, `W/K`, `W/K/s`, `W*s/K`, `J`, `V`, `A`, `Ohm`, `T`, `rad`, `rad/s`, `m/s`, `m/s^2`, `%`, or bare dimensionless numbers). Explicit `:dims (L M T Theta I N)` vectors use six-base SI exponents `[length, mass, time, temperature, current, amount]`:

| Physical quantity | `:dims` vector | Example unit |
| --- | --- | --- |
| Dimensionless / angle / fraction | `(0 0 0 0 0 0)` | `rad`, `%`, `1` |
| Length / position | `(1 0 0 0 0 0)` | `m`, `mm` |
| Velocity | `(1 0 -1 0 0 0)` | `m/s` |
| Acceleration | `(1 0 -2 0 0 0)` | `m/s^2` |
| Angular velocity | `(0 0 -1 0 0 0)` | `rad/s` |
| Force | `(1 1 -2 0 0 0)` | `N` |
| Torque / Energy | `(2 1 -2 0 0 0)` | `N*m`, `J` |
| Power / Heat rate | `(2 1 -3 0 0 0)` | `W` |
| Pressure / Stress | `(-1 1 -2 0 0 0)` | `Pa`, `kPa` |
| Temperature | `(0 0 0 1 0 0)` | `K` |
| Current / Voltage | `(0 0 0 0 1 0)` / `(2 1 -3 0 -1 0)` | `A` / `V` |

---

## 2. Generated Lowering Registry Tables

Every slot below is registered in `LoweringRegistry` (`crates/fs-system/src/lowering/` and `crates/fs-system/src/lowering/owners/*.rs`) and verified against `data/validation/component_oracles.json` at registration time.

<!-- BEGIN GENERATED: lowering-registry -->
### Registered Parts (`part:<kind>[<domains>]@<rung>`)

| Slot key | Part kind | Physics domains | Fidelity rung | Lowered Component(s) |
| --- | --- | --- | --- | --- |
| `part:(shell, {mechanics}, modal)` | `shell` | `mechanics` | `modal` | `fs_nlmodal::component::ModalStructure` |
| `part:(solid, {mechanics, thermal}, modal)` | `solid` | `mechanics, thermal` | `modal` | `fs_material::visco::slab_ted::component::ZenerThermoelasticBeam`, `fs_system::elements::Mass`, `fs_system::elements::HeatCapacity` |
| `part:(solid, {mechanics, thermal, electromagnetics}, lumped)` | `solid` | `mechanics, thermal, electromagnetics` | `lumped` | `fs_em::conduction::eddy_brake_component::EddyCurrentBrake`, `fs_system::elements::Mass`, `fs_system::elements::HeatCapacity` |
| `part:(solid, {mechanics, electromagnetics}, lumped)` | `solid` | `mechanics, electromagnetics` | `lumped` | `fs_material::piezoelectric::component::PiezoTransducer`, `fs_system::elements::Mass` |
| `part:(solid, {thermal}, lumped)` | `solid` | `thermal` | `lumped` | `fs_system::elements::HeatCapacity` |
| `part:(solid, {thermal}, one_d_field)` | `solid` | `thermal` | `one_d_field` | `fs_system::elements::Conductance`, `fs_system::elements::conductance_matrix::ConductanceMatrix` |
| `part:(solid, {thermal, fluid}, lumped)` | `solid` | `thermal, fluid` | `lumped` | `fs_porous::adsorption_bed::AdsorptionBed` |
| `part:(solid, {thermal, fluid}, one_d_field)` | `solid` | `thermal, fluid` | `one_d_field` | `fs_porous::component::PorousBody1d` |
| `part:(solid, {thermal, fluid}, lattice_boltzmann)` | `solid` | `thermal, fluid` | `lattice_boltzmann` | `fs_lbm::conjugate::component::VoxelChtDomain` |
| `part:(solid, {thermal, electromagnetics}, lumped)` | `solid` | `thermal, electromagnetics` | `lumped` | `fs_material::conductor::component::OhmicResistor`, `fs_system::elements::HeatCapacity` |
| `part:(solid, {thermal, electromagnetics}, one_d_field)` | `solid` | `thermal, electromagnetics` | `one_d_field` | `fs_em::induction_component::InductionCoilComponent`, `fs_system::elements::HeatCapacity` |
| `part:(solid, {thermal, nuclear}, lumped)` | `solid` | `thermal, nuclear` | `lumped` | `fs_nuclear::component::PointReactor`, `fs_system::elements::HeatCapacity` |
| `part:(solid, {thermal, nuclear}, finite_element)` | `solid` | `thermal, nuclear` | `finite_element` | `fs_nuclear::component::PointReactor`, `fs_conduction::component::ConductionBody` |
| `part:(cavity, {mechanics, fluid}, lattice_boltzmann)` | `cavity` | `mechanics, fluid` | `lattice_boltzmann` | `fs_lbm::core2::component::ChannelFsi2d`, `fs_system::elements::Mass`, `fs_system::elements::Spring`, `fs_system::elements::Damper` |
| `part:(cavity, {thermal, fluid}, lumped)` | `cavity` | `thermal, fluid` | `lumped` | `fs_gas::component::GasCavity` |
| `part:(cavity, {thermal, fluid, chemistry}, lumped)` | `cavity` | `thermal, fluid, chemistry` | `lumped` | `fs_gas::process_components::ReactionVolume` |
| `part:(cavity, {fluid}, lumped)` | `cavity` | `fluid` | `lumped` | `fs_gas::component::GasCavity` |
| `part:(cavity, {fluid}, reduced_order)` | `cavity` | `fluid` | `reduced_order` | `fs_system::elements::Storage` |
| `part:(cavity, {fluid, chemistry}, lumped)` | `cavity` | `fluid, chemistry` | `lumped` | `fs_system::elements::stream::GasVolume` |
| `part:(driven_body, {mechanics}, lumped)` | `driven_body` | `mechanics` | `lumped` | `fs_system::elements::FlowSource` |
| `part:(rigid_body, {mechanics}, lumped)` | `rigid_body` | `mechanics` | `lumped` | `fs_system::elements::Mass` |
| `part:(rigid_body, {mechanics, thermal}, lumped)` | `rigid_body` | `mechanics, thermal` | `lumped` | `fs_system::elements::Mass`, `fs_system::elements::HeatCapacity` |
| `part:(rigid_body, {mechanics, aerodynamics}, one_d_field)` | `rigid_body` | `mechanics, aerodynamics` | `one_d_field` | `fs_system::elements::Mass`, `fs_airscrew::component::RotorComponent` |
| `part:(spring_beam, {mechanics}, lumped)` | `spring_beam` | `mechanics` | `lumped` | `fs_system::elements::Spring` |
| `part:(frame_2d, {mechanics}, finite_element)` | `frame_2d` | `mechanics` | `finite_element` | `fs_solid::frame2d::component::Frame2dComponent` |

### Registered Interfaces (`interface:<kind>:<family>`)

| Slot key | Interface kind | Family | Lowered Component(s) |
| --- | --- | --- | --- |
| `interface:(power_port, family="power-bond")` | `power_port` | `power-bond` | _wiring / pure junction (no standalone storage Component)_ |
| `interface:(mechanical_contact, family="anchor-escapement")` | `mechanical_contact` | `anchor-escapement` | `fs_system::elements::escapement::Escapement` |
| `interface:(mechanical_contact, family="cam-follower")` | `mechanical_contact` | `cam-follower` | `fs_system::machine_slices::kinematics_linkage::CamFollowerTransmission`, `fs_system::elements::Spring` |
| `interface:(mechanical_contact, family="dry-clutch")` | `mechanical_contact` | `dry-clutch` | `fs_mbd::component::mechanisms::DryClutch` |
| `interface:(mechanical_contact, family="dry-friction")` | `mechanical_contact` | `dry-friction` | `fs_system::elements::slider::Slider` |
| `interface:(mechanical_contact, family="journal-bearing")` | `mechanical_contact` | `journal-bearing` | `fs_tribo::journal::component::JournalBearing` |
| `interface:(mechanical_contact, family="kelvin-voigt")` | `mechanical_contact` | `kelvin-voigt` | `fs_system::elements::Spring`, `fs_system::elements::Damper` |
| `interface:(mechanical_contact, family="planar-four-bar")` | `mechanical_contact` | `planar-four-bar` | `fs_system::machine_slices::kinematics_linkage::PlanarFourBarTransmission`, `fs_system::elements::Spring` |
| `interface:(mechanical_contact, family="rotating-machine-monitor")` | `mechanical_contact` | `rotating-machine-monitor` | `fs_system::machine_slices::machine_diagnostics::RotatingMachineMonitor` |
| `interface:(mechanical_contact, family="shear-film")` | `mechanical_contact` | `shear-film` | `fs_system::elements::Damper` |
| `interface:(mechanical_contact, family="viscous-damper")` | `mechanical_contact` | `viscous-damper` | `fs_system::elements::Damper` |
| `interface:(glue, family="elastic-glue")` | `glue` | `elastic-glue` | `fs_system::elements::Spring` |
| `interface:(thermal_contact, family="kitchen-modulated-conductance")` | `thermal_contact` | `kitchen-modulated-conductance` | `fs_thermal::facility::dynamic::ModulatedConductance` |
| `interface:(thermal_contact, family="membrane-separator")` | `thermal_contact` | `membrane-separator` | `fs_gas::process_components::MembraneSeparator` |
| `interface:(thermal_contact, family="modulated-conductance")` | `thermal_contact` | `modulated-conductance` | `fs_thermal::facility::dynamic::ModulatedConductance` |
| `interface:(thermal_contact, family="stream-restriction")` | `thermal_contact` | `stream-restriction` | `fs_system::elements::stream::Restriction` |
| `interface:(thermal_contact, family="thermal-conductance")` | `thermal_contact` | `thermal-conductance` | `fs_system::elements::Conductance`, `fs_system::elements::conductance_matrix::ConductanceMatrix` |
| `interface:(thermal_contact, family="thermal-contact-resistance")` | `thermal_contact` | `thermal-contact-resistance` | `fs_system::elements::Conductance`, `fs_system::elements::conductance_matrix::ConductanceMatrix` |
| `interface:(thermal_contact, family="thermal-radiation")` | `thermal_contact` | `thermal-radiation` | `fs_system::elements::conductance_matrix::ConductanceMatrix` |
| `interface:(electrical_contact, family="electrical-admittance")` | `electrical_contact` | `electrical-admittance` | `fs_system::elements::Admittance` |
| `interface:(heat_route, family="heat-route")` | `heat_route` | `heat-route` | _wiring / pure junction (no standalone storage Component)_ |
| `interface:(piston_face, family="piston-face")` | `piston_face` | `piston-face` | _wiring / pure junction (no standalone storage Component)_ |
| `interface:(hertz_contact, family="hertz-contact")` | `hertz_contact` | `hertz-contact` | `fs_dcontact::component::ContactInterface`, `fs_system::elements::pose_gap::PoseGap` |
| `interface:(rope, family="rope")` | `rope` | `rope` | `fs_dcontact::component::ContactInterface`, `fs_system::elements::pose_gap::PoseGap` |
| `interface:(latch, family="latch")` | `latch` | `latch` | `fs_system::elements::electrical::IdealSwitch` |
| `interface:(normal_load, family="normal-load")` | `normal_load` | `normal-load` | _wiring / pure junction (no standalone storage Component)_ |

### Registered Joints (`joint:<kind>`)

| Slot key | Joint kind | Lowered Component(s) |
| --- | --- | --- |
| `joint:joint(fixed)` | `joint(fixed)` | `fs_system::elements::Spring`, `fs_system::elements::Damper`, `fs_system::elements::Force` |
| `joint:joint(revolute)` | `joint(revolute)` | `fs_system::elements::Spring`, `fs_system::elements::Damper`, `fs_system::elements::Force` |
| `joint:joint(prismatic)` | `joint(prismatic)` | `fs_system::elements::Spring`, `fs_system::elements::Damper`, `fs_system::elements::Force` |

### Registered Gear Meshes (`gear_mesh:<family>`)

| Slot key | Card family | Lowered Component(s) |
| --- | --- | --- |
| `gear_mesh:involute-gear-mesh` | `involute-gear-mesh` | `fs_system::elements::Spring`, `fs_mbd::component::mechanisms::CompliantGearMesh`, `fs_mbd::component::mechanisms::ToothGearMesh`, `fs_mbd::component::mechanisms::BacklashMesh` |

### Registered Multi-Part Owner Groups (`group:<name>`)

| Slot key | Group name | Lowered Component(s) |
| --- | --- | --- |
| `group:owners.aero.flight-body` | `owners.aero.flight-body` | `fs_mbd::component::RigidBody`, `fs_wing::component::LiftingSurfaceComponent` |
| `group:owners.conduction.bodies` | `owners.conduction.bodies` | `fs_conduction::component::ConductionBody`, `fs_conduction::component::enthalpy::EnthalpyBody`, `fs_system::elements::conductance_matrix::ConductanceMatrix` |
| `group:owners.loss-routes` | `owners.loss-routes` | _wiring / pure junction (no standalone storage Component)_ |
| `group:owners.mbd.articulated-tree` | `owners.mbd.articulated-tree` | `fs_mbd::component::articulated::ArticulatedTreeComponent` |
| `group:owners.mbd.viscous-network` | `owners.mbd.viscous-network` | `fs_mbd::component::network::ViscousNetwork`, `fs_mbd::component::relaxation::RelaxationNetwork` |
| `group:owners.thermal.timeline` | `owners.thermal.timeline` | `fs_thermal::component::ThermalTimeline` |

### Registered Acoustic Families (`acoustic_family:<family>`)

| Slot key | Family | Lowered Component(s) |
| --- | --- | --- |
| `acoustic_family:cavity` | `cavity` | `fs_system::elements::Storage`, `fs_system::elements::modal_bank::ModalBank` |
| `acoustic_family:duct` | `duct` | `fs_system::elements::Mass`, `fs_system::elements::Damper`, `fs_system::elements::modal_bank::ModalBank` |
| `acoustic_family:plate` | `plate` | `fs_system::elements::Mass`, `fs_system::elements::Spring`, `fs_system::elements::Damper`, `fs_system::elements::modal_bank::ModalBank` |
| `acoustic_family:string` | `string` | `fs_system::elements::Mass`, `fs_system::elements::Spring`, `fs_system::elements::Damper`, `fs_system::elements::modal_bank::ModalBank` |

### Kernel Source, Controller & Signal Builtins (`builtins:kernel`)

| Slot key | Lowered Component(s) |
| --- | --- |
| `builtins:kernel` | `fs_system::elements::Force`, `fs_system::elements::Heater`, `fs_system::elements::FlowSource`, `fs_system::elements::sampled_controller::SampledController`, `fs_system::elements::signal_limiter::SignalLimiter`, `fs_system::elements::lookup_signal::LookupSignal`, `fs_system::elements::controlled_source::ControlledSource` |
<!-- END GENERATED: lowering-registry -->

---

## 3. Declarative Clause Reference & Minimal Examples

All gallery files cited below live in [`examples/assemblies/`](../examples/assemblies/README.md) and are run end-to-end against independent analytical oracles by [`scripts/e2e/assemblies.sh`](../scripts/e2e/assemblies.sh).

### 3.1 Parts (`part`)

Fields:
- `:kind` — `rigid-body` | `solid` | `spring-beam` | `driven-body` | `cavity` | `shell` | `duct` | `string` | `flexible-body` | `valve-pattern`
- `:geometry` — `(box <lx> <ly> <lz>)` | `(cylinder <radius> <height>)` | `(sphere <radius>)` | `(tube <ri> <ro> <length>)` | `(planform :span <m> :root-chord <m> :tip-chord <m> :sweep <rad|deg> :dihedral <rad|deg> :twist <rad|deg> :camber <1|%> :section "<card>")` | `(rotor :radius <m> :hub-radius <m> :blades <u32> :chord ((<r/R> <m>) ...) :twist ((<r/R> <rad|deg>) ...) :section "<card>")` | `(spiral-spring :inner-radius ... :outer-radius ... :turns ... :blade-thickness ... :blade-height ...)` | `(tensioned-disk :radius ... :thickness ... :tension ... :radial-intervals ... :azimuths ...)` | `(gear :teeth <u32> :module <m> :face-width <m> :pressure-angle <rad>)`
- `:material` selects a card from `--materials <pack.fsmcdpk>`. Use `:query-temp <K>` for a condition named `T`. A card that calls its axis `temperature` needs `:query-at (temperature 300K)`. Include every other condition the selected source requires. For example, the NGK C17200 reference uses `:query-at (temperature 293.15K source-temper-known 0 source-pressure-known 0)`. Check any suggested state against your specimen before using it.
- A purely thermal `(one-d-field 1)` slab refuses conditions its conductivity claim does not use. For other parts an unused condition can leave the `parameters` term unmeasured and the requirement `indeterminate`.
  - A slab integrates conductivity between the two face temperatures. For data filed by mean temperature, the solver looks up the mean of the two faces. The faces or their mean must stay in the corresponding range.
  - A lumped thermal solid, a rigid thermal body, an ohmic wire and an eddy brake integrate heat capacity from the initial temperature. A step outside a continuous curve's range is refused. A single point or separate tabulated observations supply a fixed value.
- `:nuclear-data` — nuclear-data card identity resolved from `--materials <pack.fsmcdpk>`; required whenever `:physics` includes `nuclear`, refused otherwise
- `:physics` — non-empty set of `mechanics`, `thermal`, `fluid`, `electromagnetics`, `acoustics`, `tribology`, `chemistry`, `nuclear`, `aerodynamics`
- `:fidelity` — `lumped` | `(modal <n>)` | `(reduced-order <n>)` | `(one-d-field <cells>)` | `(finite-element :order <1..6> :h-target <m>)` | `(lattice-boltzmann :dx <m>)` | `(boundary-element <panels>)` (lifting-surface vortex lattice uses `(boundary-element <spanwise panels>)`; blade-element rotor uses `(one-d-field <stations>)`)
- Optional `:initial (:position (...) :orientation (w x y z) :linear-velocity (...) :angular-velocity (...) [:temperature <K>] [:fission-power <W>])`, `:source "<provenance note>"`
- Environment wind: `(environment [earth-lab-air] [:ambient-temp <K>] [:ambient-pressure <Pa>] [:relative-humidity <0..1>] [:wind (<u> <v> <w>)])` where each wind component has velocity dimensions `[1, 0, -1, 0, 0, 0]` (`m/s`). Omitting `:wind` omits the optional `draft-aero` v2 wire extension section.
- Gravity is a world-frame acceleration vector. Use `(environment earth-lab-air :gravity (0m/s^2 0m/s^2 0m/s^2))` for zero gravity. Omitting `:gravity` keeps the Earth default. The shear-film and rubber-mount networks apply the vector directly to their 3D bodies. A scalar piston has no implied axis. To let its weight act along a vertical guide, insert `(joint "guide" :kind prismatic :parent root :child "piston" :axis (0 0 1))` after the piston declaration in `gas_piston.fsim`. Downward gravity then acts against positive travel.

Minimal example (gallery: [`examples/assemblies/forced_oscillator.fsim`](../examples/assemblies/forced_oscillator.fsim)):
```lisp
(part "mass" :kind rigid-body :geometry (box 0.1m 0.05m 0.05m)
  :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
  :physics (mechanics) :fidelity lumped)

;; Fissile part declaring nuclear physics, :nuclear-data, and initial :fission-power [W]:
(part "fuel" :kind solid :geometry (cylinder 0.004m 1.0m)
  :material "uo2-fink-2000" :query-temp 900K
  :nuclear-data "u235-point-reactor"
  :physics (thermal nuclear) :fidelity lumped
  :initial (:position (0m 0m 0m) :orientation (1 0 0 0)
            :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)
            :temperature 900K :fission-power 50000W))

;; Lifting surface (planform) and blade-element rotor referencing airfoil section cards:
(environment earth-lab-air :wind (10m/s 0m/s 0m/s))
(part "wing" :kind shell
  :geometry (planform :span 1.2m :root-chord 0.18m :tip-chord 0.12m
                      :sweep 5deg :dihedral 3deg :twist -2deg :camber 0.02
                      :section "airfoil-naca2412-naca-tr824")
  :physics (mechanics aerodynamics) :fidelity (boundary-element 12))
(part "prop" :kind rigid-body
  :geometry (rotor :radius 0.45m :hub-radius 0.09m :blades 2
                   :chord ((0.2 0.06m) (0.6 0.08m) (1.0 0.04m))
                   :twist ((0.2 35deg) (0.6 20deg) (1.0 12deg))
                   :section "airfoil-naca0012-sheldahl-klimas-1981")
  :physics (mechanics aerodynamics) :fidelity (one-d-field 8))
```

### 3.2 Joints (`joint`)

Fields:
- `:kind` — `prismatic` | `revolute` | `fixed` | `free`
- `:parent` — `root` or parent part name; `:child` — child part name
- `:axis (ax ay az)` — unit/nonzero joint axis (for `prismatic` and `revolute`)
- Optional `:stiffness <N/m | N*m/rad>`, `:damping <N*s/m | N*m*s/rad>`, `:rest <m | rad>`, or `:spring "<spring-beam-part>"` (mounts a geometry-derived `spring-beam` part directly onto the joint with zero hard-coded stiffness)

Minimal example (gallery: [`examples/assemblies/pocket_watch_escapement.fsim`](../examples/assemblies/pocket_watch_escapement.fsim)):
```lisp
(joint "staff" :kind revolute :parent root :child "balance" :axis (0.0 0.0 1.0)
  :spring "hairspring")
```

A free joint declares a floating root with all six rigid-body degrees of
freedom. Its parent must be `root`; omit `:axis` (or use a zero vector). It
refuses scalar limits, damping, stiffness, rest, pitch, and a mounted spring.
Declare the initial world pose, linear velocity, and angular velocity on the
child part. For example, this body starts above the ground and responds to the
assembly's gravity:

```lisp
(part "body" :kind rigid-body :geometry (box 0.1m 0.2m 0.3m)
  :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
  :physics (mechanics) :fidelity lumped
  :initial (:position (0m 0m 2m) :orientation (1 0 0 0)
    :linear-velocity (0m/s 0m/s 0m/s)
    :angular-velocity (0rad/s 0rad/s 0rad/s)))
(joint "floating" :kind free :parent root :child "body")
```

Free-root articulated trees expose `body_force` and `body_torque` vector power
ports on every link. A scalar joint axis is authored in world coordinates;
lowering transforms it into the initial child link frame.
Scalar source names `body_force_x`, `body_force_y`, `body_force_z` take forces
in N; `body_torque_x`, `body_torque_y`, `body_torque_z` take torques in N*m.
These loads are expressed in each link's body frame and applied at its link
origin. A revolute or helical joint's scalar `effort`/`torque` remains an
internal joint action with the corresponding parent reaction.

### 3.3 Gear Meshes (`gear-mesh`)

Fields:
- `:driver "<part>"`, `:driven "<part>"` — two `rigid-body` parts with `(gear :teeth ... :module ...)` geometry
- `:pressure-angle <rad>`, `:center-distance <m>`, optional `:backlash <m>` (total circumferential clearance on the external operating pitch circle `r_w1 = center_distance * z_driver / (z_driver + z_driven)`, centered at zero twist with `half_gap_rad = backlash / (2 * r_w1)`)
- `:card "<interface-card>"` (family `involute-gear-mesh` resolved from `--interfaces <pack.fsintpk>`; required driver-referred `mesh_stiffness` [N*m/rad], optional driver-referred `mesh_damping` [N*m*s/rad])
- Under `mbd-slices`/`slices`, positive `:backlash` lowers to `fs_mbd::component::mechanisms::BacklashMesh` (symmetric flanks, compression-only flank damping) and zero-backlash positive `mesh_damping` lowers to `fs_mbd::component::mechanisms::CompliantGearMesh`, routing heat to thermal gear bodies (50/50 split when both carry `thermal`) or ambient. Zero-backlash undamped meshes lower to `fs_system::elements::Spring`. Builds without `mbd-slices` refuse positive `:backlash` or `mesh_damping` explicitly.

Minimal example (`crates/fs-fsim/src/codec.rs`, `crates/fs-system/tests/lowering_registry.rs`):
```lisp
(gear-mesh "train" :driver "pinion" :driven "wheel"
  :pressure-angle 0.34906585rad :center-distance 0.03m
  :card "steel-involute-mesh")
```

### 3.4 Interfaces (`interface`)

Fields:
- `:kind` — `thermal-contact` | `mechanical-contact` | `glue` | `power-port` | `electrical-contact` | `shear-film` | `heat-route` | `temperature-source` | `piston-face` | `hertz-contact` | `rope` | `latch` | `normal-load`
- `:a "<part>"`, `:b "<part>"` — endpoints (`:a` and `:b` must differ)
- Card-backed interfaces add `:card "<identity>"`, `:family "<registered-family>"`, optional `:query-at (...)`, and family-specific state fields (`:area`, `:normal-pressure`, `:normal-force`, `:initial-slip`, `:unlock-start`, `:impulse-start`, `:pallet-lift-angle`, `:draw-angle`, `:gear-ratio`, etc.)
- A joint card holds for the two surfaces it was measured between, in that order. The part at `:a` must be made of the card's first material and the part at `:b` of its second: the same name, or names that [`data/matdb/GRADES.tsv`](../data/matdb/GRADES.tsv) lists under one grade (a card that keeps its temper apart is listed as name/form/temper, such as `Aluminum 6061/wrought/T6`). Any other pair is refused with both materials named. To run with a stand-in card, say why with `:accept-substitute "<reason>"`; the report and every verdict then carry the reason, and the verdict's `parameters` term has no data
- Card-less interfaces declare physical geometry/routing directly (`shear-film` takes `:fluid "<card>" :gap <m> :area <m^2>` or journal bearing `:inner-radius <m> :length <m> :gap <m> :eccentricity-ratio <1>`; `heat-route` takes `:fraction <1>`; `hertz-contact` takes `:maximum-force <N> :maximum-penetration <m> :gap <m>`)

Minimal examples (gallery: [`examples/assemblies/two_body_conduction.fsim`](../examples/assemblies/two_body_conduction.fsim), [`examples/assemblies/gas_piston.fsim`](../examples/assemblies/gas_piston.fsim), [`examples/assemblies/drum_strike.fsim`](../examples/assemblies/drum_strike.fsim)):
```lisp
(interface "atkins_joint" :kind thermal-contact :a "hot" :b "cold"
  :card "6061-T6 aluminum alloy" :family "thermal-contact-resistance"
  :accept-substitute "the catalogue has no joint between pure aluminum faces"
  :area 0.0025m^2 :normal-pressure 313000Pa)

(interface "face" :kind piston-face :a "piston" :b "gas")

(interface "hit" :kind hertz-contact :a "stick" :b "batter"
  :maximum-force 100000N :maximum-penetration 0.01m :gap 0.0002m
  :station-x 0.0889m :station-y 0m)
```

### 3.5 Sources (`source`)

Fields:
- Target: `:part "<part>" :port "<port>"` or `:interface "<iface>" :port "<port>"`
- `:history`:
  - `(constant <qty>)`
  - `(harmonic :amplitude <qty> :frequency <Hz> :phase <rad> :offset <qty>)`
  - `(step :t <s_switch> :before <qty> :after <qty>)`
  - `(piecewise-linear (<t0> <v0>) (<t1> <v1>) ...)`

Sources on the same port add. Two 10 N forces push like one of 20 N, two 500 W
heaters heat like one of 1000 W, and two 1 V supplies stand in series and act
like one of 2 V. A port can be held at one temperature only: a second
`(constant 300K)` on it is refused.

Minimal examples (gallery: [`examples/assemblies/forced_oscillator.fsim`](../examples/assemblies/forced_oscillator.fsim), [`examples/assemblies/elevator.fsim`](../examples/assemblies/elevator.fsim)):
```lisp
(source "load" :part "mass" :port "mechanics" :history (constant 10N))
(source "cut" :interface "latch" :port "closed"
  :history (step :t 0.000030517578125s :before 0% :after 100%))
```

### 3.6 Controllers (`controller`)

Fields:
- `:sensor ("<part>" "<quantity>")` — measured signal port (e.g. `"position"`, `"temperature"`, `"velocity"`)
- `:actuator ("<part>" "<port>")` — driven effort/heat port (e.g. `"mechanics"`, `"thermal"`)
- `:sample-rate <Hz>` — discrete update rate (zero-order hold between samples)
- `:law` — `(pid :kp <qty> :ki <qty> :kd <qty> :setpoint <qty>)` or `(lookup-table (<in0> <out0>) (<in1> <out1>) ...)`

Minimal example (gallery: [`examples/assemblies/servo_mass.fsim`](../examples/assemblies/servo_mass.fsim), [`examples/assemblies/thermostat_pair.fsim`](../examples/assemblies/thermostat_pair.fsim)):
```lisp
(controller "servo" :sensor ("mass" "position") :actuator ("mass" "mechanics")
  :sample-rate 16Hz :law (pid :kp 72N/m :ki 36N/m/s :kd 38.4N*s/m :setpoint 0.05m))
```

### 3.7 Probes (`probe`)

Fields:
- `:kind` — `field-quantity` | `thermocouple` | `microphone` | `timing` | `strain-gauge`
- `:target "<part-or-joint>"` and `:sample-rate <Hz>`. An interface reaction uses `:interface "<name>"` in place of `:target`.
- Kind-specific fields:
  - `field-quantity`: `:quantity "<name>"` (`position`, `velocity`, `angle`, `angular-velocity`, `temperature`, `heat_rate`, `pressure`, `reaction`, ...) and `:dims (L M T Theta I N)`
  - `thermocouple`: optional `:position (x y z)` and `:time-constant <s>`
  - `microphone`: `:position (x y z)`, optional `:aim (dx dy dz)` and `:pattern omnidirectional|cardioid|figure-eight|supercardioid`
  - `timing`: `:threshold <qty>` and `:edge rising|falling|both`
  - `strain-gauge`: `:position (x y z)` and `:direction (dx dy dz)`

A reaction probe reads the force in N applied during the last accepted step.
Its initial value is zero. Name a preceding Hertz contact or rope, even when
a part shares its name. The runtime and WASM binding expose each step. Native
transient reports retain the declared samples. To capture a short impact,
sample at the step rate, as in this example for `elevator.fsim`.

```lisp
(probe "rack_load" :kind field-quantity :interface "plate1"
  :quantity "reaction" :dims (1 1 -2 0 0 0) :sample-rate 1048576Hz)
```

Minimal examples (gallery: [`examples/assemblies/two_body_conduction.fsim`](../examples/assemblies/two_body_conduction.fsim), [`examples/assemblies/drum_strike.fsim`](../examples/assemblies/drum_strike.fsim)):
```lisp
(probe "hot_temp" :kind thermocouple :target "hot" :sample-rate 20Hz)
(probe "mb" :kind microphone :target "batter" :position (0.08m 0.05m 0.35m) :sample-rate 48000Hz)
(probe "mass_pos" :kind field-quantity :target "mass"
  :quantity "position" :dims (1 0 0 0 0 0) :sample-rate 1000Hz)
```

---

## 4. Running, Explaining & Validating an Assembly

```bash
# Run through all 6 durable stages (admit, lower, plan, run, probe, report)
frankensim --json run examples/assemblies/forced_oscillator.fsim /tmp/run.db \
  --materials examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk

# Inspect provenance, card hashes, energy ledger totals, and QoI verdicts
frankensim --json explain <run-id> /tmp/run.db

# Run the entire tracked gallery + closed-form oracles + refusal drills
scripts/e2e/assemblies.sh --artifact-dir /tmp/gallery-run
```

See also:
- [`docs/WRITING_A_COMPONENT.md`](WRITING_A_COMPONENT.md) — implementing a physics owner `Component` v1 and registering it in `LoweringRegistry`.
- [`docs/EMERGENCE_CHECKLIST.md`](EMERGENCE_CHECKLIST.md) — verifying that behaviour emerges from cards and geometry rather than hard-coded inputs.
- [`docs/COMPONENT_CONTRACT_V1.md`](COMPONENT_CONTRACT_V1.md) — frozen `COMPONENT_CONTRACT_VERSION = 1` decision record.
