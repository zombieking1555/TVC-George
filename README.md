# Gimbaled Single-Propeller Drone: 2D Physics Model

The project retains its Version 0.1 planar rigid-body model and includes
state-space analysis, actuator-aware LQR, and nonlinear model-predictive
control (NMPC). Fixed-input simulation remains available. The example uses
NMPC to command thrust magnitude and gimbal angle while predicting nonlinear
vehicle and actuator dynamics. The simulated actuators retain thrust bounds,
gimbal slew-rate and acceleration limits, and configurable response lags.

The original planar API remains the default. Run `python main.py --3d` for the
sampled 3D single-propeller simulation, using sensor measurements, NMPC-to-LQR
handoff when the reference is a static upright hover, 3D evaluation, CSV
logging, plots, replay, and hard ground contact. Edit `SIMULATION_3D_CONFIG`
in `main.py` to set the 3D initial state, complete 13-component reference,
initial thrust/gimbal angles, timing, gravity, sensor settings, and NMPC
settings. Non-hover velocity or attitude references use the full-state NMPC
controller without an LQR handoff.

## Setup and run

Use Python 3.10 or newer. From this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

The program runs an NMPC simulation, prints operating-point diagnostics, and
opens state, trajectory, and control plots followed by the existing
30-frame-per-second playback. Each run also writes a timestamped CSV to
`simulation_data/`. Its
commented header lists the desired-state, initial-state, actuator settings,
and selected imperfection profile from `main.py`. Data is sampled at 30 Hz
and includes ground truth, actual actuator outputs, controller commands,
measurements, estimates, and disturbance loads when available. The control
plot overlays commanded and actual gimbal angle. For tests:

```powershell
python -m unittest discover -s tests -v
```

## Project structure

- `main.py` configures and runs the NMPC simulation, plots, CSV export, and
  playback using the mild imperfection profile by default.
- `parameters.py` defines SI-unit vehicle properties, initial conditions, and
  2D/3D simulation inputs, including `SimulationConfig3D`.
- `controller.py` defines angle wrapping and the state-feedback controller
  protocol.
- `actuators.py` shares actuator response equations between simulation and
  control analysis.
- `sensors.py` generates independently configured, reproducible measurements
  for position, velocity, attitude, gyroscope, thrust, and gimbal encoder
  channels, with `SensorSuite3D`/`SensorConfig3D` for 3D measurements and
  accelerometer specific force.
- `estimator.py` provides an optional extended Kalman filter over physical
  state, actuator state, and gyroscope bias.
- `disturbances.py` supplies repeatable external-force and torque histories
  to the physical equations of motion.
- `physics.py` evaluates the controller-independent nonlinear model
  `xdot=f(x,u)`, forces, and torque.
- `attitude.py` provides scalar-first unit-quaternion operations for body-to-
  world attitude propagation and Euler-angle display conversion.
- `physics_3d.py` evaluates the 13-state six-degree-of-freedom model and the
  cuboid/propeller-disk contact geometry for one thrust source and two nested
  gimbal axes.
- `simulation_3d.py` integrates fixed-input and sampled 3D runs with
  collision-aware substeps and inelastic ground contact.
- `analysis_3d.py` plots 3D state, control, and trajectory histories.
- `evaluation_3d.py` reports 3D tracking error and controller handoff metrics.
- `playback_3d.py` animates the vehicle, ground, center of mass, opposite-thrust
  direction, gimbal, and trajectories.
- `references.py` defines static reference states and time-varying reference
  helpers.
- `control_analysis.py` computes equilibria residuals, numerical linearization,
  and controllability diagnostics.
- `augmented_dynamics.py` combines physical and actuator-state derivatives
  without coupling them to a controller.
- `lqr.py` designs continuous-time LQR state feedback around an explicitly
  supplied physical or actuator-aware equilibrium.
- `lqr_3d.py` linearizes the 3D plant in minimal attitude-error coordinates,
  checks controllability, and designs LQR over the vehicle and three actuator
  states.
- `nmpc_3d.py` predicts nonlinear 3D rigid-body and actuator dynamics over a
  bounded horizon with one thrust target and two gimbal targets.
- `hybrid_controller_3d.py` qualifies a stable 3D hover region and performs a
  bumpless transition from 3D NMPC to 3D LQR.
- `references_3d.py` defines validated 13-state 3D references.
- `nmpc.py` performs bounded nonlinear finite-horizon feedback using the
  shared augmented vehicle and actuator model.
- `simulation.py` integrates fixed-input or state-feedback runs and
  records state/reference/control/force histories.
- `analysis.py` plots actual/reference states, control histories, and
  controller comparisons.
- `playback.py` animates the vehicle in 2D at 30 frames per second and displays
  the live state and thrust values.
- `tests/` contains focused checks of the force, moment, and integration.
- `requirements.txt` lists the dependencies used by Version 0.1.

## Model, coordinates, and equations

The state is `[x, z, vx, vz, theta, omega]`. Position and velocity are measured
in world coordinates: world `x` points right and world `z` points upward.
Body vectors also use `(x, z)` components; body `+z` is the nominal upward
thrust direction. Positive `theta`, gimbal angle, and angular velocity are
counter-clockwise. Angles are in radians internally.

At body angle `theta`, a body vector is transformed to world coordinates by

```text
R(theta) = [[cos(theta), -sin(theta)],
            [sin(theta),  cos(theta)]]
```

The gimbal angle `alpha` is measured from body `+z` toward body `+x`, so
`F_thrust_body = T * [sin(alpha), cos(alpha)]` and
`F_thrust_world = R(theta) * F_thrust_body`.

The body-frame moment arm from the center of mass to the propulsion point is
`r = propulsion_point_body - center_of_mass_body`. In the planar `(x, z)`
coordinates, the scalar moment is `tau_y = r_x * F_z - r_z * F_x`. Gravity
acts through the center of mass and therefore creates no moment. Equations of
motion are

```text
m * [xddot, zddot] = F_thrust_world + [0, -m*g]
I * thetaddot = tau_y
```

The six-dimensional physical state is `x = [x, z, vx, vz, theta, omega]`; its
ordering is unchanged. The two actual propulsion inputs are `u = [T, alpha]`.
The reusable
`physics.evaluate_dynamics(state, control, vehicle, gravity)` function returns
the state derivative, world thrust, net world force, and COM torque without
calling any controller. The integrated equations are `xdot = vx`, `zdot = vz`,
`vxdot = ax`, `vzdot = az`, `thetadot = omega`, and `omegadot = tau_y / I`.

The simulation keeps actuator states separately from the six physical states.
Its integration state appends `[thrust_state, gimbal_angle_state,
gimbal_angular_velocity_state]`; actual thrust and gimbal angle supplied to the
physical model are calculated from those states and the desired command. The
shared `actuators.evaluate_actuator_dynamics` implements thrust lag/clipping
and gimbal lag, rate, and acceleration behavior. `SimulationResult.actuator_state`
exposes the three actuator values consistently, including when a channel is
configured as instantaneous.

## Stage 1 3D rigid-body model

The 3D extension uses right-handed body and world axes `(x,y,z)`, with world
`+z` up and gravity along world `-z`. The quaternion is scalar-first
`[w,x,y,z]` and rotates body-frame vectors into world coordinates. Body angular
velocity is expressed in body axes. The 13-state order is
`[position_world(3), velocity_world(3), quaternion_wxyz, angular_velocity_body(3)]`;
the control order is exactly `[thrust, gimbal_1, gimbal_2]`.
The physical ground is the world plane `z=0`; body and propeller geometry are
constrained to remain at or above it. Contact removes only inward normal
velocity using an inelastic impulse and has no bounce or friction. The
collision solver checks contact after velocity- and angular-rate-limited RK4
substeps, and projects any integration penetration back to the plane. Ground
contact geometry is invariant to world x/y translation and uses the configured
body orientation, dimensions, and propeller disk radius.

The gimbal is a nested pair of orthogonal axes with
`R_gimbal = R_y(alpha) R_x(beta)`. Positive first-axis angle preserves the
legacy convention by redirecting nominal body `+z` thrust toward body `+x`;
positive second-axis angle redirects it toward body `-y`. Body orientation
uses the standard right-handed Z-Y-X Euler convention for display, so the
legacy 2D positive counter-clockwise angle in the `x-z` plane corresponds to
negative right-handed pitch about body `+y`.

The single thrust force is applied at the configured body-frame propeller
point (the gimbal pivot/force origin), and its moment is calculated as
`(propeller_point - center_of_mass) × thrust_body`. With the current default
mount `(0,0,-0.20) m`, COM `(0,0,0)`, and upright thrust along `+z`, the force
line passes through the COM and generates zero moment. Gimbaling produces
moments only through the actual nonzero cross product; no extra control torque
is invented. The 3D cuboid geometry is `(0.11,0.11,0.30) m`; the preserved
propeller force point is 0.05 m below its lower face, representing the external
gimbal/propeller assembly. The propeller disk radius defaults to `0.11 m` and
is configurable as `VehicleParameters3D.propeller_radius_m`; it is used by
both contact geometry and replay. The cuboid inertia estimate assumes its COM is at
the body origin; an offset COM therefore requires an explicitly supplied
inertia tensor.
The 3D default inertia is the uniform-cuboid estimate
`diag(0.0085083, 0.0085083, 0.0020167) kg·m²`; callers may supply any symmetric
positive-definite 3×3 body inertia tensor.

Rotational dynamics use
`I*omega_dot = torque_body - omega_body × (I*omega_body)`. Quaternion
kinematics use body angular velocity and normalize the quaternion for rotations
and at integrated output samples. Propeller reaction torque is treated as exactly counteracted for now, as
requested; no independent yaw actuator is introduced. Yaw therefore has no
direct restoring control in this Stage 1 model. `integrate_free_flight_3d`
provides adaptive fixed-command integration with ground contact.
`run_simulation_3d` advances the controlled plant and actuators together at
controller sample times, with the same ground constraint.

`SimulationConfig3D` defaults to an 8 s run, 0.05 s NMPC sampling, 0.01 s LQR
sampling, 0.005 s maximum integration substeps, and 9.81 m/s² gravity. Its
initial physical state is position `(0.04,-0.03,0.98) m`, velocity
`(0.03,-0.02,0.04) m/s`, Euler attitude `(0.015,-0.025,0.05) rad`, and body
rate `(0.01,-0.01,0.005) rad/s`. The default reference is a stationary identity
attitude at `(0,0,1) m`; initial actuator values are
`(9.81 N, 0, 0, 0, 0)` for thrust, gimbal angles, and gimbal rates.
The default 3D vehicle is 1 kg with body dimensions `(0.11,0.11,0.30) m` and
propeller radius `0.11 m`; the two gimbal limits are ±15 degrees, each with a
0.05 s response lag, 270 deg/s velocity limit, and 720 deg/s² acceleration
limit. Controller prediction defaults
are a six-step horizon, two-step control hold, and eight optimizer iterations.

The 3D actuator model integrates thrust, both gimbal angles, and both gimbal
angular rates. Its default per-axis limits are 270 deg/s velocity and
720 deg/s² acceleration, with ±15 deg travel, 0.05 s gimbal response lag,
0.10 s thrust lag, and 20 N maximum thrust. The initial actuator state includes
the two gimbal rates. Requested controller commands, conditioned delivered
commands, actual actuator positions, and actual rates are recorded separately.

## Stage 2 3D sensors

`SensorConfig3D` and `SensorSuite3D` add independently configured 3-axis
position, velocity, accelerometer, attitude, and gyroscope channels, plus
thrust, two-axis gimbal, and two-axis gimbal-rate encoder channels. Each channel
supports seeded noise, sample frequency, and latency; position, velocity,
accelerometer, attitude, and gyro channels also support per-axis bias and
random-walk drift. Gimbal angle encoders support per-axis quantization.

Call `SensorSuite3D.measure(time_s, physical_state, actuator_state,
specific_force_body_m_s2)` with the 13-state Stage 1 state and actuator order
`[thrust, gimbal_1, gimbal_2, rate_1, rate_2]`. The physical state returned by
the measurement contains sensor position and velocity, attitude as a normalized
body-to-world quaternion, and body-frame gyro readings. Accelerometer values
are returned separately as body-frame specific force (gravity excluded), so
free fall reads zero in the ideal case. Attitude sensor noise, bias, and
resolution are applied to Z-Y-X Euler measurement components before conversion
back to a quaternion. `physical_sample_time_s` records the position, velocity,
attitude, gyro, and accelerometer sample times; `actuator_sample_time_s` uses
the actuator-state order. A fixed `random_seed` reproduces each independent
channel's noise and drift sequences.

`SensorConfig` and `SensorSuite` retain their existing planar dimensions and
behavior. The Stage 6 runner samples `SensorSuite3D` and supplies those
measurements to its controllers. There is no 3D state estimator in this stage.

## Stage 3 3D LQR

`ActuatorParameters3D` and `evaluate_actuator_dynamics_3d` define one bounded
thrust channel and two bounded gimbal channels. Both gimbal axes have separate
travel, response lag, velocity, acceleration, deadband, and command-resolution
settings. The default acceleration and velocity limits are 720 deg/s² and
270 deg/s. Deadband and position resolution default to zero. A command inside
the deadband is delivered as neutral; other gimbal commands are rounded to
the configured position increment and clipped to the physical stops. The
actuator state then follows acceleration and velocity limits continuously.

`design_lqr_3d` linearizes in the 15-state coordinate order
`[position_world(3), velocity_world(3), right attitude-error rotation_vector(3),
angular_velocity_body(3), actual_thrust, actual_gimbal_angles(2)]`.
Attitude error is a three-component rotation vector relative to the operating
quaternion, avoiding the redundant fourth quaternion coordinate in the Riccati
problem. The command order remains `[thrust, gimbal_1, gimbal_2]`. `Q` is
15×15 and `R` is 3×3. `LQRController3D.command` accepts the physical 13-state,
actual actuator state `[thrust, gimbal_1, gimbal_2]`, and either a complete
13-state reference or the legacy world-position-only reference. Pass measured
or estimated state values; the controller has no connection to simulation
ground truth.

The default upright hover is `T = mass * gravity`, with zero gimbal angles.
For the default propulsion point directly below the center of mass, the thrust
line has no yaw moment. The computed controllability rank is 13/15: yaw angle
and yaw rate are neutral, uncontrollable modes, not stabilized modes. LQR
therefore designs feedback on the controllable subspace and reports those
neutral modes; `Q` must not penalize an uncontrollable direction. This is a
physical limitation of the selected model, not an omitted controller channel.
The rank calculation uses normalized state/input coordinates and a scaled time
coordinate to keep the fast actuator poles from dominating the numerical
controllability matrix.
The validated nonlinear small-perturbation case stabilizes position, roll,
pitch, and their rates while preserving the initial yaw. Stage 6 connects the
controller to the 3D simulation runner.

## Stage 4 3D NMPC

`NonlinearMPCController3D` predicts the 13-state quaternion plant together
with actual thrust and both actual gimbal angles (16 states total). At each
prediction step, RK4 integrates the same `evaluate_dynamics_3d` physics and
`evaluate_actuator_dynamics_3d` response used elsewhere. The optimizer chooses
only `[thrust_target, gimbal_1_target, gimbal_2_target]`; actuator limits,
gimbal slew rates, rigid-body inertia coupling, and the actual thrust lever arm
remain in the prediction model. It uses bounded L-BFGS-B and a shifted
receding-horizon warm start. To reduce decision variables, the default six
prediction steps use two-step move blocking (three or four knots as the
receding horizon phase advances); `control_hold_steps` is configurable.

The tracking cost uses world-frame position and velocity error, a shortest-path
quaternion rotation-vector error, body angular-velocity error, actuator-state
error, and command/command-change regularization. It does not subtract
quaternion components or use Euler-angle differences. `NMPCWeights3D` allows
per-axis tuning; yaw and yaw-rate weights default to zero because the default
mount cannot control yaw. Supply either one 13-state reference (held across the
horizon) or a matrix with one 13-state reference per prediction step.
`ReferenceState3D` provides named position, velocity, scalar-first
body-to-world quaternion, and body angular-velocity fields. Callers pass
measured or estimated physical and actuator states; the controller does not
read plant ground truth. Optimization success, message, iteration/function
evaluation counts, and objective are exposed on the controller. An already
optimal equilibrium warm start is recognized without invoking the optimizer.

The 3D prediction model is used by `run_simulation_3d` in Stage 6. The planar
`main.py` path remains unchanged unless `--3d` is selected.

## Stage 5 3D NMPC-to-LQR handoff

`HybridNMPCController3D` wraps the 3D NMPC and LQR controllers without changing
the planar hybrid controller. It checks that both controllers share the same
vehicle, gravity, hover attitude/state, actuator model, and equilibrium
command. The handoff qualifies each position and velocity axis independently,
the quaternion attitude error, body angular rates, airborne clearance, thrust,
both gimbal positions, and both gimbal rates for a configurable number of
consecutive updates. A failed gate resets qualification.

The update API accepts measured/estimated 13-state physical and three-state
actuator inputs. Optional separate handoff observations allow independent
qualification; diagnostics identify their source (ground truth, estimate, or
sensor measurement). When gimbal rates are not
provided, they are estimated from the current actuator positions, the last
NMPC target, and the configured first-order actuator model. If clearance is
not supplied, the controller estimates it against the world z=0 ground plane
using the same oriented body and gimbaled propeller-disk geometry as the
physical contact solver.

After qualification, the first LQR update reproduces the last NMPC command
exactly, then blends toward LQR over the configured number of updates. The
hybrid controller is for static hover references: nonzero reference velocity
or angular rate and a reference attitude different from the LQR equilibrium
are rejected, since the current LQR does not track those quantities. Attitude
qualification uses the controllable roll/pitch components of the quaternion
error; yaw error is separately reported and constrained to a configurable
operating envelope because the default single-propeller model cannot actively
stabilize yaw. Yaw angular rate also remains gated to avoid handing control
over during an ongoing spin.

The handoff is used by the Stage 6 controlled 3D simulation; the 2D default
runner and its outputs remain unchanged.

## Stage 6 3D simulation, evaluation, and visualization

Run the additive 3D path with:

```powershell
python main.py --3d
```

`run_simulation_3d` samples `SensorSuite3D`, passes its measured physical and
actuator state to the selected controller, and advances the six-degree-of-
freedom plant and three actuators together with RK4 and collision-limited
substeps. Contact applies an inelastic, frictionless normal impulse, so the
vehicle cannot pass through z=0 or bounce off it. The default demo keeps NMPC
at 50 ms and updates LQR at 10 ms after handoff; the hybrid runner requires the
LQR period to evenly subdivide the NMPC period. Non-hover references remain on
full-state NMPC. Commands are held between updates, and evaluation counts only
actual controller updates. The result retains true state, reference, measured
state, actual and commanded thrust/gimbal values, controller mode, net force,
and body torque in separate histories. The default 2D `main.py` execution
remains the same.

`evaluate_simulation_3d` reports per-axis and vector position/velocity RMSE,
quaternion attitude error, maximum body angular speed, and NMPC-to-LQR handoff
time. `plot_results_3d` displays 3-axis position, velocity, Euler attitude,
angular rates, thrust, gimbal angles, and controller phases.
`plot_trajectory_3d` overlays actual and reference paths.
`animate_simulation_3d` replays the cuboid body, gimbal/propeller ring, thrust
direction arrow opposite the applied thrust, center-of-mass marker,
ground plane, actual/reference trajectories, controller mode, and live state
values. The default 3D demo selects the named `mild` profile; its sensor and
actuator settings are recorded in the CSV metadata. Select or customize
`simulation_profile_3d("ideal"|"mild", **overrides)` in `parameters.py`.
The 3D CSV export preserves quaternion attitude and includes derived Euler
angles, references, measurements, actuators, commands, forces, torques, and
controller mode sampled at 30 Hz.

The controlled 3D runner does not include a 3D EKF or a live LQR continuation
after the recorded run. Sensor noise can be configured through
`SensorConfig3D`; the default demo uses the 3D mild translation of the planar
mild profile (10 mm position noise, 20 mm/s velocity noise, 0.3 deg attitude
noise, 10 mrad/s gyro noise with 5 mrad/s bias, plus the matching planar
sample rates and delays). The original 2D
simulation, CSV schema, graphing, and playback remain available without the
`--3d` option.

## References, operating points, and controllability

`ReferenceState` stores the desired six values in the same order as the
physical state. `stationary_reference` constructs a fixed position/altitude
and body angle; `constant_reference` wraps it as a time function, and
`linear_reference` interpolates between two states (using the shortest angular
path for attitude). It is a simple reference generator, not a dynamically
feasible trajectory planner. A reference is separate
from the simulated state and may be supplied as `SimulationConfig`'s
`reference_trajectory` callable.

Arbitrary references are not guaranteed physically achievable. For example,
a stationary hover at the origin with an upright body and vertical propulsion
point is an equilibrium for `T=m*g, alpha=0`; requesting a nonzero attitude
while also requiring zero translational acceleration may not be an equilibrium
for this vehicle geometry. `analyze_operating_point` reports the residual
`||f(x,u)||inf` and does not infer equilibrium from the configured initial
state.

`control_analysis.linearize_dynamics` preserves the six-state physical-only
API. The general `linearize_system` and `augmented_dynamics.linearize_augmented_dynamics`
support arbitrary state and input dimensions. They use central finite
differences with per-coordinate perturbations
`eps**(1/3)*max(1,abs(value))` in double precision, switching to one-sided
differences at declared physical bounds. The approximation is
`delta_x_dot = A*delta_x + B*delta_u`.

The controllability matrix is `[B, A*B, ..., A^(n-1)*B]`. Its rank is computed
from singular values with tolerance `max(matrix_shape)*machine_epsilon*s_max`
unless overridden. Reports include state dimension, numerical rank,
condition number, and a conditioning warning. Full rank is only a local
linearized result; it proves neither global controllability nor successful
flight. A rank-deficient or ill-conditioned result remains visible to the
caller.

## LQR and comparison

`lqr.design_lqr(vehicle, equilibrium_state, equilibrium_input, Q, R)` remains
available for comparison and designs the original six-state ideal-actuator
controller. `lqr.design_augmented_lqr` accepts the physical equilibrium,
actuator equilibrium `[actual_thrust, actual_gimbal_angle, gimbal_rate]`,
equilibrium command `[desired_thrust, desired_gimbal_angle]`, weights, and the
simulation actuator configuration. It builds the controller state from the
physical state plus only dynamic actuator states, verifies the augmented
equilibrium, linearizes it, reports controllability, and solves SciPy's
continuous algebraic Riccati equation. Instantaneous actuators remain
algebraic, so the all-ideal configuration reduces to the original six-state
model. `Q` must be symmetric positive-semidefinite and match the augmented
state dimension; `R` must be symmetric positive-definite and 2x2.

The actuator-aware controller applies
`u_command = u_eq - K*(x_augmented - x_augmented_reference)`, retaining the
equilibrium command offset. For static references, the physical reference
occupies the first six coordinates and actuator targets remain at their
equilibrium. The legacy `design_lqr` still applies the corresponding
six-state law. A moving or non-equilibrium reference is a local tracking
approximation and has no trajectory feed-forward term.

For the legacy six-state design, `Q` is 6x6; actuator-aware designs require an
`n x n` Q for their augmented dimension. `R` is symmetric positive-definite
(2x2). Optional `input_limits` are
`((T_min,T_max),(alpha_min,alpha_max))`; the controller clips commands to these
limits. The simulation also clips thrust commands to `minimum_thrust_n` and
`maximum_thrust_n`, then models the actual thrust with a first-order lag set by
`thrust_response_lag_s`. Gimbal angle follows its command with a first-order
lag set by `gimbal_actuator_lag_s`, capped at
`maximum_gimbal_angular_velocity_rad_s` and
`maximum_gimbal_angular_acceleration_rad_s2`. A zero lag disables that lag;
infinite maximum rate or acceleration disables the corresponding limit.
`minimum_gimbal_angle_rad` and `maximum_gimbal_angle_rad` set physical hard
stops. `gimbal_position_resolution_rad` rounds the commanded angle to the
actuator's angular positioning increment, while `gimbal_deadband_rad` ignores
commands whose magnitude is smaller than the configured neutral deadband.
These settings are independent and default to no quantization, no deadband,
and unbounded travel. They model command/positioning behavior, not random
perturbations to the simulated angle. Actual gimbal motion remains determined
by the configured lag, slew-rate, and acceleration dynamics.
`SimulationConfig.sensor_config` separately configures each measurement
channel's noise standard deviation, resolution, update frequency, and latency.
Gyroscope bias and random-walk drift have independent settings; encoder and
position channels use their own scales and rates. A fixed `random_seed` makes
noise sequences repeatable. `SimulationResult.state` remains physical
ground-truth history, while `measured_state` and `measured_actuator_state`
record the sensor outputs supplied to feedback controllers.
Set `SimulationConfig.estimator_config.enabled=True` to enable the EKF. Its
nominal prediction combines the configured vehicle/actuator model with each
new sensor sample; its covariance accounts for configured measurement noise,
quantization, process noise, and gyro-bias drift. Controller estimates are
available separately as `estimated_state` and `estimated_actuator_state`.
The estimator is off by default, so ideal runs retain their original
controller path and cost.
`DisturbanceConfig` independently enables constant, periodic, and seeded
stochastic world-frame forces and body torques. They are added to the physical
equations (not to plotted positions). `ModelMismatchConfig` optionally changes
the actual plant's mass, inertia, thrust effectiveness, COM location, and
linear/angular damping while leaving the nominal `VehicleParameters` used for
controller design unchanged. `SimulationResult` exposes disturbance histories
and both nominal and actual vehicle parameters.
Use `parameters.simulation_profile("ideal"|"mild"|"moderate"|"strong")` to
start from repeatable presets; all actuator, sensor, estimator, disturbance,
and mismatch settings can be overridden independently. The presets are
experiment starting points, not claims that one strength is universally more
realistic.

Imperfection settings use SI units:

- Gimbal resolution/deadband/stops are radians; actuator lag is seconds;
  angular rate and acceleration limits are rad/s and rad/s². The corresponding
  optional `ModelMismatchConfig.actual_*` actuator values override the
  controller's nominal actuator model only in the physical simulation.
- Sensor noise standard deviations and quantization steps use each channel's
  measurement units (m, m/s, rad, rad/s, or N). Update frequencies are Hz and
  latency is seconds. Gyroscope bias is rad/s; its drift standard deviation is
  rad/s/√s. Seeds are non-negative integers.
- Disturbance forces and their standard deviations are N in world `(x,z)`;
  torques are N·m; periodic force/torque periods are seconds, and stochastic
  update frequency is Hz.
- Mass, inertia, and thrust scales are dimensionless multipliers. COM offsets
  are body-frame metres; translational and rotational damping are N·s/m and
  N·m·s/rad. These actual-plant changes do not alter the nominal vehicle used
  to design controllers.

Defaults preserve the previous ideal-actuator behavior. Actuator saturation is
not part of the Riccati design and removes the standard unconstrained LQR
guarantee. Thrust is never replaced with an independent vertical/horizontal
command.
The actuator starts at the configured thrust value (clamped to its limits) and
at neutral gimbal angle; subsequent commands drive it from that initial state.

## Nonlinear model-predictive control

`nmpc.NonlinearMPCController` implements the existing controller command
interface and predicts the full nine-state augmented plant. Each candidate
sequence is simulated with RK4 using
`augmented_dynamics.evaluate_augmented_dynamics`, so nonlinear thrust
direction, propulsion torque, thrust lag, gimbal lag, and gimbal rate and
acceleration limits are included in the prediction. Thrust and gimbal command
bounds are enforced by the optimizer. The default replanning period is 0.05 s
with a 16-step (0.8 s) horizon; each optimized first command is held until the
next update. The prior sequence is shifted forward to warm-start the next
optimization. NMPC is more computationally expensive than LQR and does not
provide a global stability guarantee, so performance is evaluated from the
actual nonlinear simulation history.

The example's `main.py` creates NMPC around upright hover
`x_eq=[0,0,0,0,0,0]`, actual actuator equilibrium `[m*g,0,0]`, and command
`u_eq=[m*g,0]`. Edit its input limits, desired state, and initial state to
explore responses. `lqr.design_augmented_lqr` remains available for LQR
comparisons. `run_simulation(vehicle, config)` also supports fixed-input runs
without a controller.
Simulation results include actual/reference states, wrapped state error,
`[T,alpha]` inputs, deviation from the nominal equilibrium input (the LQR
design input or upright hover `[m*g,0]` for other runs), net force, net torque,
and LQR diagnostics when applicable.

The hybrid example permits NMPC-to-LQR handoff only after five consecutive
NMPC updates satisfy all hover checks using the actual simulated vehicle state:
each position axis must be within 0.05 m of its reference, each velocity axis
within 0.16 m/s, attitude within 5 degrees, angular rate within 0.15 rad/s,
ground clearance above 0.01 m, and actual thrust/gimbal/rate within 0.5 N,
1 degree, and 0.1 rad/s of the LQR actuator equilibrium. A timeout does not
force a successful handoff; the run reports the last rejected check and its
individual conditions. These limits are constructor options on
`HybridNMPCController`.

## Parameters and example

Set the six `INITIAL_*` values near the top of `main.py` to configure the
vehicle's initial state. They match the model's state ordering
`[x, z, vx, vz, theta, omega]`:

- `INITIAL_X_M` and `INITIAL_Z_M`: starting center-of-mass position in world
  coordinates, in metres. World `x` points right and world `z` points up.
- `INITIAL_VX_M_S` and `INITIAL_VZ_M_S`: starting world-coordinate velocity
  components, in metres per second.
- `INITIAL_BODY_ANGLE_DEG`: starting body angle in degrees. `0` is upright,
  with the center of mass above the propulsion point; positive angles are
  counter-clockwise. `main.py` converts it to radians for the simulation.
- `INITIAL_ANGULAR_VELOCITY_DEG_S`: starting angular velocity in degrees per
  second, converted to radians per second before simulation.

For example, to start 2 m to the right, 5 m high, moving right at 1 m/s and
down at 0.5 m/s, with a 10-degree counter-clockwise tilt and a 2-degree/s
counter-clockwise rotation, set the six values to `(2, 5, 1, -0.5, 10, 2)`
respectively. These are initial conditions, not target values. Change
the `DESIRED_*` values to configure the six-component reference state in the
same order and units. Since `main.py` wraps this in a constant reference, it is
the target throughout the run, not a terminal-only constraint. The configured
controller calculates thrust magnitude and gimbal angle from the state and
reference; NMPC plans those commands over its finite prediction horizon.

`GIMBAL_HARD_STOP_DEG` sets a symmetric mechanical command limit: for example,
`30.0` limits the gimbal command to `-30°` through `+30°`. The value is
converted to radians and applied as the controller's gimbal input bounds.
`MINIMUM_THRUST_N` and `MAXIMUM_THRUST_N` bound thrust;
`MAXIMUM_GIMBAL_ANGULAR_VELOCITY_DEG_S` sets the gimbal's maximum slew rate;
`MAXIMUM_GIMBAL_ANGULAR_ACCELERATION_DEG_S2` sets its maximum angular
acceleration;
`GIMBAL_ACTUATOR_LAG_S` and `THRUST_RESPONSE_LAG_S` configure the actuator
response times. The angular rate is converted to radians per second for the
simulation. Command limits and actuator dynamics are applied separately:
commands clip at the hard stops, while actual gimbal motion and thrust respond
over time.

Other physical and integration properties are configurable in
`VehicleParameters` and `SimulationConfig`: mass, moment of inertia, center of
mass, propulsion point, initial position/velocity, thrust, gravity, duration,
output spacing, and integration tolerances.
`body_dimensions_body_m` sets the rectangle's `(x, z)` dimensions for playback.
Both the center of mass and propulsion point must be inside the body rectangle;
invalid configurations are rejected.
Body-point coordinates are relative to an arbitrary body reference origin;
the propulsion moment arm is calculated relative to the configured COM.
The playback uses a 1/30-second timer, interpolates the integrated result to
those frame times, follows the center of mass, and scales the drawn thrust
arrow by 0.05 m per newton; the actual thrust vector magnitude and components
are shown in the readout.

## Assumptions and limitations

- This is a 2D rigid body with one rotational degree of freedom and constant
  mass and moment of inertia about the center of mass.
- Gravity is uniform and points in world `-z`.
- Fixed-input runs hold their actuator commands constant; actual thrust and
  gimbal angle follow those commands subject to configured limits and actuator
  dynamics. LQR feedback is evaluated continuously by the ODE solver. NMPC
  replans at its configured sample period and holds each optimized command
  between updates.
- LQR linearizes actuator dynamics locally around an unsaturated equilibrium.
  Thrust clipping, gimbal rate/acceleration clipping, and mechanical command
  limits remain nonlinear constraints outside the Riccati design. Their local
  derivatives are meaningful only away from switching/saturation boundaries;
  zero-lag gimbals with finite motion limits are rejected for local LQR design.
  An ill-conditioned controllability diagnostic is emitted as a runtime
  warning, and rank-deficient augmented models are rejected.
- NMPC predicts with the same nonlinear actuator model and enforces command
  bounds in its finite-horizon optimization. Its numerical optimizer can stop
  at its iteration limit and its finite prediction horizon provides no global
  stability proof; simulation metrics remain the measure of performance.
- The planar model has no drag, lift, wind, friction, or other aerodynamic
  force. Its ground plane uses ideal inelastic contact; the 3D model uses the
  same no-bounce, frictionless contact convention.
- The propulsion force is applied at a fixed point on the body. Propeller
  reaction torque and gyroscopic effects are omitted.
- These simplified models are for learning and investigating the equations,
  not flight prediction or hardware control.
