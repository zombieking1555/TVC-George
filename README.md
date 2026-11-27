# Gimbaled Single-Propeller Drone: 2D Physics Model

The project retains its Version 0.1 planar rigid-body model and adds
experimental state-space analysis and model-based LQR control. Fixed-input
simulation remains available, while the example and playback use LQR, which
can vary thrust magnitude and gimbal angle. Simulated thrust and gimbal
actuators enforce thrust bounds, a gimbal slew-rate limit, and configurable
first-order response lags.

## Setup and run

Use Python 3.10 or newer. From this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

The program runs an LQR simulation, prints operating-point diagnostics, and
opens state, trajectory, and control plots followed by 30-frame-per-second LQR
playback. Each run also writes a timestamped CSV to `simulation_data/`. Its
commented header lists the desired-state, initial-state, and actuator settings
from `main.py`, followed by time and all six physical state fields sampled at
30 Hz. Simulation-generated CSVs also append actual thrust, actual gimbal
angle, and gimbal angular velocity. For tests:

```powershell
python -m unittest discover -s tests -v
```

## Project structure

- `main.py` configures and runs the LQR simulation and playback.
- `parameters.py` defines SI-unit vehicle properties, initial conditions, and
  simulation inputs.
- `controller.py` defines angle wrapping and the state-feedback controller
  protocol.
- `actuators.py` shares actuator response equations between simulation and
  control analysis.
- `physics.py` evaluates the controller-independent nonlinear model
  `xdot=f(x,u)`, forces, and torque.
- `references.py` defines static reference states and time-varying reference
  helpers.
- `control_analysis.py` computes equilibria residuals, numerical linearization,
  and controllability diagnostics.
- `augmented_dynamics.py` combines physical and actuator-state derivatives
  without coupling them to a controller.
- `lqr.py` designs continuous-time LQR state feedback around an explicitly
  supplied physical or actuator-aware equilibrium.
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
Defaults preserve the previous ideal-actuator behavior. Actuator saturation is
not part of the Riccati design and removes the standard unconstrained LQR
guarantee. Thrust is never replaced with an independent vertical/horizontal
command.
The actuator starts at the configured thrust value (clamped to its limits) and
at neutral gimbal angle; subsequent commands drive it from that initial state.

The example's `main.py` creates the actuator-aware LQR design around upright hover
`x_eq=[0,0,0,0,0,0]`, actual actuator equilibrium `[m*g,0,0]`, and command
`u_eq=[m*g,0]`. Edit its Q/R matrices, input limits, desired state, and initial
state to explore responses. Call
`run_simulation(vehicle, config)` with `config.controller=lqr` for LQR, or
without a controller for fixed inputs.
Simulation results include actual/reference states, wrapped state error,
`[T,alpha]` inputs, deviation from the nominal equilibrium input (the LQR
design input or upright hover `[m*g,0]` for other runs), net force, net torque,
and LQR diagnostics when applicable.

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
the target throughout the run, not a terminal-only constraint. The LQR
calculates thrust magnitude and gimbal angle from the difference between the
current state and this reference, around its configured hover equilibrium.

`GIMBAL_HARD_STOP_DEG` sets a symmetric mechanical command limit: for example,
`30.0` limits the LQR gimbal command to `-30°` through `+30°`. The value is
converted to radians and applied as the gimbal input bounds in the LQR
controller. `MINIMUM_THRUST_N` and `MAXIMUM_THRUST_N` bound thrust;
`MAXIMUM_GIMBAL_ANGULAR_VELOCITY_DEG_S` sets the gimbal's maximum slew rate;
`MAXIMUM_GIMBAL_ANGULAR_ACCELERATION_DEG_S2` sets its maximum angular
acceleration;
`GIMBAL_ACTUATOR_LAG_S` and `THRUST_RESPONSE_LAG_S` configure the actuator
response times. The angular rate is converted to radians per second for the
simulation. LQR command limits and actuator dynamics are applied separately:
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
  dynamics. LQR commands are subject to both controller input limits and the
  simulated actuator response.
- LQR linearizes actuator dynamics locally around an unsaturated equilibrium.
  Thrust clipping, gimbal rate/acceleration clipping, and mechanical command
  limits remain nonlinear constraints outside the Riccati design. Their local
  derivatives are meaningful only away from switching/saturation boundaries;
  zero-lag gimbals with finite motion limits are rejected for local LQR design.
  An ill-conditioned controllability diagnostic is emitted as a runtime
  warning, and rank-deficient augmented models are rejected.
- There is no drag, lift, wind, ground contact, collision, or other
  aerodynamic or environmental force.
- The propulsion force is applied at a fixed point on the body. Propeller
  reaction torque and gyroscopic effects are omitted.
- This model is for learning and investigating the simplified equations, not
  flight prediction or hardware control. PyVista and 3D six-degree-of-freedom
  dynamics are intentionally deferred.
