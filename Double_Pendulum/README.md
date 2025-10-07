# Double Pendulum Simulation

This project demonstrates the chaotic motion of a planar double pendulum using
Lagrangian mechanics.  The equations of motion are derived from the
Euler-Lagrange equations and solved numerically with a fixed step
fourth-order Runge-Kutta (RK4) method.  The script can be executed directly to
visualize the pendulum or imported as a module.

## How it works

1. **Model definition** – The kinetic and potential energies of both bobs are
   combined to form the Lagrangian, from which the Euler-Lagrange equations are
   derived.  The state vector uses the absolute angles and angular velocities
   of each rod.
2. **Numerical integration** – The resulting coupled, nonlinear equations are
   integrated using RK4 for clarity and stability.
3. **Visualisation** – Matplotlib animates the simulated angles, displaying the
   rods, bobs, and a short trail of the second bob to highlight chaotic
   behaviour.

## Requirements

- `numpy`
- `matplotlib`

Both dependencies are commonly available in scientific Python distributions.

## Usage

Run the script directly to see a default animation:

```bash
python double_pendulum.py
```

To customise the physical parameters or initial conditions, import the module
and call `simulate_double_pendulum`:

```python
from double_pendulum import PendulumParameters, simulate_double_pendulum

params = PendulumParameters(length1=1.2, length2=1.0, mass1=1.0, mass2=1.2)
initial_state = [1.5, 0.0, -0.5, 0.0]  # [theta1, omega1, theta2, omega2]
times, states = simulate_double_pendulum(params, initial_state, duration=10.0, time_step=0.01)
```

The resulting `states` array contains the angles and angular velocities for
both pendulums at each time step.
