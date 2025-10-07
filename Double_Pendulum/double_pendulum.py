"""Double pendulum simulation using Lagrangian mechanics.

This module simulates the motion of a planar double pendulum by applying the
Euler-Lagrange equations.  The resulting ordinary differential equations are
integrated with a classic fourth-order Runge-Kutta (RK4) scheme to produce the
angles and angular velocities of both bobs over time.  The script can be run
directly to display an animation of the motion or imported as a module to use
``simulate_double_pendulum`` in other projects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation


@dataclass
class PendulumParameters:
    """Physical properties of the double pendulum system."""

    length1: float
    length2: float
    mass1: float
    mass2: float
    gravity: float = 9.81

    def __post_init__(self) -> None:
        if self.length1 <= 0 or self.length2 <= 0:
            raise ValueError("Pendulum lengths must be positive.")
        if self.mass1 <= 0 or self.mass2 <= 0:
            raise ValueError("Pendulum masses must be positive.")
        if self.gravity <= 0:
            raise ValueError("Gravity must be positive.")


def double_pendulum_equations(
    t: float, state: np.ndarray, params: PendulumParameters
) -> np.ndarray:
    """Return time derivatives for the double pendulum state.

    The state vector is ``[theta1, omega1, theta2, omega2]`` where ``theta``
    denotes the absolute angle from the vertical and ``omega`` is the angular
    velocity.  The equations are derived from the Lagrangian of the double
    pendulum where kinetic and potential energies are

    .. math::

        T = \frac{1}{2} m_1 L_1^2 \omega_1^2 + \frac{1}{2} m_2 (L_1^2 \omega_1^2
            + L_2^2 \omega_2^2 + 2 L_1 L_2 \omega_1 \omega_2 \cos(\theta_1 - \theta_2)),

        V = - (m_1 + m_2) g L_1 \cos \theta_1 - m_2 g L_2 \cos \theta_2.

    Differentiating the Euler-Lagrange equations gives the following system of
    first order ODEs.
    """

    theta1, omega1, theta2, omega2 = state

    delta = theta2 - theta1
    m1 = params.mass1
    m2 = params.mass2
    L1 = params.length1
    L2 = params.length2
    g = params.gravity

    sin_delta = np.sin(delta)
    cos_delta = np.cos(delta)

    denom1 = (m1 + m2) * L1 - m2 * L1 * cos_delta * cos_delta
    denom2 = (L2 / L1) * denom1

    theta1_dot = omega1
    theta2_dot = omega2

    omega1_dot = (
        m2 * L1 * omega1 * omega1 * sin_delta * cos_delta
        + m2 * g * np.sin(theta2) * cos_delta
        + m2 * L2 * omega2 * omega2 * sin_delta
        - (m1 + m2) * g * np.sin(theta1)
    ) / denom1

    omega2_dot = (
        -m2 * L2 * omega2 * omega2 * sin_delta * cos_delta
        + (m1 + m2)
        * (
            g * np.sin(theta1) * cos_delta
            - L1 * omega1 * omega1 * sin_delta
            - g * np.sin(theta2)
        )
    ) / denom2

    return np.array([theta1_dot, omega1_dot, theta2_dot, omega2_dot], dtype=float)


DerivativeFunction = Callable[[float, np.ndarray, PendulumParameters], np.ndarray]


def rk4_step(
    func: DerivativeFunction,
    t: float,
    state: np.ndarray,
    dt: float,
    params: PendulumParameters,
) -> np.ndarray:
    """Advance the system by one RK4 step."""

    k1 = func(t, state, params)
    k2 = func(t + 0.5 * dt, state + 0.5 * dt * k1, params)
    k3 = func(t + 0.5 * dt, state + 0.5 * dt * k2, params)
    k4 = func(t + dt, state + dt * k3, params)

    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate_double_pendulum(
    params: PendulumParameters,
    initial_state: Iterable[float],
    duration: float,
    time_step: float,
    derivative_func: DerivativeFunction = double_pendulum_equations,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate the double pendulum motion.

    Returns
    -------
    times, states
        ``times`` contains the simulation timestamps, while ``states`` is an
        array with shape ``(len(times), 4)`` storing ``theta1, omega1, theta2,
        omega2`` at each time.  The integration uses a fixed time step RK4
        scheme for determinism and clarity.
    """

    if duration <= 0:
        raise ValueError("Simulation duration must be positive.")
    if time_step <= 0:
        raise ValueError("Time step must be positive.")

    initial_state = np.asarray(initial_state, dtype=float)
    if initial_state.shape != (4,):
        raise ValueError("Initial state must contain four elements.")

    steps = int(np.ceil(duration / time_step)) + 1
    times = np.linspace(0.0, time_step * (steps - 1), steps)
    states = np.empty((steps, 4), dtype=float)
    states[0] = initial_state

    state = initial_state.copy()
    t = 0.0
    for i in range(1, steps):
        state = rk4_step(derivative_func, t, state, time_step, params)
        states[i] = state
        t += time_step

    return times, states


def animate_simulation(
    times: np.ndarray,
    states: np.ndarray,
    params: PendulumParameters,
    trail: int = 100,
) -> None:
    """Create a matplotlib animation of the simulated motion."""

    theta1 = states[:, 0]
    theta2 = states[:, 2]

    x1 = params.length1 * np.sin(theta1)
    y1 = -params.length1 * np.cos(theta1)

    x2 = x1 + params.length2 * np.sin(theta2)
    y2 = y1 - params.length2 * np.cos(theta2)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-params.length1 - params.length2, params.length1 + params.length2)
    ax.set_ylim(-params.length1 - params.length2, params.length1 + params.length2)
    ax.set_aspect("equal")
    ax.grid(True)
    ax.set_title("Double Pendulum Simulation")

    (line,) = ax.plot([], [], "-o", lw=2)
    (trace,) = ax.plot([], [], "r-", alpha=0.5)

    def init() -> Tuple[np.ndarray, np.ndarray]:
        line.set_data([], [])
        trace.set_data([], [])
        return line, trace

    def update(frame: int) -> Tuple[np.ndarray, np.ndarray]:
        line.set_data([0, x1[frame], x2[frame]], [0, y1[frame], y2[frame]])

        start = max(0, frame - trail)
        trace.set_data(x2[start:frame], y2[start:frame])
        return line, trace

    animation.FuncAnimation(
        fig, update, frames=len(times), init_func=init, interval=1000 * (times[1] - times[0]), blit=True
    )

    plt.show()


def main() -> None:
    """Run a sample simulation and display the animation."""

    params = PendulumParameters(length1=1.0, length2=1.0, mass1=1.0, mass2=1.0)
    initial_state = np.deg2rad([120.0, 0.0, -10.0, 0.0])
    duration = 20.0
    time_step = 0.01

    times, states = simulate_double_pendulum(params, initial_state, duration, time_step)
    animate_simulation(times, states, params)


if __name__ == "__main__":
    main()
