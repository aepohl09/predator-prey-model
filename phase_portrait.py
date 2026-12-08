import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

def system(t, z):
    x, y = z
    dxdt = 7*x - x**2 - x*y
    dydt = -5*y + x*y
    return dxdt, dydt

# Initial populations
initial_conditions = [
    (6, 1),
    (6, 3),
    (8, 1),
    (3, 3),
]

t_span = (0, 20)
t = np.linspace(*t_span, 2000)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Population-versus-time plot
for x0, y0 in initial_conditions:
    sol = solve_ivp(system, t_span, (x0, y0), t_eval=t, max_step=0.05)
    axes[0].plot(sol.t, sol.y[0], label=f"x= {x0}")
    axes[0].plot(sol.t, sol.y[1], linestyle="--", label=f"y= {y0}")

axes[0].set(
    title="Population Dynamics",
    xlabel="Time",
    ylabel="Population"
)
axes[0].legend(ncol=2)
axes[0].grid(True)

# Phase portrait
x = np.linspace(0, 10, 25)
y = np.linspace(0, 6, 25)
X, Y = np.meshgrid(x, y)
DX, DY = system(0, (X, Y))

magnitude = np.sqrt(DX**2 + DY**2)
magnitude[magnitude == 0] = 1
DX /= magnitude
DY /= magnitude

axes[1].quiver(X, Y, DX, DY, magnitude, cmap="viridis", pivot="mid")

for x0, y0 in initial_conditions:
    sol = solve_ivp(system, t_span, (x0, y0), t_eval=t, max_step=0.05)
    axes[1].plot(sol.y[0], sol.y[1])

equilibria = [(0, 0), (7, 0), (5, 2)]
axes[1].scatter(*zip(*equilibria), color="red", s=80, zorder=5)

for i, (xe, ye) in enumerate(equilibria, start=1):
    axes[1].annotate(
        f"E{i}",
        (xe, ye),
        xytext=(8, 8),
        textcoords="offset points"
    )

axes[1].set(
    title="Phase Portrait",
    xlabel="Prey population x",
    ylabel="Predator population y",
    xlim=(0, 10),
    ylim=(0, 6)
)
axes[1].grid(True)

plt.tight_layout()
plt.show()
