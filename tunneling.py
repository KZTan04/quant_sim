import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.fft import fft, ifft, fftfreq

# --- Simulation Constants ---
ħ = 1.0
m = 1.0

class TunnelingSimulation:
    """Handles the physics of the tunneling simulation."""
    def __init__(self, x_points=2000, x_range=(-25, 25)):
        self.x_points = x_points
        self.x_min, self.x_max = x_range
        self.x = np.linspace(self.x_min, self.x_max, self.x_points)
        self.dx = self.x[1] - self.x[0]
        
        # Momentum space
        self.p = fftfreq(self.x_points, self.dx) * 2 * np.pi * ħ
        
        # Default parameters
        self.energy = 10.0
        self.barrier_height = 15.0
        self.barrier_width = 2.0
        self.packet_width = 1.0
        self.initial_pos = -10.0
        
        self.psi = np.zeros(self.x_points, dtype=complex)
        self.potential = np.zeros(self.x_points)
        
        self._create_damping_mask()
        self.reset()

    def _create_potential(self):
        """Creates a square potential barrier."""
        V = np.zeros(self.x_points)
        barrier_start = -self.barrier_width / 2
        barrier_end = self.barrier_width / 2
        V[(self.x > barrier_start) & (self.x < barrier_end)] = self.barrier_height
        self.potential = V

    def _create_initial_wave_packet(self):
        """Creates a Gaussian wave packet."""
        k0 = np.sqrt(2 * m * self.energy) / ħ
        
        # Gaussian wave packet
        gauss = np.exp(-(self.x - self.initial_pos)**2 / (2 * self.packet_width**2))
        
        # Plane wave component
        plane_wave = np.exp(1j * k0 * self.x)
        
        self.psi = gauss * plane_wave
        
        # Normalize
        norm = np.sqrt(np.sum(np.abs(self.psi)**2) * self.dx)
        if norm != 0:
            self.psi /= norm

    def _create_damping_mask(self):
        """Create a mask to absorb the wavefunction at the boundaries (complex absorbing potential)."""
        mask = np.ones(self.x_points)
        edge_frac = 0.08  # Fraction of space at each edge to damp
        edge_width = int(self.x_points * edge_frac)
        for i in range(edge_width):
            # Left edge
            mask[i] = np.exp(-((edge_width - i) / edge_width)**2)
            # Right edge
            mask[-(i+1)] = np.exp(-((edge_width - i) / edge_width)**2)
        self.damping_mask = mask

    def reset(self):
        """Resets the simulation to its initial state."""
        self._create_potential()
        self._create_initial_wave_packet()

    def evolve(self, dt):
        """Evolves the wave function by a time step dt using the Split-Step Fourier method."""
        # Half step in potential
        self.psi *= np.exp(-1j * self.potential * dt / (2 * ħ))
        
        # Full step in momentum
        psi_p = fft(self.psi)
        kinetic_energy = self.p**2 / (2 * m)
        psi_p *= np.exp(-1j * kinetic_energy * dt / ħ)
        self.psi = ifft(psi_p)
        
        # Half step in potential
        self.psi *= np.exp(-1j * self.potential * dt / (2 * ħ))
        
        # Apply damping mask to absorb outgoing waves
        self.psi *= self.damping_mask


class TunnelingApp:
    def __init__(self, master):
        self.master = master
        master.title("Quantum Tunneling Simulation")
        master.geometry("900x700")

        try:
            style = ttk.Style(master)
            style.theme_use('clam')
        except tk.TclError:
            print("ttk theme 'clam' not available, using default.")

        # --- Simulation ---
        self.sim = TunnelingSimulation()
        self.t = 0.0
        self.dt = 0.02
        self.anim_running = False
        self.measurements = []

        # --- Variables ---
        self.energy_var = tk.DoubleVar(value=self.sim.energy)
        self.barrier_height_var = tk.DoubleVar(value=self.sim.barrier_height)
        self.barrier_width_var = tk.DoubleVar(value=self.sim.barrier_width)

        # --- Main layout ---
        main_frame = ttk.Frame(master, padding="10")
        main_frame.pack(fill="both", expand=True)

        controls_frame = ttk.Frame(main_frame)
        controls_frame.pack(side="left", fill="y", padx=(0, 10))

        # --- Parameter Controls ---
        param_frame = ttk.LabelFrame(controls_frame, text="Parameters", padding="10")
        param_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(param_frame, text="Particle Energy (E):").pack(pady=(0,5))
        self.energy_scale = ttk.Scale(param_frame, from_=1, to=30, orient="horizontal", variable=self.energy_var, command=self.on_param_change)
        self.energy_scale.pack(fill="x", expand=True)
        self.energy_label = ttk.Label(param_frame, text=f"{self.energy_var.get():.1f}")
        self.energy_label.pack()

        ttk.Label(param_frame, text="Barrier Height (V₀):").pack(pady=(10,5))
        self.barrier_height_scale = ttk.Scale(param_frame, from_=0, to=30, orient="horizontal", variable=self.barrier_height_var, command=self.on_param_change)
        self.barrier_height_scale.pack(fill="x", expand=True)
        self.barrier_height_label = ttk.Label(param_frame, text=f"{self.barrier_height_var.get():.1f}")
        self.barrier_height_label.pack()

        ttk.Label(param_frame, text="Barrier Width (a):").pack(pady=(10,5))
        self.barrier_width_scale = ttk.Scale(param_frame, from_=0.1, to=8, orient="horizontal", variable=self.barrier_width_var, command=self.on_param_change)
        self.barrier_width_scale.pack(fill="x", expand=True)
        self.barrier_width_label = ttk.Label(param_frame, text=f"{self.barrier_width_var.get():.1f}")
        self.barrier_width_label.pack()

        # --- Simulation Controls ---
        sim_controls_frame = ttk.LabelFrame(controls_frame, text="Simulation", padding="10")
        sim_controls_frame.pack(fill="x", pady=10)

        self.start_btn = ttk.Button(sim_controls_frame, text="Start", command=self.toggle_animation)
        self.start_btn.pack(fill="x", pady=5)

        self.reset_btn = ttk.Button(sim_controls_frame, text="Reset", command=self.reset_simulation)
        self.reset_btn.pack(fill="x", pady=5)
        
        self.measure_btn = ttk.Button(sim_controls_frame, text="Measure", command=self.perform_measurement)
        self.measure_btn.pack(fill="x", pady=5)
        self.clear_measure_btn = ttk.Button(sim_controls_frame, text="Clear Measurements", command=self.clear_measurements)
        self.clear_measure_btn.pack(fill="x", pady=5)
        
        # --- Line Visibility Controls ---
        vis_frame = ttk.LabelFrame(controls_frame, text="Display Options", padding="10")
        vis_frame.pack(fill="x", pady=(10, 0))
        self.show_real_var = tk.BooleanVar(value=True)
        self.show_prob_var = tk.BooleanVar(value=True)
        self.real_cb = ttk.Checkbutton(vis_frame, text="Show Re[Ψ(x,t)]", variable=self.show_real_var, command=self.redraw)
        self.real_cb.pack(anchor="w")
        self.prob_cb = ttk.Checkbutton(vis_frame, text="Show |Ψ(x,t)|²", variable=self.show_prob_var, command=self.redraw)
        self.prob_cb.pack(anchor="w")

        # --- Quit Controls ---
        quit_frame = ttk.LabelFrame(controls_frame, text="Quit", padding="10")
        quit_frame.pack(fill="x", pady=(10, 0))

        self.quit_btn = ttk.Button(quit_frame, text="Quit", command=master.destroy)
        self.quit_btn.pack(fill="x", pady=5)

        # --- Matplotlib Figure ---
        plt.style.use('seaborn-v0_8-darkgrid')
        self.fig, self.ax = plt.subplots()
        self.canvas = FigureCanvasTkAgg(self.fig, master=main_frame)
        self.canvas.get_tk_widget().pack(side="right", fill="both", expand=True)

        self.line_prob, = self.ax.plot([], [], color="#0072B2", lw=1, label="|Ψ(x,t)|²")  # Blue, thicker
        self.line_real, = self.ax.plot([], [], color="#E69F00", lw=1, alpha=0.85, label="Re[Ψ(x,t)]")  # Orange, medium
        self.measurement_points, = self.ax.plot([], [], 'o', color="#D55E00", markersize=3, label='Measurement')  # Red, larger

        # Create a second y-axis for the potential and energy
        self.ax2 = self.ax.twinx()
        self.line_potential, = self.ax2.plot([], [], color="#222222", linestyle='--', lw=1, label="Potential V(x)")  # Black dashed, thicker

        self.ax.set_xlim(self.sim.x_min, self.sim.x_max)
        self.ax.set_ylim(-1.05, 1.05)
        self.ax2.set_ylim(-35, 35)  # Fixed Y-axis for potential and energy
        self.ax2.tick_params(axis='y')

        self.ax.set_xlabel("Position (x)")
        self.ax.set_ylabel("Amplitude / Probability Density")
        self.ax2.set_ylabel("Potential Energy (V)")
        self.ax.set_title("Quantum Tunneling Simulation")

        # Combine legends
        lines, labels = self.ax.get_legend_handles_labels()
        lines2, labels2 = self.ax2.get_legend_handles_labels()
        self.ax.legend(lines + lines2, labels + labels2, loc="upper right", frameon=True, facecolor="#f5f5f5", edgecolor="#333333", fontsize=11)
        self.fig.tight_layout()

        # Initial draw
        self.on_param_change()

    def on_param_change(self, _=None):
        if self.anim_running:
            self.toggle_animation() # Pause if running

        self.sim.energy = self.energy_var.get()
        self.sim.barrier_height = self.barrier_height_var.get()
        self.sim.barrier_width = self.barrier_width_var.get()
        
        self.energy_label.config(text=f"{self.sim.energy:.1f}")
        self.barrier_height_label.config(text=f"{self.sim.barrier_height:.1f}")
        self.barrier_width_label.config(text=f"{self.sim.barrier_width:.1f}")

        self.reset_simulation()

    def redraw(self):
        prob = np.abs(self.sim.psi)**2
        real_part = np.real(self.sim.psi)
        
        self.line_prob.set_data(self.sim.x, prob)
        self.line_real.set_data(self.sim.x, real_part)
        
        # Set line visibility based on checkbuttons
        self.line_real.set_visible(self.show_real_var.get())
        self.line_prob.set_visible(self.show_prob_var.get())
        
        # Plot the true potential on the fixed second y-axis
        self.line_potential.set_data(self.sim.x, self.sim.potential)
        self.ax2.set_ylim(-35, 35)  # Fixed scale for potential and energy

        # Set a fixed y-axis for amplitude/probability density
        self.ax.set_ylim(-1.2, 1.2)
        self.ax.set_xlim(self.sim.x_min, self.sim.x_max)
        self.ax2.set_xlim(self.sim.x_min, self.sim.x_max)

        # Update measurement points
        if self.measurements:
            measured_x = self.measurements
            measured_y = [0] * len(self.measurements)
            self.measurement_points.set_data(measured_x, measured_y)
            self.measurement_points.set_visible(True)
        else:
            self.measurement_points.set_visible(False)

        self.ax.set_title(f"Quantum Tunneling Simulation ($t = {self.t:.2f}$)")
        self.canvas.draw_idle()

    def perform_measurement(self):
        # Calculate probability distribution
        prob = np.abs(self.sim.psi)**2
        prob_sum = np.sum(prob)
        if prob_sum == 0:
            return # Cannot measure if there is no probability
        normalized_prob = prob / prob_sum
        measured_x = np.random.choice(self.sim.x, p=normalized_prob)
        self.measurements.append(measured_x)
        self.redraw()

    def clear_measurements(self):
        self.measurements.clear()
        self.redraw()

    def reset_simulation(self):
        if self.anim_running:
            self.toggle_animation()
        self.t = 0.0
        self.sim.reset()
        self.redraw()

    def toggle_animation(self):
        self.anim_running = not self.anim_running
        if self.anim_running:
            self.start_btn.config(text="Pause")
            self.master.after(0, self.animation_step)
        else:
            self.start_btn.config(text="Start")

    def animation_step(self):
        if not self.anim_running:
            return
        
        self.sim.evolve(self.dt)
        self.t += self.dt
        
        self.redraw()
        self.master.after(1, self.animation_step) # ms delay

if __name__ == "__main__":
    root = tk.Tk()
    app = TunnelingApp(root)
    root.mainloop()