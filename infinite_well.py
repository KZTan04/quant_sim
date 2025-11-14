import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

ħ = 1.0
m = 0.5

def psi_n(x, n, L):
    return np.sqrt(2.0 / L) * np.sin(n * np.pi * x / L)

def E_n(n, L):
    return (n**2 * np.pi**2 * ħ**2) / (2.0 * m * L**2)

def compute_wavefunction(n1, n2, L, t, x, c1, c2):
    """Return normalized superposition with complex coefficients."""
    x_shifted = x + L / 2.0
    psi1 = psi_n(x_shifted, n1, L) * np.exp(-1j * E_n(n1, L) * t / ħ)
    psi2 = psi_n(x_shifted, n2, L) * np.exp(-1j * E_n(n2, L) * t / ħ)
    # Apply coefficients
    psi = c1 * psi1 + c2 * psi2
    # Normalize
    norm = np.sqrt(np.sum(np.abs(psi)**2) * (x[1]-x[0]))
    if norm != 0:
        psi /= norm
    return psi

class TwoLevelWellApp:
    def __init__(self, master):
        self.master = master
        master.title("Infinite Square Well — Two-level Superposition")
        master.geometry("800x600")

        # Use a modern theme if available
        try:
            style = ttk.Style(master)
            style.theme_use('clam') # 'clam', 'alt', 'default', 'classic'
        except tk.TclError:
            print("ttk theme 'clam' not available, using default.")

        # Parameters
        self.x_points = 600
        self.L_min = 0.5
        self.L_max = 6.0
        self.L = 1.0
        self.x = np.linspace(-self.L / 2.0, self.L / 2.0, self.x_points)
        self.t = 0.0
        self.dt = 0.05
        self.anim_running = False
        self.measurements = []

        # Variables
        self.n1_var = tk.IntVar(value=1)
        self.n2_var = tk.IntVar(value=2)
        self.L_var  = tk.DoubleVar(value=self.L)
        self.c1_var = tk.StringVar(value="1")
        self.c2_var = tk.StringVar(value="1")

        # --- Status Bar ---
        self.status_label = ttk.Label(master, text="", padding=(10, 3), relief="sunken", anchor="w")
        self.status_label.pack(side="bottom", fill="x")

        # --- Main container frame ---
        main_frame = ttk.Frame(master, padding="10")
        main_frame.pack(fill="both", expand=True)

        # --- Controls Column ---
        controls_frame = ttk.Frame(main_frame)
        controls_frame.pack(side="left", fill="y", padx=(0, 10))

        # --- State Parameters ---
        state_frame = ttk.LabelFrame(controls_frame, text="State Parameters", padding="10")
        state_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(state_frame, text="n₁:").grid(row=0, column=0, sticky="w", pady=5)
        self.n1_spinbox = ttk.Spinbox(state_frame, from_=1, to=100, textvariable=self.n1_var, width=5, command=self.on_param_change)
        self.n1_spinbox.grid(row=0, column=1, sticky="ew", padx=5, pady=5)

        ttk.Label(state_frame, text="n₂:").grid(row=1, column=0, sticky="w", pady=5)
        self.n2_spinbox = ttk.Spinbox(state_frame, from_=1, to=100, textvariable=self.n2_var, width=5, command=self.on_param_change)
        self.n2_spinbox.grid(row=1, column=1, sticky="ew", padx=5, pady=5)

        ttk.Label(state_frame, text="c₁ (coeff):").grid(row=2, column=0, sticky="w", pady=5)
        self.c1_entry = ttk.Entry(state_frame, textvariable=self.c1_var, width=8)
        self.c1_entry.grid(row=2, column=1, sticky="ew", padx=5, pady=5)

        ttk.Label(state_frame, text="c₂ (coeff):").grid(row=3, column=0, sticky="w", pady=5)
        self.c2_entry = ttk.Entry(state_frame, textvariable=self.c2_var, width=8)
        self.c2_entry.grid(row=3, column=1, sticky="ew", padx=5, pady=5)
        
        apply_btn = ttk.Button(state_frame, text="Apply Coefficients", command=self.on_param_change)
        apply_btn.grid(row=4, column=0, columnspan=2, pady=10)

        # --- Well Properties ---
        well_frame = ttk.LabelFrame(controls_frame, text="Well Properties", padding="10")
        well_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(well_frame, text="Width (L):").pack(pady=(0,5))
        L_scale = ttk.Scale(well_frame, from_=self.L_min, to=self.L_max, orient="horizontal",
                            variable=self.L_var, command=self.on_param_change)
        L_scale.pack(fill="x", expand=True)


        # --- Simulation Controls ---
        sim_controls_frame = ttk.LabelFrame(controls_frame, text="Simulation", padding="10")
        sim_controls_frame.pack(fill="x")

        self.start_btn = ttk.Button(sim_controls_frame, text="Start", command=self.toggle_animation)
        self.start_btn.pack(fill="x", pady=5)

        self.reset_btn = ttk.Button(sim_controls_frame, text="Reset Time", command=self.reset_time)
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
        self.real_cb = ttk.Checkbutton(vis_frame, text="Show Re[Ψ(x,t)]", variable=self.show_real_var, command=self.redraw_static)
        self.real_cb.pack(anchor="w")
        self.prob_cb = ttk.Checkbutton(vis_frame, text="Show |Ψ(x,t)|²", variable=self.show_prob_var, command=self.redraw_static)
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

        self.line_real, = self.ax.plot([], [], lw=1.5, label="Re[Ψ(x,t)]")
        self.line_prob, = self.ax.plot([], [], lw=2.0, label="|Ψ(x,t)|²")
        self.measurement_points, = self.ax.plot([], [], 'ro', markersize=3, label='Measurement')
        self.left_wall = self.ax.axvline(-self.L/2, color='gray', linestyle='--', linewidth=1)
        self.right_wall = self.ax.axvline(self.L/2, color='gray', linestyle='--', linewidth=1)
        self.ax.set_xlim(-3, 3)
        self.ax.set_ylim(-2.5, 2.5)
        self.ax.set_xlabel("Position")
        self.ax.set_ylabel("Real Component Amplitude / Probability Density")
        self.ax.set_title("Wavefunction Superposition in an Infinite Well")
        self.ax.legend(loc="upper right")
        
        self.fig.tight_layout()

        # Initial draw
        self.redraw_static()

    def on_param_change(self, _=None):
        try:
            n1 = max(1, int(self.n1_var.get()))
            n2 = max(1, int(self.n2_var.get()))
            c1 = complex(self.c1_var.get())
            c2 = complex(self.c2_var.get())
        except ValueError:
            return

        self.L = float(self.L_var.get())
        self.x = np.linspace(-self.L/2, self.L/2, self.x_points)
        
        # Update the well boundaries
        self.left_wall.set_xdata([-self.L/2, -self.L/2])
        self.right_wall.set_xdata([self.L/2, self.L/2])
        # x-axis always fixed
        self.ax.set_xlim(-3, 3)
        # y-axis always fixed
        self.ax.set_ylim(-2.5, 2.5)

        self.reset_time()

    def redraw_static(self):
        try:
            n1 = max(1, int(self.n1_var.get()))
            n2 = max(1, int(self.n2_var.get()))
            c1 = complex(self.c1_var.get())
            c2 = complex(self.c2_var.get())
        except ValueError:
            # Handle invalid complex number input gracefully
            c1, c2 = 1, 0 

        psi = compute_wavefunction(n1, n2, self.L, self.t, self.x, c1, c2)
        prob = np.abs(psi)**2
        
        self.line_real.set_data(self.x, np.real(psi))
        self.line_prob.set_data(self.x, prob)

        # Set line visibility based on checkbuttons
        self.line_real.set_visible(self.show_real_var.get())
        self.line_prob.set_visible(self.show_prob_var.get())

        # Update measurement points
        if self.measurements:
            measured_x = self.measurements
            measured_y = [0] * len(self.measurements)
            self.measurement_points.set_data(measured_x, measured_y)
            self.measurement_points.set_visible(True)
        else:
            self.measurement_points.set_visible(False)

        # Update status bar
        status_text = f"n₁ = {n1},  n₂ = {n2},  L = {self.L:.2f},  t = {self.t:.2f}"
        self.status_label.config(text=status_text)
        self.canvas.draw_idle()

    def perform_measurement(self):
        # Get current parameters
        try:
            n1 = max(1, int(self.n1_var.get()))
            n2 = max(1, int(self.n2_var.get()))
            c1 = complex(self.c1_var.get())
            c2 = complex(self.c2_var.get())
        except ValueError:
            c1, c2 = 1, 0

        # Calculate probability distribution
        psi = compute_wavefunction(n1, n2, self.L, self.t, self.x, c1, c2)
        prob = np.abs(psi)**2

        # Normalize probability to sum to 1 for np.random.choice
        prob_sum = np.sum(prob)
        if prob_sum == 0:
            return # Cannot measure if there is no probability
        
        normalized_prob = prob / prob_sum

        # Choose a position based on the probability distribution
        measured_x = np.random.choice(self.x, p=normalized_prob)
        
        # Store the measurement
        self.measurements.append(measured_x)

        # Redraw to show the new measurement
        self.redraw_static()

    def clear_measurements(self):
        self.measurements.clear()
        self.redraw_static()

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
        self.t += self.dt
        self.redraw_static()
        self.master.after(20, self.animation_step)

    def reset_time(self):
        self.t = 0.0
        if self.anim_running:
            self.toggle_animation() # Pause animation on reset
        self.redraw_static()

if __name__ == "__main__":
    root = tk.Tk()
    app = TwoLevelWellApp(root)
    root.mainloop()