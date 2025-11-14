import tkinter as tk
from tkinter import ttk

class BasicTkDemo:
    def __init__(self, root):
        self.root = root
        root.title("Tkinter Basics Demo")

        # --- Top frame: controls ---
        ctrl_frame = tk.Frame(root, padx=8, pady=8)
        ctrl_frame.pack(side="top", fill="x")

        # Label + Entry
        tk.Label(ctrl_frame, text="Name:").grid(row=0, column=0, sticky="w")
        self.name_entry = tk.Entry(ctrl_frame)
        self.name_entry.grid(row=0, column=1, sticky="we", padx=4)
        ctrl_frame.grid_columnconfigure(1, weight=1)  # make column 1 expand

        # Button
        self.greet_btn = tk.Button(ctrl_frame, text="Greet", command=self.say_hello)
        self.greet_btn.grid(row=0, column=2, padx=6)

        # Scale (slider) bound to a DoubleVar
        tk.Label(ctrl_frame, text="Speed:").grid(row=1, column=0, sticky="w", pady=(6,0))
        self.speed_var = tk.DoubleVar(value=1.0)
        self.speed_scale = tk.Scale(ctrl_frame, variable=self.speed_var,
                                    from_=0.1, to=5.0, resolution=0.1,
                                    orient="horizontal", length=200)
        self.speed_scale.grid(row=1, column=1, columnspan=2, sticky="we", pady=(6,0))

        # --- Middle frame: canvas for drawing ---
        canvas_frame = tk.Frame(root, padx=8, pady=8)
        canvas_frame.pack(side="top", fill="both", expand=True)
        self.canvas = tk.Canvas(canvas_frame, bg="white")
        self.canvas.pack(fill="both", expand=True)

        # create a rectangle (we'll move this)
        self.rect = self.canvas.create_rectangle(10, 40, 60, 90, fill="steelblue")
        self.dx = 2.0  # pixels per update

        # --- Bottom frame: status and controls ---
        bottom = tk.Frame(root, padx=8, pady=8)
        bottom.pack(side="bottom", fill="x")
        self.status = tk.Label(bottom, text="Press 'Start' to animate", anchor="w")
        self.status.pack(side="left", fill="x", expand=True)

        self.start_btn = tk.Button(bottom, text="Start", command=self.toggle)
        self.start_btn.pack(side="right")

        # Bind key - pressing space toggles animation
        root.bind("<space>", lambda event: self.toggle())

        # animation control
        self.running = False
        self.job = None
        self._animate_step()  # schedule first call (it will only move when running)

    def say_hello(self):
        name = self.name_entry.get().strip() or "world"
        self.status.config(text=f"Hello, {name}!")

    def toggle(self):
        self.running = not self.running
        self.start_btn.config(text="Pause" if self.running else "Start")
        self.status.config(text="Running..." if self.running else "Paused")

    def _animate_step(self):
        # called repeatedly via after()
        if self.running:
            speed = self.speed_var.get()
            # move rectangle, wrapping at right edge
            self.canvas.move(self.rect, self.dx * speed, 0)
            x0, y0, x1, y1 = self.canvas.coords(self.rect)
            width = self.canvas.winfo_width() or 400
            if x1 > width:
                # wrap to left
                self.canvas.coords(self.rect, -50, y0, 0, y1)
        # schedule next call
        self.job = self.root.after(30, self._animate_step)

if __name__ == "__main__":
    root = tk.Tk()
    app = BasicTkDemo(root)
    root.mainloop()
