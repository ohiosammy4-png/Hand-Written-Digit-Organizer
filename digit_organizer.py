
"""
HANDWRITTEN DIGIT ORGANIZER

Workflow:
1. INPUT: Draw or upload handwritten digit images.
2. RECOGNIZE: Identify digits from 0 to 9.
3. ORGANISE: Sort and count recognised digits.
4. OUTPUT: View and save results.
"""

import csv
import os
import queue
import threading
import time
import traceback

from datetime import datetime
from pathlib import Path
import tkinter as tk

from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw


# ==========================================
# APPLICATION SETTINGS
# ==========================================

APP_DIR = Path(__file__).resolve().parent

MODEL_DIR = APP_DIR / "models"

MODEL_PATH = MODEL_DIR / "mnist_digit_cnn.keras"

CANVAS_SIZE = 280

SUPPORTED_IMAGE_TYPES = (
    ".png", ".jpg", ".jpeg", ".bmp",
    ".gif", ".tif", ".tiff", ".webp"
)


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def prepare_digit_image(image):

    """
    Converts an uploaded or drawn image into
    a 28x28 image suitable for MNIST recognition.
    """

    gray_image = image.convert("L")

    pixels = np.asarray(gray_image, dtype=np.uint8).copy()

    if pixels.size == 0:
        raise ValueError("Empty image.")

    # Detect whether background is light or dark
    border = np.concatenate((
        pixels[0, :],
        pixels[-1, :],
        pixels[:, 0],
        pixels[:, -1]
    ))

    if float(np.median(border)) > 127:
        pixels = 255 - pixels

    # Detect digit pixels
    mask = pixels > 30

    coordinates = np.argwhere(mask)

    if coordinates.size == 0:
        raise ValueError("No digit detected.")

    # Crop around digit
    top, left = coordinates.min(axis=0)

    bottom, right = coordinates.max(axis=0) + 1

    cropped = pixels[top:bottom, left:right]

    height, width = cropped.shape

    # Resize while maintaining proportions
    scale = 20.0 / max(height, width)

    new_width = max(1, int(round(width * scale)))

    new_height = max(1, int(round(height * scale)))

    resized = Image.fromarray(cropped).resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Place digit in a 28x28 image
    normalized = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - new_width) // 2

    y_offset = (28 - new_height) // 2

    normalized[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = np.asarray(resized)

    # Normalize pixel values
    return (
        normalized.astype(np.float32) / 255.0
    )[None, ..., None]


# ==========================================
# MACHINE LEARNING MODEL
# ==========================================

def build_and_train_model(progress_queue):

    from tensorflow import keras
    from tensorflow.keras import layers

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load previously trained model
    if MODEL_PATH.exists():

        try:

            progress_queue.put((
                "status",
                "Loading saved recognition model..."
            ))

            return keras.models.load_model(MODEL_PATH)

        except Exception:

            progress_queue.put((
                "status",
                "Training a new recognition model..."
            ))

    # Download MNIST dataset
    progress_queue.put((
        "status",
        "Downloading MNIST dataset..."
    ))

    (x_train, y_train), _ = keras.datasets.mnist.load_data()

    # Normalize training images
    x_train = x_train.astype("float32") / 255.0

    x_train = x_train[..., np.newaxis]

    # Build Convolutional Neural Network
    model = keras.Sequential([

        keras.Input(shape=(28, 28, 1)),

        layers.Conv2D(
            32,
            kernel_size=3,
            activation="relu"
        ),

        layers.MaxPooling2D(pool_size=2),

        layers.Conv2D(
            64,
            kernel_size=3,
            activation="relu"
        ),

        layers.MaxPooling2D(pool_size=2),

        layers.Flatten(),

        layers.Dense(
            128,
            activation="relu"
        ),

        layers.Dropout(0.25),

        # Ten possible digits: 0-9
        layers.Dense(
            10,
            activation="softmax"
        )
    ])

    # Compile model
    model.compile(

        optimizer="adam",

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]
    )

    # Train model
    progress_queue.put((
        "status",
        "Training digit recognition model..."
    ))

    model.fit(

        x_train,

        y_train,

        epochs=4,

        batch_size=128,

        validation_split=0.1,

        verbose=1
    )

    # Save trained model
    model.save(MODEL_PATH)

    return model


# ==========================================
# MAIN APPLICATION
# ==========================================

class HandwrittenDigitOrganizer:

    def __init__(self, root):

        self.root = root

        self.root.title("Handwritten Digit Organizer")

        self.root.geometry("1180x780")

        self.root.minsize(1020, 700)

        self.root.configure(bg="#eef2f7")

        # Application variables
        self.events = queue.Queue()

        self.model = None

        self.model_ready = False

        self.processing = False

        self.pending_jobs = []

        self.records = []

        self.next_record_id = 1

        self.sort_var = tk.StringVar(
            value="Newest first"
        )

        self.total_var = tk.StringVar(
            value="0 recognised digits"
        )

        self.status_var = tk.StringVar(
            value="Loading recognition model..."
        )

        # Drawing pad
        self.drawing_image = Image.new(
            "L",
            (CANVAS_SIZE, CANVAS_SIZE),
            0
        )

        self.drawing = ImageDraw.Draw(
            self.drawing_image
        )

        self.last_point = None

        # Build interface
        self.configure_styles()

        self.build_interface()

        self.refresh_counts()

        # Check background events
        self.root.after(
            120,
            self.poll_events
        )

        # Load AI model in background
        threading.Thread(
            target=self.load_model_worker,
            daemon=True
        ).start()


    # ======================================
    # INTERFACE DESIGN
    # ======================================

    def configure_styles(self):

        style = ttk.Style()

        style.theme_use("clam")

        style.configure(
            "App.TFrame",
            background="#eef2f7"
        )

        style.configure(
            "Panel.TFrame",
            background="#ffffff"
        )

        style.configure(
            "Title.TLabel",
            background="#14243a",
            foreground="white",
            font=("Segoe UI", 21, "bold")
        )

        style.configure(
            "PanelTitle.TLabel",
            background="white",
            foreground="#172b4d",
            font=("Segoe UI", 12, "bold")
        )

        style.configure(
            "Body.TLabel",
            background="white",
            foreground="#43546b",
            font=("Segoe UI", 9)
        )

        style.configure(
            "Count.TLabel",
            background="#f1f5f9",
            foreground="#172b4d",
            font=("Segoe UI", 12, "bold"),
            padding=8
        )


    def build_interface(self):

        # HEADER
        header = tk.Frame(
            self.root,
            bg="#14243a",
            padx=24,
            pady=18
        )

        header.pack(fill="x")

        ttk.Label(
            header,
            text="Handwritten Digit Organizer",
            style="Title.TLabel"
        ).pack(anchor="w")

        tk.Label(
            header,
            text="Recognise, organise and save handwritten digits from 0 to 9.",
            bg="#14243a",
            fg="white",
            font=("Segoe UI", 10)
        ).pack(anchor="w")


        # WORKFLOW BAR
        workflow = tk.Frame(
            self.root,
            bg="#dce5ef",
            pady=12
        )

        workflow.pack(fill="x")

        steps = [
            "1. INPUT",
            "2. RECOGNIZE",
            "3. ORGANISE",
            "4. OUTPUT"
        ]

        for step in steps:

            tk.Label(
                workflow,
                text=step,
                bg="#dce5ef",
                fg="#243b53",
                font=("Segoe UI", 10, "bold")
            ).pack(
                side="left",
                expand=True
            )


        # MAIN CONTENT AREA
        content = ttk.Frame(
            self.root,
            padding=18,
            style="App.TFrame"
        )

        content.pack(
            fill="both",
            expand=True
        )

        content.columnconfigure(0, weight=0, minsize=360)

        content.columnconfigure(1, weight=1)

        content.rowconfigure(0, weight=1)


        # ==================================
        # INPUT PANEL
        # ==================================

        input_panel = ttk.Frame(
            content,
            style="Panel.TFrame",
            padding=16
        )

        input_panel.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 10)
        )

        ttk.Label(
            input_panel,
            text="INPUT: Draw a digit",
            style="PanelTitle.TLabel"
        ).pack(anchor="w")

        ttk.Label(
            input_panel,
            text="Use your mouse to draw a digit from 0 to 9.",
            style="Body.TLabel"
        ).pack(anchor="w", pady=10)


        # DRAWING CANVAS
        self.canvas = tk.Canvas(

            input_panel,

            width=CANVAS_SIZE,

            height=CANVAS_SIZE,

            bg="#050b16",

            cursor="pencil",

            highlightthickness=1

        )

        self.canvas.pack(pady=10)

        self.canvas.bind(
            "<Button-1>",
            self.start_drawing
        )

        self.canvas.bind(
            "<B1-Motion>",
            self.draw
        )

        self.canvas.bind(
            "<ButtonRelease-1>",
            self.stop_drawing
        )


        # DRAWING BUTTONS
        self.recognize_button = ttk.Button(

            input_panel,

            text="Recognize Drawing",

            command=self.recognize_drawing

        )

        self.recognize_button.pack(
            fill="x",
            pady=5
        )

        ttk.Button(

            input_panel,

            text="Clear Drawing Pad",

            command=self.clear_canvas

        ).pack(fill="x", pady=5)


        ttk.Separator(
            input_panel
        ).pack(fill="x", pady=15)


        # UPLOAD SECTION
        ttk.Label(
            input_panel,
            text="Or Upload Digit Images",
            style="PanelTitle.TLabel"
        ).pack(anchor="w")

        ttk.Label(
            input_panel,
            text="Upload PNG, JPG, JPEG, BMP, GIF or TIFF images.",
            style="Body.TLabel",
            wraplength=310
        ).pack(anchor="w", pady=10)


        ttk.Button(

            input_panel,

            text="Browse and Recognize Images",

            command=self.upload_images

        ).pack(fill="x", pady=5)


        # ==================================
        # RESULTS PANEL
        # ==================================

        results_panel = ttk.Frame(

            content,

            style="Panel.TFrame",

            padding=16

        )

        results_panel.grid(

            row=0,

            column=1,

            sticky="nsew",

            padx=(10, 0)

        )

        results_panel.columnconfigure(0, weight=1)

        results_panel.rowconfigure(3, weight=1)


        # DIGIT COUNTS
        ttk.Label(

            results_panel,

            text="ORGANISE: Digit Counts",

            style="PanelTitle.TLabel"

        ).grid(
            row=0,
            column=0,
            sticky="w"
        )


        ttk.Label(

            results_panel,

            textvariable=self.total_var,

            style="Body.TLabel"

        ).grid(
            row=0,
            column=0,
            sticky="e"
        )


        # COUNT GRID
        count_grid = ttk.Frame(
            results_panel,
            style="Panel.TFrame"
        )

        count_grid.grid(
            row=1,
            column=0,
            sticky="ew",
            pady=15
        )

        self.count_labels = []

        for digit in range(10):

            label = ttk.Label(

                count_grid,

                text=f"{digit}: 0",

                style="Count.TLabel",

                anchor="center"

            )

            label.grid(

                row=digit // 5,

                column=digit % 5,

                padx=4,

                pady=4,

                sticky="ew"

            )

            self.count_labels.append(label)


        for column in range(5):

            count_grid.columnconfigure(
                column,
                weight=1
            )


        # SORTING CONTROLS
        controls = ttk.Frame(
            results_panel,
            style="Panel.TFrame"
        )

        controls.grid(
            row=2,
            column=0,
            sticky="ew",
            pady=10
        )

        ttk.Label(
            controls,
            text="Sort results:",
            style="Body.TLabel"
        ).pack(side="left")


        sort_box = ttk.Combobox(

            controls,

            textvariable=self.sort_var,

            values=(

                "Newest first",

                "Digit (0-9)",

                "Confidence (high-low)"

            ),

            state="readonly",

            width=22

        )

        sort_box.pack(
            side="left",
            padx=8
        )

        sort_box.bind(
            "<<ComboboxSelected>>",
            lambda event: self.render_records()
        )


        ttk.Button(

            controls,

            text="Remove Selected",

            command=self.remove_selected

        ).pack(side="left", padx=5)


        ttk.Button(

            controls,

            text="Clear All",

            command=self.clear_records

        ).pack(side="right")


        # RESULTS TABLE
        table_frame = ttk.Frame(
            results_panel,
            style="Panel.TFrame"
        )

        table_frame.grid(

            row=3,

            column=0,

            sticky="nsew"

        )

        table_frame.rowconfigure(0, weight=1)

        table_frame.columnconfigure(0, weight=1)


        columns = (

            "number",

            "digit",

            "confidence",

            "source",

            "time"

        )


        self.table = ttk.Treeview(

            table_frame,

            columns=columns,

            show="headings",

            selectmode="extended"

        )


        headings = {

            "number": "No.",

            "digit": "Recognised Digit",

            "confidence": "Confidence",

            "source": "Input Source",

            "time": "Date / Time"

        }


        widths = {

            "number": 55,

            "digit": 125,

            "confidence": 110,

            "source": 180,

            "time": 155

        }


        for column in columns:

            self.table.heading(

                column,

                text=headings[column]

            )

            self.table.column(

                column,

                width=widths[column],

                anchor="center"

            )


        scrollbar = ttk.Scrollbar(

            table_frame,

            orient="vertical",

            command=self.table.yview

        )

        self.table.configure(
            yscrollcommand=scrollbar.set
        )

        self.table.grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        scrollbar.grid(
            row=0,
            column=1,
            sticky="ns"
        )


        # OUTPUT BUTTONS
        output_buttons = ttk.Frame(
            results_panel,
            style="Panel.TFrame"
        )

        output_buttons.grid(
            row=4,
            column=0,
            sticky="ew",
            pady=15
        )


        ttk.Button(

            output_buttons,

            text="Save Results as CSV",

            command=self.save_csv

        ).pack(
            side="left",
            expand=True,
            fill="x",
            padx=5
        )


        ttk.Button(

            output_buttons,

            text="Save Summary as TXT",

            command=self.save_summary

        ).pack(
            side="left",
            expand=True,
            fill="x",
            padx=5
        )


        # STATUS BAR
        status_bar = tk.Frame(
            self.root,
            bg="#e2e8f0",
            padx=18,
            pady=10
        )

        status_bar.pack(fill="x")


        tk.Label(

            status_bar,

            text="STATUS:",

            bg="#e2e8f0",

            font=("Segoe UI", 9, "bold")

        ).pack(side="left")


        tk.Label(

            status_bar,

            textvariable=self.status_var,

            bg="#e2e8f0",

            anchor="w"

        ).pack(
            side="left",
            padx=10
        )


    # ======================================
    # INPUT: DRAWING FUNCTIONS
    # ======================================

    def start_drawing(self, event):

        self.last_point = (event.x, event.y)

        radius = 10

        self.canvas.create_oval(

            event.x - radius,

            event.y - radius,

            event.x + radius,

            event.y + radius,

            fill="white",

            outline="white"

        )

        self.drawing.ellipse(

            (
                event.x - radius,
                event.y - radius,
                event.x + radius,
                event.y + radius
            ),

            fill=255

        )


    def draw(self, event):

        if self.last_point is None:

            self.start_drawing(event)

            return


        x1, y1 = self.last_point

        x2, y2 = event.x, event.y


        self.canvas.create_line(

            x1, y1,

            x2, y2,

            fill="white",

            width=20,

            capstyle=tk.ROUND,

            smooth=True

        )


        self.drawing.line(

            (x1, y1, x2, y2),

            fill=255,

            width=20

        )


        radius = 10

        self.drawing.ellipse(

            (
                x2 - radius,
                y2 - radius,
                x2 + radius,
                y2 + radius
            ),

            fill=255

        )


        self.last_point = (x2, y2)


    def stop_drawing(self, event):

        self.last_point = None


    def clear_canvas(self):

        self.canvas.delete("all")

        self.drawing_image = Image.new(

            "L",

            (CANVAS_SIZE, CANVAS_SIZE),

            0

        )

        self.drawing = ImageDraw.Draw(
            self.drawing_image
        )

        self.status_var.set(
            "Drawing pad cleared."
        )


    def recognize_drawing(self):

        if not np.asarray(self.drawing_image).any():

            messagebox.showinfo(

                "No Drawing",

                "Draw a digit before recognising."

            )

            return


        self.queue_jobs([

            (
                self.drawing_image.copy(),

                "Drawing Pad"

            )

        ])


    # ======================================
    # INPUT: IMAGE UPLOAD
    # ======================================

    def upload_images(self):

        paths = filedialog.askopenfilenames(

            title="Select Handwritten Digit Images",

            filetypes=[

                (
                    "Image Files",
                    "*.png *.jpg *.jpeg *.bmp *.gif *.tif *.tiff *.webp"
                ),

                ("All Files", "*.*")

            ]

        )


        if not paths:

            return


        jobs = []

        failures = []


        for path in paths:

            if Path(path).suffix.lower() not in SUPPORTED_IMAGE_TYPES:

                failures.append(
                    f"{Path(path).name}: unsupported file type"
                )

                continue


            try:

                with Image.open(path) as uploaded:

                    jobs.append((

                        uploaded.convert("L").copy(),

                        Path(path).name

                    ))

            except Exception as error:

                failures.append(
                    f"{Path(path).name}: {error}"
                )


        if failures:

            messagebox.showwarning(

                "Some files could not be opened",

                "\n".join(failures[:8])

            )


        if jobs:

            self.queue_jobs(jobs)


    # ======================================
    # RECOGNITION FUNCTIONS
    # ======================================

    def load_model_worker(self):

        try:

            model = build_and_train_model(
                self.events
            )

            self.events.put((
                "model_ready",
                model
            ))

        except Exception as error:

            self.events.put((
                "model_error",
                str(error),
                traceback.format_exc()
            ))


    def queue_jobs(self, jobs):

        self.pending_jobs.extend(jobs)

        if not self.model_ready:

            self.status_var.set(
                "Images queued. Loading recognition model..."
            )

            return


        self.start_next_batch()


    def start_next_batch(self):

        if (

            self.processing

            or not self.pending_jobs

            or not self.model_ready

        ):

            return


        jobs = self.pending_jobs

        self.pending_jobs = []

        self.processing = True


        self.status_var.set(
            f"Recognising {len(jobs)} image(s)..."
        )


        threading.Thread(

            target=self.recognition_worker,

            args=(jobs, self.model),

            daemon=True

        ).start()


    def recognition_worker(self, jobs, model):

        for image, source in jobs:

            try:

                prepared = prepare_digit_image(image)

                probabilities = model.predict(
                    prepared,
                    verbose=0
                )[0]


                digit = int(
                    np.argmax(probabilities)
                )

                confidence = float(
                    probabilities[digit]
                )


                self.events.put((

                    "recognition_result",

                    digit,

                    confidence,

                    source,

                    None

                ))


            except Exception as error:

                self.events.put((

                    "recognition_result",

                    None,

                    None,

                    source,

                    str(error)

                ))


        self.events.put(("batch_done",))


    def poll_events(self):

        try:

            while True:

                event = self.events.get_nowait()

                event_type = event[0]


                if event_type == "status":

                    self.status_var.set(event[1])


                elif event_type == "model_ready":

                    self.model = event[1]

                    self.model_ready = True

                    self.recognize_button.configure(
                        state="normal"
                    )

                    self.status_var.set(
                        "Recognition model ready!"
                    )

                    self.start_next_batch()


                elif event_type == "model_error":

                    messagebox.showerror(

                        "Model Error",

                        "Could not load or train the recognition model.\n\n"
                        "Check your internet connection and installed libraries.\n\n"
                        + event[1]

                    )


                elif event_type == "recognition_result":

                    _, digit, confidence, source, error = event


                    if error:

                        self.status_var.set(
                            f"Could not recognise {source}: {error}"
                        )

                    else:

                        record = {

                            "id": self.next_record_id,

                            "digit": digit,

                            "confidence": confidence,

                            "source": source,

                            "timestamp": time.time(),

                            "time_text": datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            )

                        }


                        self.next_record_id += 1

                        self.records.append(record)

                        self.render_records()

                        self.refresh_counts()


                elif event_type == "batch_done":

                    self.processing = False

                    self.start_next_batch()

                    if not self.processing and not self.pending_jobs:

                        self.status_var.set(
                            "Recognition complete!"
                        )


        except queue.Empty:

            pass


        self.root.after(
            120,
            self.poll_events
        )


    # ======================================
    # ORGANISE: SORTING AND COUNTING
    # ======================================

    def sorted_records(self):

        if self.sort_var.get() == "Digit (0-9)":

            return sorted(

                self.records,

                key=lambda item: (
                    item["digit"],
                    item["id"]
                )

            )


        if self.sort_var.get() == "Confidence (high-low)":

            return sorted(

                self.records,

                key=lambda item: item["confidence"],

                reverse=True

            )


        return sorted(

            self.records,

            key=lambda item: item["id"],

            reverse=True

        )


    def render_records(self):

        for item in self.table.get_children():

            self.table.delete(item)


        for record in self.sorted_records():

            self.table.insert(

                "",

                "end",

                iid=str(record["id"]),

                values=(

                    record["id"],

                    record["digit"],

                    f"{record['confidence']:.1%}",

                    record["source"],

                    record["time_text"]

                )

            )


    def refresh_counts(self):

        counts = [0] * 10


        for record in self.records:

            counts[record["digit"]] += 1


        for digit, label in enumerate(self.count_labels):

            label.configure(
                text=f"{digit}: {counts[digit]}"
            )


        self.total_var.set(

            f"{len(self.records)} recognised digit(s)"

        )


    def remove_selected(self):

        selected = self.table.selection()


        if not selected:

            messagebox.showinfo(

                "Nothing Selected",

                "Select results to remove."

            )

            return


        selected_ids = {
            int(item) for item in selected
        }


        self.records = [

            record for record in self.records

            if record["id"] not in selected_ids

        ]


        self.render_records()

        self.refresh_counts()


    def clear_records(self):

        if not self.records:

            return


        confirm = messagebox.askyesno(

            "Clear Results",

            "Remove all recognition results?"

        )


        if confirm:

            self.records.clear()

            self.render_records()

            self.refresh_counts()


    # ======================================
    # OUTPUT: SAVE RESULTS AS CSV
    # ======================================

    def save_csv(self):

        if not self.records:

            messagebox.showinfo(

                "No Results",

                "Recognise some digits first."

            )

            return


        path = filedialog.asksaveasfilename(

            defaultextension=".csv",

            initialfile="digit_recognition_results.csv",

            filetypes=[
                ("CSV Files", "*.csv")
            ]

        )


        if not path:

            return


        try:

            with open(

                path,

                "w",

                newline="",

                encoding="utf-8-sig"

            ) as file:

                writer = csv.writer(file)


                writer.writerow([

                    "No.",

                    "Recognised Digit",

                    "Confidence",

                    "Input Source",

                    "Date / Time"

                ])


                for record in self.sorted_records():

                    writer.writerow([

                        record["id"],

                        record["digit"],

                        f"{record['confidence']:.4f}",

                        record["source"],

                        record["time_text"]

                    ])


            messagebox.showinfo(

                "Saved Successfully",

                "Results saved as CSV."

            )


        except OSError as error:

            messagebox.showerror(
                "Save Error",
                str(error)
            )


    # ======================================
    # OUTPUT: SAVE SUMMARY AS TXT
    # ======================================

    def save_summary(self):

        if not self.records:

            messagebox.showinfo(

                "No Results",

                "Recognise some digits first."

            )

            return


        path = filedialog.asksaveasfilename(

            defaultextension=".txt",

            initialfile="digit_recognition_summary.txt",

            filetypes=[
                ("Text Files", "*.txt")
            ]

        )


        if not path:

            return


        counts = [0] * 10


        for record in self.records:

            counts[record["digit"]] += 1


        try:

            with open(

                path,

                "w",

                encoding="utf-8"

            ) as file:


                file.write(
                    "HANDWRITTEN DIGIT ORGANIZER\n"
                )

                file.write("=" * 40 + "\n\n")


                file.write(
                    f"Total recognised digits: {len(self.records)}\n\n"
                )


                file.write("DIGIT FREQUENCY\n")

                file.write("-" * 40 + "\n")


                for digit, count in enumerate(counts):

                    file.write(
                        f"Digit {digit}: {count}\n"
                    )


                file.write("\nRECOGNITION DETAILS\n")

                file.write("-" * 40 + "\n")


                for record in self.sorted_records():

                    file.write(

                        f"ID: {record['id']} | "

                        f"Digit: {record['digit']} | "

                        f"Confidence: {record['confidence']:.1%} | "

                        f"Source: {record['source']} | "

                        f"Time: {record['time_text']}\n"

                    )


            messagebox.showinfo(

                "Saved Successfully",

                "Summary saved as TXT."

            )


        except OSError as error:

            messagebox.showerror(
                "Save Error",
                str(error)
            )


# ==========================================
# START APPLICATION
# ==========================================

def main():

    root = tk.Tk()

    HandwrittenDigitOrganizer(root)

    root.mainloop()


if __name__ == "__main__":

    main()
