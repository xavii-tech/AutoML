import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading
import sys
import pandas as pd

from coret import run_basic_automl
from nprepro import label_encode_large_dataset


# =====================================================
# REDIRECT PRINT TO GUI TEXT WIDGET
# =====================================================

class RedirectText:
    def __init__(self, text_widget):
        self.output = text_widget

    def write(self, string):
        self.output.insert(tk.END, string)
        self.output.see(tk.END)

    def flush(self):
        pass


# =====================================================
# LOAD COLUMNS
# =====================================================

def load_columns(path):
    try:
        df = pd.read_csv(path)

        for widget in columns_frame.winfo_children():
            widget.destroy()

        column_vars.clear()
        target_listbox.delete(0, tk.END)

        for col in df.columns:
            target_listbox.insert(tk.END, col)

        for col in df.columns:
            dtype = str(df[col].dtype).upper()

            if "INT" in dtype:
                dtype_label = "INT"
            elif "FLOAT" in dtype:
                dtype_label = "REAL"
            else:
                dtype_label = "ENUM"

            missing_pct = round(df[col].isnull().mean() * 100, 1)

            var = tk.BooleanVar()
            column_vars[col] = var

            row = tk.Frame(columns_frame)
            row.pack(fill="x", padx=5, pady=2)

            tk.Checkbutton(row, variable=var).pack(side="left")
            tk.Label(row, text=col, width=20, anchor="w").pack(side="left")
            tk.Label(row, text=dtype_label, width=10).pack(side="left")
            tk.Label(row, text=f"{missing_pct}% NA", width=10).pack(side="left")

    except Exception as e:
        messagebox.showerror("Error", str(e))


def browse_file():
    file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
    selected_file.set(file_path)

    if file_path:
        load_columns(file_path)


# =====================================================
# START PIPELINE
# =====================================================

def start_pipeline():
    if not selected_file.get():
        messagebox.showerror("Error", "Please select a dataset")
        return

    selected_indices = target_listbox.curselection()

    if not selected_indices:
        messagebox.showerror("Error", "Please select at least one target column")
        return

    global selected_targets
    selected_targets = [target_listbox.get(i) for i in selected_indices]

    threading.Thread(target=run_pipeline, daemon=True).start()


def run_pipeline():
    preprocess_progress.start(10)
    print("\n⏳ Starting pipeline...\n")

    try:
        input_path = selected_file.get()
        df = pd.read_csv(input_path)

        drop_columns = [col for col, var in column_vars.items() if var.get()]

        if drop_columns:
            print(f"\n🗑 Dropping columns: {drop_columns}")
            df.drop(columns=drop_columns, inplace=True)

        temp_file = "temp_after_drop.csv"
        df.to_csv(temp_file, index=False)

        if skip_preprocess.get():
            print("\n🚫 Skipping preprocessing step...")
            processed_file = temp_file
        else:
            processed_file = "preprocessed_dataset.csv"

            label_encode_large_dataset(
                input_csv=temp_file,
                output_csv=processed_file,
                outlier_method=outlier_option.get()
            )

        preprocess_progress.stop()

        open_main_automl(
            dataset_path=processed_file,
            target=selected_targets,
            problem=problem_type_var.get()
        )

    except Exception as e:
        print("Error:", e)
        preprocess_progress.stop()


# =====================================================
# AUTOML WINDOW
# =====================================================

def open_main_automl(dataset_path, target, problem):
    global root2, automl_text, automl_progress

    root2 = tk.Toplevel()
    root2.title("AutoML – Main")
    root2.geometry("600x880")

    tk.Label(root2, text="AutoML", font=("Arial", 16, "bold")).pack(pady=10)

    tk.Label(root2, text="Dataset Path").pack()
    tk.Label(root2, text=dataset_path, fg="blue").pack()

    tk.Label(root2, text="Target Column(s)").pack()
    tk.Label(root2, text=", ".join(target), fg="green").pack()

    tk.Label(root2, text="Problem Type").pack()
    tk.Label(root2, text=problem, fg="purple").pack()

    cpu_var = tk.IntVar(value=100)

    tk.Label(root2, text="CPU Utilization (%)").pack()
    tk.Scale(root2, from_=10, to=100, orient="horizontal", variable=cpu_var).pack()

    automl_progress = ttk.Progressbar(root2, length=150, mode='indeterminate')
    automl_progress.pack(pady=10)

    tk.Button(
        root2,
        text="Run AutoML",
        bg="#1976d2",
        fg="white",
        command=lambda: threading.Thread(
            target=run_automl,
            args=(dataset_path, target, problem, cpu_var.get()),
            daemon=True
        ).start()
    ).pack(pady=10)

    automl_text = tk.Text(root2, height=28, width=110)
    automl_text.pack(pady=10)

    sys.stdout = RedirectText(automl_text)


# =====================================================
# RUN AUTOML
# =====================================================

def run_automl(dataset_path, target, problem, cpu_percent):
    automl_progress.start(10)
    print("\n⏳ Training started...\n")

    try:
        results = run_basic_automl(
            dataset_path,
            target,
            problem,
            cpu_percent
        )

        best_model, all_results, _, _, mae, rmse, r2, _, _, best_params, total_time = results

        print("\n================ RESULTS ================\n")

        if problem == "Regression":
            for name, score in sorted(all_results, key=lambda x: x[1]):
                print(f"{name:<30} Avg RMSE: {round(score, 4)}")

            print("\nBest Model:", best_model[0])
            print("MAE:", round(mae, 4))
            print("RMSE:", round(rmse, 4))
            print("R2:", round(r2, 4))

        else:
            for name, score in sorted(all_results, key=lambda x: x[1], reverse=True):
                print(f"{name:<30} Avg Accuracy: {round(score, 4)}")

            print("\nBest Model:", best_model[0])
            print("Accuracy:", round(best_model[1], 4))

        print("\n🔧 Optimized Parameters:")
        for k, v in best_params.items():
            print(f"{k} : {v}")

        print(f"\n⏱ Total Training Time: {total_time} seconds")

    except Exception as e:
        print("Error:", e)

    automl_progress.stop()


# =====================================================
# MAIN WINDOW (SCROLLABLE)
# =====================================================

root1 = tk.Tk()
root1.title("AutoML – Preprocessing Step")
root1.geometry("900x700")

# ===== Scrollable Layout =====
main_canvas = tk.Canvas(root1)
main_scrollbar = tk.Scrollbar(root1, orient="vertical", command=main_canvas.yview)
scrollable_frame = tk.Frame(main_canvas)

scrollable_frame.bind(
    "<Configure>",
    lambda e: main_canvas.configure(scrollregion=main_canvas.bbox("all"))
)

main_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
main_canvas.configure(yscrollcommand=main_scrollbar.set)

main_canvas.pack(side="left", fill="both", expand=True)
main_scrollbar.pack(side="right", fill="y")

# Mouse wheel scroll
def _on_mousewheel(event):
    main_canvas.yview_scroll(int(-1*(event.delta/120)), "units")

main_canvas.bind_all("<MouseWheel>", _on_mousewheel)

# ===== Variables =====
selected_file = tk.StringVar()
column_vars = {}
outlier_option = tk.StringVar(value="None")
problem_type_var = tk.StringVar(value="Regression")
skip_preprocess = tk.BooleanVar()

# ===== UI Elements =====

tk.Label(scrollable_frame, text="AutoML", font=("Arial", 16, "bold")).pack(pady=10)

tk.Label(scrollable_frame, text="Select Dataset").pack()
tk.Entry(scrollable_frame, textvariable=selected_file, width=85).pack(pady=5)
tk.Button(scrollable_frame, text="Browse", command=browse_file).pack(pady=5)

tk.Label(scrollable_frame, text="Select Target Column(s)", font=("Arial", 12, "bold")).pack(pady=5)
target_listbox = tk.Listbox(scrollable_frame, selectmode=tk.MULTIPLE, height=6)
target_listbox.pack(pady=5, fill="x", padx=20)

tk.Label(scrollable_frame, text="Problem Type").pack()
tk.OptionMenu(scrollable_frame, problem_type_var, "Regression", "Classification").pack()

tk.Checkbutton(scrollable_frame, text="Skip Preprocessing", variable=skip_preprocess).pack(pady=5)

tk.Label(scrollable_frame, text="Ignored Columns", font=("Arial", 12, "bold")).pack(pady=15)

columns_container = tk.Frame(scrollable_frame)
columns_container.pack(fill="both", expand=True, padx=10)

canvas = tk.Canvas(columns_container)
scrollbar = tk.Scrollbar(columns_container, orient="vertical", command=canvas.yview)
columns_frame = tk.Frame(canvas)

columns_frame.bind(
    "<Configure>",
    lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
)

canvas.create_window((0, 0), window=columns_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)

canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

tk.Label(scrollable_frame, text="Outlier Removal Method").pack()
tk.OptionMenu(scrollable_frame, outlier_option, "None", "IQR", "ZScore").pack()

tk.Button(scrollable_frame, text="Run Pipeline", bg="#1976d2", fg="white", command=start_pipeline).pack(pady=20)

preprocess_progress = ttk.Progressbar(scrollable_frame, length=150, mode='indeterminate')
preprocess_progress.pack(pady=10)

preprocess_text = tk.Text(scrollable_frame, height=10, width=110)
preprocess_text.pack(pady=10)

sys.stdout = RedirectText(preprocess_text)

root1.mainloop()
