import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk
from PIL import Image, ImageDraw, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import pickle
import random
import math

# Importă funcțiile din main.py
from main import combinari, activare, strat_neuroni, retea
from main import one_hot, derivata, sgd_step, predict_digit, evaluate_acc

# ============================================
# CULORI (din proiectul anterior)
# ============================================
bg_color = "#E5D9F2"
btn_color = "#8967B3"
btn_text = "white"
accent_color = "#FF8C42"

# ============================================
# VARIABILE GLOBALE
# ============================================
train_x = None
train_y = None
test_x = None
test_y = None
structura_retea = None
selected_train_ids = []
selected_val_ids = []

istoric_erori = []
istoric_epoci = []

# Variabile desenare
old_x = None
old_y = None
image = None
draw_obj = None

# Widget-uri
fig = None
ax = None
line_plot = None
canvas_graph = None
progress_bar = None
status_label = None
data_info_label = None
draw_canvas = None
result_label = None
confidence_label = None


# INCARCARE DATE


def read_csv_mnist(filepath):
    import csv

    X=[]
    Y=[]

    with open(filepath, "r") as f:
        reader=csv.reader(f)
        next(reader)

        for row in reader:
            if not row:
                continue
            label=int(row[0])
            Y.append(label)

            pixels=[]
            for i in range(1, 785):
                val= float(row[i])/255.0
                pixels.append(val)

            X.append(pixels)
    return X, Y

def load_mnist_from_file():
    global train_x, train_y

    path=filedialog.askopenfilename( title="Alege fisierul CSV", filetypes=(("CSV files", "*.csv"),))

    if not path:
        return

    try:
        status_label.config(text= "Documentul se incarca...", fg="orange")
        root. update_idletasks()
        train_x, train_y = read_csv_mnist(path)

        if not train_y:
            messagebox.showerror("Eroare", "Fisierul trebuie sa contina labels pe prima coloana!")
            return

        update_data_info()
        status_label.config(text= "Fisier incarcat!", fg="green")

    except Exception as e:
        status_label.config(text= "Eroare la incarcare!", fg="red")


def update_data_info():
    """Info doar pentru TRAIN; validarea se face intern pe 20% din subset."""
    if train_x and train_y:
        info_text = (
            "Date încărcate:\n"
            f"{len(train_y)} imagini\n"
            "Testare pe 20% din subsetul ales"
        )
        data_info_label.config(text=info_text, fg="green")
    else:
        data_info_label.config(text="Nicio dată încărcată", fg="red")


# RETEA


def init_random_weights(nin, nout):
    limita=1.0/math.sqrt(nin+1.0)
    ponderi=[]

    for i in range(nout):
        row=[]
        for j in range(nin):
            w=random.uniform(-limita,limita)
            row.append(w)
        ponderi.append(row)

    return ponderi


def create_network():
    global structura_retea

    if train_x is None:
        messagebox.showerror("Eroare", "Incarca datele MNIST!")
        return

    try:
        nr_hidden = int(entry_hidden.get())
        nr_neuroni = int(entry_neurons.get())
    except:
        messagebox.showerror("Eroare", "Valori invalide!")
        return

    structura_retea = []

    structura_retea.append({
        'ponderi': init_random_weights(784, nr_neuroni),
        'method': 'sum',
        'func': 'sigmoid',
        'theta': 0.0,
        'g': 1.0,
        'a': 1.0
    })

    for i in range(nr_hidden - 1):
        structura_retea.append({
            'ponderi': init_random_weights(nr_neuroni, nr_neuroni),
            'method': 'sum',
            'func': 'sigmoid',
            'theta': 0.0,
            'g': 1.0,
            'a': 1.0
        })

    structura_retea.append({
        'ponderi': init_random_weights(nr_neuroni, 10),
        'method': 'sum',
        'func': 'sigmoid',
        'theta': 0.0,
        'g': 1.0,
        'a': 1.0
    })

    messagebox.showinfo("Succes", f"Rețea creată: 784 → {nr_neuroni}×{nr_hidden} → 10")


# ANTRENAMENT

def start_training():

    global structura_retea, istoric_erori, istoric_epoci, selected_train_ids, selected_test_ids

    if structura_retea is None:
        messagebox.showerror("Eroare", "Creeaza reteaua!")
        return
    if train_x is None or train_y is None:
        messagebox.showerror("Eroare", "Încarcă fisierul CVS!")
        return

    try:
        epochs = int(entry_epochs.get())
        lr = float(entry_lr.get())
        batch_size = int(entry_batch.get())
        nr_samples = int(entry_samples.get())
    except:
        messagebox.showerror("Eroare", "Valori invalide!")
        return

    nr_samples = max(10, min(nr_samples, len(train_y)))


    digit_to_idx = {d: [] for d in range(10)}
    for i, y in enumerate(train_y):
        if 0 <= y <= 9:
            digit_to_idx[y].append(i)
    for d in range(10):
        random.shuffle(digit_to_idx[d])

    base = nr_samples // 10 # cate ex din fiec cifra
    rest_digits  = nr_samples % 10  # primele x cifre primesc un ex in plus
    selected_by_digit = {d: [] for d in range(10)}

    for d in range(10):
        nr_ex = base + (1 if d < rest_digits else 0)
        selected_by_digit[d] = digit_to_idx[d][:nr_ex]


    train_ids, val_ids = [], []
    for d in range(10):
        ids = selected_by_digit[d]
        random.shuffle(ids)
        m=len(ids)
        if m<=1:
            k=m
        else:
            k = max(1, int(0.8 * m))
        train_ids += ids[:k] # pana la poz k exclusiv
        val_ids   += ids[k:] # de la poz k la final
    random.shuffle(train_ids)
    random.shuffle(val_ids)

    n_train = len(train_ids)
    n_val   = len(val_ids)
    global selected_train_ids, selected_val_ids
    selected_train_ids = train_ids[:]  # copie a listei pt tabel
    selected_val_ids = val_ids[:]


    istoric_erori = []
    istoric_epoci = []
    btn_train.config(state='disabled')
    btn_create.config(state='disabled')
    progress_bar['value'] = 0

    state = {
        "epoch": 0,
        "i": 0,                         # index în interiorul epocii curente (pe subsetul de TRAIN)
        "indices": train_ids[:],        # antrenăm doar pe 80%
        "sum_error": 0.0,
        "epochs": epochs,
        "lr": lr,
        "nr_samples": n_train,
        "steps_per_tick": max(1, min(50, batch_size))
    }
    random.shuffle(state["indices"])

    def train_step():
        if state["epoch"] >= state["epochs"]:
            btn_train.config(state='normal')
            btn_create.config(state='normal')
            progress_bar['value'] = 100
            status_label.config(text="Antrenament finalizat!", fg="green")

            # TESTARE
            if n_val > 0:
                val_x = [train_x[i] for i in val_ids]
                val_y = [train_y[i] for i in val_ids]
                acc_val = evaluate_acc(val_x, val_y, structura_retea)
                messagebox.showinfo(
                    "Finalizat",
                    f"Eroare finală (medie pe train): {istoric_erori[-1]:.4f}\n"
                    f"Acuratețe pe val (20%, {n_val} imagini): {acc_val*100:.1f}%"
                )
            return

        steps = 0
        while steps < state["steps_per_tick"] and state["i"] < state["nr_samples"]:
            idx = state["indices"][state["i"]]   # index real în train_x/train_y
            x = train_x[idx]
            y = train_y[idx]

            # eroarea medie patratica
            toate_iesiri, _ = retea(x, structura_retea)
            out = toate_iesiri[-1]
            y_true = one_hot(y, 10)
            err = sum((out[j] - y_true[j])**2 for j in range(10)) / 10.0
            state["sum_error"] += err

            sgd_step(x, y, structura_retea, lr=state["lr"])

            state["i"] += 1
            steps += 1

        if state["i"] >= state["nr_samples"]: # final de epoca
            avg_err = state["sum_error"] / state["nr_samples"]
            istoric_epoci.append(state["epoch"] + 1)
            istoric_erori.append(avg_err)
            update_graph()

            state["epoch"] += 1
            state["i"] = 0
            state["sum_error"] = 0.0
            random.shuffle(state["indices"])

        total_steps = state["epochs"] * state["nr_samples"]
        done_steps = state["epoch"] * state["nr_samples"] + state["i"]
        progress_bar['value'] = (done_steps / total_steps) * 100.0

        root.after(1, train_step)

    root.after(1, train_step)



def update_graph():
    global line_plot

    if not istoric_erori:
        return

    line_plot.set_data(istoric_epoci, istoric_erori)
    ax.relim()
    ax.autoscale_view()
    canvas_graph.draw()

def show_subset_table():

    if train_x is None or train_y is None:
        messagebox.showerror("Eroare", "Incarca fisierul CVS!")
        return
    if (not selected_train_ids) and (not selected_val_ids):
        messagebox.showerror("Eroare", "Porneste antrenarea!")
        return

    cols = ["label"] + [f"pixel{i}" for i in range(784)]

    win = tk.Toplevel(root)
    win.title("Date CVS selectate")
    win.configure(bg=bg_color)

    tk.Label(win, text="TRAIN 80% VAL 20%",
             font=("Arial", 12, "bold"), bg=bg_color, fg=btn_color).pack(pady=6)

    frame = tk.Frame(win, bg=bg_color)
    frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    xscroll = ttk.Scrollbar(frame, orient="horizontal")
    yscroll = ttk.Scrollbar(frame, orient="vertical")

    tv = ttk.Treeview(frame, columns=cols, show="headings",
                      xscrollcommand=xscroll.set, yscrollcommand=yscroll.set, height=24)
    xscroll.config(command=tv.xview)
    yscroll.config(command=tv.yview)

    tv.grid(row=0, column=0, sticky="nsew")
    xscroll.grid(row=1, column=0, sticky="ew")
    yscroll.grid(row=0, column=1, sticky="ns")

    frame.grid_rowconfigure(0, weight=1)
    frame.grid_columnconfigure(0, weight=1)

    # headere & lățimi
    tv.heading("label", text="label")
    tv.column("label", width=50, anchor="center")
    for i in range(784):
        name = f"pixel{i}"
        tv.heading(name, text=name)
        tv.column(name, width=40, anchor="center")  # poți micșora la 40 dacă vrei

    tv.tag_configure("valrow", background="#EFE3FF")

    def format_norm(vec):
        return [f"{float(v):.3}" for v in vec]

    for idx in selected_train_ids:
        label = train_y[idx]
        row = [label] + format_norm(train_x[idx])
        tv.insert("", tk.END, values=row)

    for idx in selected_val_ids:
        label = train_y[idx]
        row = [label] + format_norm(train_x[idx])
        tv.insert("", tk.END, values=row, tags=("valrow",))

def show_results_plot():
    """Deschide o fereastră cu un grafic: verde=corect, roșu=predicții (pe setul de validare 20%)."""
    global structura_retea, selected_val_ids

    if structura_retea is None:
        messagebox.showerror("Eroare", "Creează/antrenează rețeaua înainte de a vedea rezultatele.")
        return
    if not selected_val_ids:
        messagebox.showerror("Eroare", "Nu există un set de validare selectat.\nRulează antrenarea (se face 80/20).")
        return

    # construim setul de validare din indecșii aleși la start_training()
    val_x = [train_x[i] for i in selected_val_ids]
    val_y = [train_y[i] for i in selected_val_ids]

    # obținem predicțiile
    y_pred = []
    for x in val_x:
        p, _ = predict_digit(x, structura_retea)
        y_pred.append(p)

    # pentru lizibilitate, limităm la primele N puncte (poți crește dacă vrei)
    N = min(500, len(val_y))
    xs = list(range(N))
    y_true_plot = val_y[:N]
    y_pred_plot = y_pred[:N]

    # fereastra nouă + canvas matplotlib
    win = tk.Toplevel(root)
    win.title("📈 Rezultate validare (20%)")
    win.configure(bg=bg_color)

    tk.Label(win, text="Verde = etichete corecte • Roșu = predicții",
             font=("Arial", 11, "bold"), bg=bg_color, fg=btn_color).pack(pady=6)

    fig_res, ax_res = plt.subplots(figsize=(8, 4))
    fig_res.patch.set_facecolor('white')

    # desenează liniile suprapuse
    ax_res.plot(xs, y_true_plot, color="green", linewidth=1.5, label="Corect (y)")
    ax_res.plot(xs, y_pred_plot, color="red", linewidth=1.2, alpha=0.9, label="Predicție (ŷ)")

    # estetică
    ax_res.set_ylim(-0.5, 9.5)
    ax_res.set_yticks(list(range(10)))
    ax_res.set_xlabel("Exemplul #")
    ax_res.set_ylabel("Cifra (0–9)")
    ax_res.set_title("Validare 20% — suprapunere y (verde) vs ŷ (roșu)")
    ax_res.grid(True, alpha=0.3)
    ax_res.legend(loc="upper right")

    canvas_res = FigureCanvasTkAgg(fig_res, master=win)
    canvas_res.draw()
    canvas_res.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)



#DESENARE + TESTARE

def paint(event):
    global old_x, old_y

    if old_x and old_y:
        draw_canvas.create_line(old_x, old_y, event.x, event.y,
                                width=15, fill="black",
                                capstyle=tk.ROUND, smooth=tk.TRUE)
        draw_obj.line([old_x, old_y, event.x, event.y],
                      fill="black", width=15)

    old_x = event.x
    old_y = event.y


def reset_coords(event):
    global old_x, old_y
    old_x = None
    old_y = None


def clear_drawing():
    global image, draw_obj

    draw_canvas.delete("all")
    image = Image.new("L", (280, 280), "white")
    draw_obj = ImageDraw.Draw(image)
    result_label.config(text="?")
    confidence_label.config(text="Desenează o cifră")


def recognize_drawn():
    global image, structura_retea

    if structura_retea is None:
        messagebox.showerror("Eroare", "Creeaza si antreneaza reteaua!")
        return

    img_resized = image.resize((28, 28), Image.Resampling.LANCZOS)
    img_array = np.array(img_resized)  # matr de pixeli
    img_array = 255 - img_array  # invers. cul.
    img_normalized = img_array.flatten() / 255.0
    inputs = img_normalized.tolist()

    cifra, outputs = predict_digit(inputs, structura_retea)
    confidence = outputs[cifra] * 100

    result_label.config(text=str(cifra))
    confidence_label.config(text=f"Încredere: {confidence:.1f}%")

def save_model():
    global structura_retea
    if structura_retea is None:
        messagebox.showerror("Eroare", "Nu există retea!")
        return
    path = filedialog.asksaveasfilename(
        title="Salvează modelul",
        defaultextension=".pkl",
        filetypes=[("Pickle model", "*.pkl"), ("All files", "*.*")]
    )
    if not path:
        return
    try:
        import pickle
        with open(path, "wb") as f:
            pickle.dump(structura_retea, f)
        messagebox.showinfo("Salvat", f"Model salvat: {path}")
    except Exception as e:
        messagebox.showerror("Eroare", f"Nu am putut salva modelul:\n{e}")

def load_model():
    global structura_retea
    path = filedialog.askopenfilename(
        title="Încarcă modelul",
        filetypes=[("Pickle model", "*.pkl"), ("All files", "*.*")]
    )
    if not path:
        return
    try:
        import pickle
        with open(path, "rb") as f:
            structura_retea = pickle.load(f)
        messagebox.showinfo("Încărcat", f"Model încărcat din:\n{path}")
    except Exception as e:
        messagebox.showerror("Eroare", f"Nu am putut încărca modelul:\n{e}")


#INTERFATA


root = tk.Tk()
root.title("MNIST - OCR")
root.geometry("1400x850")
root.configure(bg=bg_color)

#TITLU
title_frame = tk.Frame(root, bg=btn_color, height=50)
title_frame.pack(fill=tk.X)
title_frame.pack_propagate(False)

tk.Label(title_frame, text="RECUNOASTERE CIFRE",
         font=("Arial", 20, "bold"), bg=btn_color, fg="white").pack(pady=10)

# FRAME PRINCIPAL
main_frame = tk.Frame(root, bg=bg_color)
main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

# STANGA
left_frame = tk.Frame(main_frame, bg=bg_color, width=400)
left_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))

# DATE
data_frame = tk.LabelFrame(left_frame, text="INCARCARE DATE",
                           font=("Arial", 11, "bold"), bg=bg_color,
                           fg=btn_color, padx=10, pady=10)
data_frame.pack(fill=tk.X, pady=(0, 10))

tk.Button(data_frame, text="Incarca CSV",
          command=load_mnist_from_file,
          bg=accent_color, fg="white", font=("Arial", 11, "bold"),
          padx=10, pady=8).pack(pady=5)

tk.Button(data_frame, text="Previzualizeaza TRAIN/TEST",
          command=show_subset_table,
          bg=btn_color, fg="white", font=("Arial", 10, "bold"),
          padx=10, pady=6).pack(pady=5)



data_info_label = tk.Label(data_frame, text="Nicio data incarcata",
                           font=("Arial", 9), bg=bg_color, fg="red")
data_info_label.pack(pady=5)

# 2. CONFIGURARE RETEA
config_frame = tk.LabelFrame(left_frame, text="CONFIGURARE RETEA",
                             font=("Arial", 11, "bold"), bg=bg_color,
                             fg=btn_color, padx=10, pady=10)
config_frame.pack(fill=tk.X, pady=(0, 10))

tk.Label(config_frame, text="Straturi Ascunse:", font=("Arial", 10, "bold"),
         bg=bg_color).grid(row=0, column=0, sticky=tk.W, pady=5)
entry_hidden = tk.Entry(config_frame, width=10, justify="center")
entry_hidden.grid(row=0, column=1, padx=5)
entry_hidden.insert(0, "2")

tk.Label(config_frame, text="Neuroni/Strat:", font=("Arial", 10, "bold"),
         bg=bg_color).grid(row=1, column=0, sticky=tk.W, pady=5)
entry_neurons = tk.Entry(config_frame, width=10, justify="center")
entry_neurons.grid(row=1, column=1, padx=5)
entry_neurons.insert(0, "128")

btn_create = tk.Button(config_frame, text="CREEAZA RETEA",
                       command=create_network,
                       bg=btn_color, fg="white", font=("Arial", 10, "bold"),
                       padx=10, pady=5)
btn_create.grid(row=2, column=0, columnspan=2, pady=10, sticky="ew")

# 3. ANTRENAMENT
train_frame = tk.LabelFrame(left_frame, text="ANTRENAMENT",
                            font=("Arial", 11, "bold"), bg=bg_color,
                            fg=btn_color, padx=10, pady=10)
train_frame.pack(fill=tk.X, pady=(0, 10))

tk.Label(train_frame, text="Epoci:", font=("Arial", 10, "bold"),
         bg=bg_color).grid(row=0, column=0, sticky=tk.W, pady=3)
entry_epochs = tk.Entry(train_frame, width=10, justify="center")
entry_epochs.grid(row=0, column=1, padx=5)
entry_epochs.insert(0, "3")

tk.Label(train_frame, text="Learning Rate:", font=("Arial", 10, "bold"),
         bg=bg_color).grid(row=1, column=0, sticky=tk.W, pady=3)
entry_lr = tk.Entry(train_frame, width=10, justify="center")
entry_lr.grid(row=1, column=1, padx=5)
entry_lr.insert(0, "0.1")

tk.Label(train_frame, text="Sample size:", font=("Arial", 10, "bold"),
         bg=bg_color).grid(row=2, column=0, sticky=tk.W, pady=3)
entry_samples = tk.Entry(train_frame, width=10, justify="center")
entry_samples.grid(row=2, column=1, padx=5)
entry_samples.insert(0, "1000")

tk.Label(train_frame, text="Batch Size:", font=("Arial", 10, "bold"),
         bg=bg_color).grid(row=3, column=0, sticky=tk.W, pady=3)
entry_batch = tk.Entry(train_frame, width=10, justify="center")
entry_batch.grid(row=3, column=1, padx=5)
entry_batch.insert(0, "50")

btn_train = tk.Button(train_frame, text="INCEPE ANTRENAMENT",
                      command=start_training,
                      bg="#5cb85c", fg="white", font=("Arial", 11, "bold"),
                      padx=10, pady=8)
btn_train.grid(row=4, column=0, columnspan=2, pady=10, sticky="ew")

progress_bar = ttk.Progressbar(train_frame, length=300, mode='determinate')
progress_bar.grid(row=5, column=0, columnspan=2, pady=5, sticky="ew")

status_label = tk.Label(train_frame, text="Gata de antrenare",
                        font=("Arial", 9), bg=bg_color, fg="blue")
status_label.grid(row=6, column=0, columnspan=2)

btn_show_results = tk.Button(train_frame, text="📈 Arată rezultate",
                             command=show_results_plot,
                             bg=btn_color, fg="white", font=("Arial", 10, "bold"),
                             padx=10, pady=6)
btn_show_results.grid(row=7, column=0, columnspan=2, pady=8, sticky="ew")

#SALVARE MODEL
model_frame = tk.LabelFrame(left_frame, text="Model", font=("Arial", 11, "bold"),
                            bg=bg_color, fg=btn_color, padx=10, pady=10)
model_frame.pack(fill=tk.X, pady=(0, 10))

tk.Button(model_frame, text="Salveaza Model", command=save_model,
          bg=btn_color, fg="white", font=("Arial", 10, "bold"),
          padx=10, pady=6).grid(row=0, column=0, padx=4, pady=4, sticky="we")

tk.Button(model_frame, text="Incarca Model", command=load_model,
          bg=accent_color, fg="white", font=("Arial", 10, "bold"),
          padx=10, pady=6).grid(row=0, column=1, padx=4, pady=4, sticky="we")


# GRAFIC
center_frame = tk.Frame(main_frame, bg="white", width=500, relief=tk.RIDGE, bd=2)
center_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

tk.Label(center_frame, text="EVOLUTIE EROARE",
         font=("Arial", 13, "bold"), bg="white", fg=btn_color).pack(pady=10)

fig, ax = plt.subplots(figsize=(6, 5))
fig.patch.set_facecolor('white')
ax.set_xlabel("Epoca")
ax.set_ylabel("Eroare Medie")
ax.grid(True, alpha=0.3)
line_plot, = ax.plot([], [], 'r-', linewidth=2, marker='o')

canvas_graph = FigureCanvasTkAgg(fig, center_frame)
canvas_graph.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

# TESTARE
right_frame = tk.Frame(main_frame, bg=bg_color, width=350)
right_frame.pack(side=tk.LEFT, fill=tk.BOTH)

test_frame = tk.LabelFrame(right_frame, text="TESTARE",
                           font=("Arial", 11, "bold"), bg=bg_color,
                           fg=btn_color, padx=10, pady=10)
test_frame.pack(fill=tk.BOTH, expand=True)

canvas_frame = tk.Frame(test_frame, bg="white", relief=tk.RIDGE, bd=3)
canvas_frame.pack(pady=10)

draw_canvas = tk.Canvas(canvas_frame, width=280, height=280, bg="white", cursor="cross")
draw_canvas.pack()

image = Image.new("L", (280, 280), "white")
draw_obj = ImageDraw.Draw(image)

draw_canvas.bind("<B1-Motion>", paint)
draw_canvas.bind("<ButtonRelease-1>", reset_coords)

btn_frame = tk.Frame(test_frame, bg=bg_color)
btn_frame.pack(pady=10)

tk.Button(btn_frame, text="RECUNOASTE",
          command=recognize_drawn,
          bg=btn_color, fg="white", font=("Arial", 11, "bold"),
          padx=15, pady=6).pack(side=tk.LEFT, padx=5)

tk.Button(btn_frame, text="STERGE",
          command=clear_drawing,
          bg="#d9534f", fg="white", font=("Arial", 11, "bold"),
          padx=15, pady=6).pack(side=tk.LEFT, padx=5)

result_frame = tk.Frame(test_frame, bg="white", relief=tk.RIDGE, bd=2)
result_frame.pack(fill=tk.X, pady=10)

result_label = tk.Label(result_frame, text="?",
                        font=("Arial", 42, "bold"),
                        bg="white", fg=btn_color)
result_label.pack(pady=8)

confidence_label = tk.Label(result_frame, text="Deseneaza o cifra",
                            font=("Arial", 10), bg="white")
confidence_label.pack(pady=5)


root.mainloop()