import os
import shutil
import pickle
import cv2
from tkinter import (
    Tk, Button, filedialog, messagebox, Entry,
    Label, Frame, Canvas, Scrollbar, VERTICAL, RIGHT, Y, LEFT, BOTH
)
from deepface import DeepFace
from PIL import Image, ImageTk

# Constants
KNOWN_FACES_DIR = "known_faces"
EMBEDDINGS_DIR = "embeddings"
THUMBNAIL_SIZE = (120, 120)
COLUMNS_PER_ROW = 5
EMBEDDING_MODEL = "Facenet"  # or any supported model

# Ensure directories exist
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

def save_embedding(filename, embedding):
    path = os.path.join(EMBEDDINGS_DIR, filename + ".pkl")
    with open(path, "wb") as f:
        pickle.dump(embedding, f)

def load_embedding(filename):
    path = os.path.join(EMBEDDINGS_DIR, filename + ".pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None

def compute_embedding(image_path):
    obj = DeepFace.represent(img_path=image_path, model_name=EMBEDDING_MODEL, enforce_detection=False)
    if obj and len(obj) > 0:
        return obj[0]["embedding"]
    return None

def recognize_from_file(image_path, highlight_callback):
    test_embedding = compute_embedding(image_path)
    if test_embedding is None:
        messagebox.showerror("Error", "No face detected.")
        highlight_callback(None)
        return

    best_match = None
    lowest_distance = float("inf")

    for filename in os.listdir(KNOWN_FACES_DIR):
        embedding = load_embedding(filename)
        if embedding is None:
            known_path = os.path.join(KNOWN_FACES_DIR, filename)
            embedding = compute_embedding(known_path)
            if embedding is not None:
                save_embedding(filename, embedding)
            else:
                continue

        dot = sum(a * b for a, b in zip(test_embedding, embedding))
        norm_test = sum(a * a for a in test_embedding) ** 0.5
        norm_known = sum(a * a for a in embedding) ** 0.5
        cosine_similarity = dot / (norm_test * norm_known) if (norm_test * norm_known) > 0 else 0
        cosine_distance = 1 - cosine_similarity

        if cosine_distance < lowest_distance:
            lowest_distance = cosine_distance
            best_match = filename

    threshold = 0.4
    if best_match and lowest_distance < threshold:
        messagebox.showinfo("Result", f"Match found: {best_match} (distance: {lowest_distance:.4f})")
        highlight_callback(best_match)
    else:
        messagebox.showinfo("Result", "No match found.")
        highlight_callback(None)

def recognize_face(highlight_callback):
    test_path = filedialog.askopenfilename(title="Select a test image")
    if not test_path:
        messagebox.showwarning("Cancelled", "No test image selected.")
        return
    recognize_from_file(test_path, highlight_callback)

def search_faces(keyword, canvas, container, highlight=None):
    for widget in container.winfo_children():
        widget.destroy()

    all_faces = os.listdir(KNOWN_FACES_DIR)
    images = []

    if highlight and highlight in all_faces:
        all_faces.remove(highlight)
        all_faces.insert(0, highlight)

    row = col = 0
    for filename in all_faces:
        if keyword.lower() in filename.lower() or filename == highlight:
            img_path = os.path.join(KNOWN_FACES_DIR, filename)
            try:
                img = Image.open(img_path)
                img.thumbnail(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(img)
                images.append(photo)

                bg_color = "#3e3e3e" if filename != highlight else "#007acc"
                fg_color = "#ffffff" if filename != highlight else "#ffeb3b"

                wrapper = Frame(container, bg=bg_color, pady=5, padx=5)
                lbl = Label(wrapper, image=photo, text=filename, compound="top",
                            bg=bg_color, fg=fg_color, font=("Segoe UI", 9, "bold"))
                lbl.pack()
                wrapper.grid(row=row, column=col, padx=10, pady=10)

                col += 1
                if col >= COLUMNS_PER_ROW:
                    col = 0
                    row += 1
            except Exception as e:
                print(f"Could not load image {filename}: {e}")

    canvas.image_refs = images

def main_gui():
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    root = Tk()
    root.title("Face Recognition App")
    window_width = 850
    window_height = 650
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    x = int((screen_width / 2) - (window_width / 2))
    y = int((screen_height / 2) - (window_height / 2))
    root.geometry(f"{window_width}x{window_height}+{x}+{y}")

    root.configure(bg="#2b2b2b")

    Label(root, text="Face Recognition App", font=("Segoe UI", 18, "bold"),
          bg="#2b2b2b", fg="#ffffff").pack(pady=10)

    canvas_frame = Frame(root)
    canvas_frame.pack(pady=10, fill=BOTH, expand=True)

    canvas = Canvas(canvas_frame, bg="#1e1e1e", highlightthickness=0)
    canvas.pack(side=LEFT, fill=BOTH, expand=True)

    scrollbar = Scrollbar(canvas_frame, orient=VERTICAL, command=canvas.yview)
    scrollbar.pack(side=RIGHT, fill=Y)

    canvas.configure(yscrollcommand=scrollbar.set)

    container = Frame(canvas, bg="#1e1e1e")
    canvas.create_window((0, 0), window=container, anchor="nw")

    def update_scroll_region(event):
        canvas.configure(scrollregion=canvas.bbox("all"))

    def on_mousewheel(event):
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    container.bind("<Configure>", update_scroll_region)
    canvas.bind_all("<MouseWheel>", on_mousewheel)

    search_entry = Entry(root, width=40, font=("Segoe UI", 12))
    search_entry.pack(pady=10)

    def upload_known_face():
        file_path = filedialog.askopenfilename(title="Select a face image to upload")
        if file_path:
            filename = os.path.basename(file_path)
            dest_path = os.path.join(KNOWN_FACES_DIR, filename)
            shutil.copy(file_path, dest_path)

            embedding = compute_embedding(dest_path)
            if embedding is not None:
                save_embedding(filename, embedding)
                messagebox.showinfo("Upload Successful", f"{filename} added with embedding cached.")
            else:
                messagebox.showwarning("Warning", f"Face not detected in {filename}. Uploaded without embedding cache.")
            
            search_faces(search_entry.get(), canvas, container)
        else:
            messagebox.showwarning("Cancelled", "No file selected.")

    Button(root, text="Upload Face", command=upload_known_face,
           width=30, pady=10, bg="#4CAF50", fg="white",
           font=("Segoe UI", 11, "bold")).pack(pady=5)

    Button(root, text="Recognize Face from File",
           command=lambda: recognize_face(lambda match: search_faces(search_entry.get(), canvas, container, match)),
           bg="#2196F3", fg="white", font=("Segoe UI", 11), padx=15).pack(pady=5)

 

    def on_search_key(event):
        search_faces(search_entry.get(), canvas, container)

    search_entry.bind("<KeyRelease>", on_search_key)

    Button(root, text="Exit", command=root.quit, width=30, pady=10,
           bg="#f44336", fg="white", font=("Segoe UI", 11, "bold")).pack(pady=10)

    search_faces("", canvas, container)

    root.mainloop()

if __name__ == "__main__":
    main_gui()
