import tkinter as tk
from tkinter import simpledialog

def instruct():
    tk.messagebox.showinfo("Calibration instructions",  
                           "Look at the red circle, click it, and wait a few seconds to calibrate.\n" \
                           "For best results, be at eye level with your screen!\n"
                           "You may exit any time using the <esc> button.")

def show_accuracy(accuracy):
    resp = tk.messagebox.askyesnocancel(f"Your accuracy is {accuracy:.2f}% \n Click Yes to proceed, No to recalibrate, or Cancel to exit.")
    return resp 

def get_duration():
    duration = simpledialog.askinteger(
        "Tracking Duration",
        "Enter tracking duration in minutes (3–30):",
        minvalue=3,
        maxvalue=30
    )
    return duration

def show_completion():
    tk.messagebox.showinfo("Tracking completed.")