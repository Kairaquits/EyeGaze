import tkinter as tk

window = tk.Tk()
window.attributes('-fullscreen', True)
canvas = tk.Canvas(window, bg="black", highlightthickness=0, bd=0 )
canvas.pack( fill ="both", expand="true")

window.bind("<Escape>", lambda event: window.destroy())

width = window.winfo_screenwidth()
height = window.winfo_screenheight()

x_pos = [width * 0.1, width * 0.5, width * 0.9]
y_pos = [height * 0.1, height * 0.5, height * 0.9]

pairs = [(x, y) for y in y_pos for x in x_pos]


def show_dot(i):
    x,y = pairs[i]
    r = 40
    
    dot = canvas.create_oval( x-r, y-r, x+r, y+r, fill="red")

    return dot


current = 0

def clicked(event):
    canvas.tag_unbind(dot, "<Button-1>")
    window.after(2000, next_dot)


def next_dot():
    global current, dot

    canvas.delete(dot)
    current += 1

    if current < len(pairs):
        dot = show_dot(current)
        canvas.tag_bind(dot, "<Button-1>", clicked)
    else:
        window.after(100, window.destroy)


canvas.create_text(
    width / 2, 50,
    text="Look at the dot, click it, and wait a couple seconds",
    fill="white",
    font=("Arial", 20)
)

dot = show_dot(current)
canvas.tag_bind(dot, "<Button-1>", clicked)

window.mainloop()