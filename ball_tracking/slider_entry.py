"""A number box for a slider: type a value instead of dragging. Used by the controller and the digital twin GUIs."""
from tkinter import ttk


def make_entry(parent, var, low, high, integer=False, width=7, on_commit=None):
    """An Entry showing `var`. Type a number and press Enter (or click elsewhere) to set it.

    The value is limited to [low, high], the slider's range. Call entry.show() whenever the slider may have
    moved: it refreshes the text, except while you are typing in the box. on_commit() runs after a typed value is set.
    """
    entry = ttk.Entry(parent, width=width, justify="right")
    state = {"edited": False}

    def text_of(value):
        return str(int(round(value))) if integer else f"{value:.2f}"

    def typing():
        try:
            return entry.focus_get() is entry
        except KeyError:       # focus is on a popup Tk cannot name
            return False

    def show(force=False):
        if force or not typing():
            entry.delete(0, "end")
            entry.insert(0, text_of(var.get()))
            state["edited"] = False

    def commit(event=None):
        if not state["edited"]:
            return
        try:
            value = float(entry.get().replace(",", "."))
        except ValueError:
            show(force=True)            # not a number: put the old value back
            return
        value = min(max(value, low), high)
        var.set(round(value) if integer else value)
        show(force=True)
        if on_commit:
            on_commit()

    entry.bind("<Key>", lambda event: state.update(edited=True) if event.keysym not in ("Return", "Tab") else None)
    entry.bind("<Return>", commit)
    entry.bind("<FocusOut>", commit)
    entry.show = show
    show(force=True)
    return entry
