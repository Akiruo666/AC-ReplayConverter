"""AC Replay Converter: the window. The work is done in convert.py, in a background thread."""
import multiprocessing
import os
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from convert import Cancelled, convert, default_target
from v16 import AlreadyNew, Replay16, ReplayError

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:                          # works without it, only dropping files does not
    TkinterDnD = None

TITLE = "AC Replay Converter"
EXT = ".acreplay"
READY, DONE, SKIPPED, FAILED = "Ready", "Done", "Skipped", "Failed"


def megabytes(n):
    return "%.2f GB" % (n / 1e9) if n >= 1e9 else "%.1f MB" % (n / 1e6)


class Item:
    def __init__(self, source):
        self.source, self.size = source, os.path.getsize(source)
        self.name = os.path.basename(default_target(source))
        self.folder = None                   # None: follows the folder chosen for all files
        self.state, self.detail, self.new_size = READY, "", None


class App:
    def __init__(self, root):
        self.root, self.items, self.messages = root, {}, queue.Queue()
        self.worker, self.stop = None, threading.Event()
        self.editing = None                  # row whose name is in the name box
        root.title(TITLE)
        root.geometry("980x560")
        root.minsize(760, 420)
        main = ttk.Frame(root, padding=10)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(1, weight=1)

        bar = ttk.Frame(main)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.buttons = [ttk.Button(bar, text="Add files...", command=self.add_files),
                        ttk.Button(bar, text="Add folder...", command=self.add_folder),
                        ttk.Button(bar, text="Remove from list", command=self.remove)]
        for b in self.buttons:
            b.pack(side="left", padx=(0, 6))
        ttk.Label(bar, text="or drop replays here" if TkinterDnD else "").pack(side="left", padx=6)

        table = ttk.Frame(main)
        table.grid(row=1, column=0, sticky="nsew")
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)
        columns = (("source", "Original", 250), ("size", "Size", 80), ("name", "New name", 250), ("new", "New size", 110),
                   ("state", "Status", 230))
        self.tree = ttk.Treeview(table, columns=[c[0] for c in columns], show="headings", selectmode="extended")
        for key, label, width in columns:
            self.tree.heading(key, text=label)
            self.tree.column(key, width=width, anchor="e" if key in ("size", "new") else "w", stretch=key not in ("size", "new"))
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(table, command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.show_selected())
        self.tree.bind("<Delete>", lambda e: self.remove())

        box = ttk.LabelFrame(main, text="Where the new files go", padding=8)
        box.grid(row=2, column=0, sticky="ew", pady=8)
        box.columnconfigure(1, weight=1)
        ttk.Label(box, text="Folder for all files").grid(row=0, column=0, sticky="w")
        self.folder = tk.StringVar()
        self.folder_entry = ttk.Entry(box, textvariable=self.folder)
        self.folder_entry.grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(box, text="Browse...", command=self.pick_folder).grid(row=0, column=2)
        ttk.Label(box, text="Empty: next to the original").grid(row=1, column=1, sticky="w", padx=6)
        ttk.Label(box, text="Selected file: new name").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.name = tk.StringVar()
        self.name_entry = ttk.Entry(box, textvariable=self.name, state="disabled")
        self.name_entry.grid(row=2, column=1, sticky="ew", padx=6, pady=(6, 0))
        self.name_entry.bind("<Return>", lambda e: self.apply_name())
        self.name_entry.bind("<FocusOut>", lambda e: self.apply_name())
        self.save_as = ttk.Button(box, text="Save as...", command=self.pick_target, state="disabled")
        self.save_as.grid(row=2, column=2, pady=(6, 0))

        foot = ttk.Frame(main)
        foot.grid(row=3, column=0, sticky="ew")
        foot.columnconfigure(0, weight=1)
        self.bar = ttk.Progressbar(foot, maximum=1000)
        self.bar.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.go = ttk.Button(foot, text="Convert", command=self.start)
        self.go.grid(row=0, column=1)
        self.status = tk.StringVar(value="Originals are never changed or deleted.")
        ttk.Label(foot, textvariable=self.status, wraplength=940).grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))

        if TkinterDnD:
            root.drop_target_register(DND_FILES)
            root.dnd_bind("<<Drop>>", lambda e: self.add(root.tk.splitlist(e.data)))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    # ---------------------------------------------------------------- list
    def busy(self):
        return self.worker is not None

    def add_files(self):
        self.add(filedialog.askopenfilenames(title="Replays", filetypes=[("Assetto Corsa replays", "*" + EXT), ("All files", "*")]))

    def add_folder(self):
        folder = filedialog.askdirectory(title="Folder with replays")
        if folder:
            self.add([folder])

    def add(self, paths):
        if self.busy():
            return
        known = {os.path.normcase(i.source) for i in self.items.values()}
        found, new = [], 0
        for p in paths:
            if os.path.isdir(p):
                found += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(EXT))
            elif os.path.isfile(p):
                found.append(p)
        for p in found:
            p = os.path.abspath(p)
            if os.path.normcase(p) in known:
                continue
            known.add(os.path.normcase(p))
            item = Item(p)
            try:
                Replay16(p).close()
            except AlreadyNew:
                item.state, item.detail = SKIPPED, "has the new format already"
            except (ReplayError, OSError) as exc:
                item.state, item.detail = FAILED, str(exc)
            self.items[self.tree.insert("", "end")] = item
            new += 1
        for row in self.items:
            self.draw(row)
        if new:
            self.status.set("%d replays in the list. Originals are never changed or deleted." % len(self.items))

    def remove(self):
        if self.busy():
            return
        for row in self.tree.selection():
            self.tree.delete(row)
            del self.items[row]
        self.show_selected()

    def draw(self, row):
        i = self.items[row]
        new = "%s (%.0f×)" % (megabytes(i.new_size), i.size / i.new_size) if i.new_size else ""
        state = i.state + (": " + i.detail if i.detail else "")
        name = os.path.join(i.folder, i.name) if i.folder else i.name
        self.tree.item(row, values=(os.path.basename(i.source), megabytes(i.size), name, new, state))

    def selected(self):
        rows = self.tree.selection()
        return rows[0] if len(rows) == 1 else None

    def show_selected(self):
        row = self.selected()
        on = "normal" if row and not self.busy() else "disabled"
        self.editing = row
        self.name_entry.configure(state=on)
        self.save_as.configure(state=on)
        self.name.set(self.items[row].name if row else "")
        if row and self.items[row].detail:
            self.status.set(self.items[row].detail)

    def apply_name(self):
        row = self.editing
        if self.busy() or row not in self.items:
            return
        name = self.name.get().strip()
        if not name or any(c in name for c in '<>:"/\\|?*'):
            self.name.set(self.items[row].name)
            return
        if not name.lower().endswith(EXT):
            name += EXT
        self.set_target(row, name, self.items[row].folder)

    def set_target(self, row, name, folder):
        i = self.items[row]
        if (name, folder) == (i.name, i.folder):
            return
        i.name, i.folder = name, folder
        if i.state == DONE or (i.state == SKIPPED and i.detail == "the new name exists already"):
            i.state, i.detail, i.new_size = READY, "", None      # can be converted again under the other name
        self.draw(row)
        if row == self.editing:
            self.name.set(name)

    def pick_target(self):
        row = self.selected()
        if not row:
            return
        i = self.items[row]
        path = filedialog.asksaveasfilename(title="New file", initialdir=os.path.dirname(self.target(i)), initialfile=i.name,
                                            defaultextension=EXT, filetypes=[("Assetto Corsa replays", "*" + EXT)],
                                            confirmoverwrite=False)
        if path:
            folder, name = os.path.split(os.path.abspath(path))
            self.set_target(row, name, folder)

    def pick_folder(self):
        folder = filedialog.askdirectory(title="Folder for the new files")
        if folder:
            self.folder.set(os.path.abspath(folder))

    def target(self, i):
        return os.path.join(i.folder or self.folder.get().strip() or os.path.dirname(i.source), i.name)

    # ------------------------------------------------------------- convert
    def start(self):
        if self.busy():
            self.stop.set()
            self.go.configure(state="disabled")
            self.status.set("Stopping...")
            return
        self.apply_name()
        todo, used = [], set()
        for row, i in self.items.items():
            if i.state == DONE or (i.state == SKIPPED and "format" in i.detail):
                continue
            target = self.target(i)
            if os.path.normcase(os.path.abspath(target)) in used:
                messagebox.showerror(TITLE, "Two replays would get the same new file:\n%s\n\nGive one of them another name." % target)
                return
            used.add(os.path.normcase(os.path.abspath(target)))
            todo.append((row, i.source, target))
        if not todo:
            self.status.set("Nothing to convert: add original replays first.")
            return
        exist = [t for t in todo if os.path.exists(t[2])]
        overwrite = False
        if exist:
            names = "\n".join(os.path.basename(t[2]) for t in exist[:8]) + ("\n..." if len(exist) > 8 else "")
            answer = messagebox.askyesnocancel(TITLE, "These files exist already:\n\n%s\n\nReplace them? (No: skip these replays)" % names)
            if answer is None:
                return
            overwrite = answer
            if not answer:
                for row, _s, _t in exist:
                    self.items[row].state, self.items[row].detail = SKIPPED, "the new name exists already"
                    self.draw(row)
                todo = [t for t in todo if t not in exist]
                if not todo:
                    return
        self.stop.clear()
        self.worker = threading.Thread(target=self.work, args=(todo, overwrite), daemon=True)
        for b in self.buttons:
            b.configure(state="disabled")
        self.folder_entry.configure(state="disabled")
        self.show_selected()
        self.go.configure(text="Stop")
        self.worker.start()

    def work(self, todo, overwrite):
        total = sum(self.items[row].size for row, _s, _t in todo) or 1
        before = 0
        for row, source, target in todo:
            size = self.items[row].size
            self.messages.put(("state", row, "Converting", "", None))

            def progress(part, before=before, size=size):
                self.messages.put(("progress", (before + part * size) / total))
            try:
                r = convert(source, target, overwrite, progress, self.stop.is_set)
                self.messages.put(("state", row, DONE, " ".join(r.warnings), r.new_size))
            except Cancelled:
                self.messages.put(("state", row, READY, "", None))
                break
            except AlreadyNew:
                self.messages.put(("state", row, SKIPPED, "has the new format already", None))
            except Exception as exc:         # one bad file must not stop the others
                self.messages.put(("state", row, FAILED, str(exc) or type(exc).__name__, None))
            before += size
        self.messages.put(("end",))

    def poll(self):
        try:
            while True:
                m = self.messages.get_nowait()
                if m[0] == "progress":
                    self.bar["value"] = 1000 * m[1]
                elif m[0] == "state":
                    i = self.items[m[1]]
                    i.state, i.detail, i.new_size = m[2:]
                    self.draw(m[1])
                    if m[2] == "Converting":
                        self.status.set("Converting %s..." % os.path.basename(i.source))
                else:
                    self.finished()
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def finished(self):
        self.worker = None
        for b in self.buttons:
            b.configure(state="normal")
        self.folder_entry.configure(state="normal")
        self.go.configure(text="Convert", state="normal")
        self.bar["value"] = 0
        self.show_selected()
        done = [i for i in self.items.values() if i.state == DONE]
        failed = sum(i.state == FAILED for i in self.items.values())
        text = "%d converted: %s became %s." % (len(done), megabytes(sum(i.size for i in done)),
                                                megabytes(sum(i.new_size for i in done))) if done else "Nothing converted."
        self.status.set(text + (" %d failed: select one to see why." % failed if failed else "")
                        + " The originals are still there; play a new file in the game before you delete one.")

    def close(self):
        if self.busy() and not messagebox.askyesno(TITLE, "Stop converting and close?"):
            return
        self.stop.set()
        if self.worker:
            self.worker.join(10)             # lets it remove its unfinished file
        self.root.destroy()


def main():
    multiprocessing.freeze_support()
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":    # the build checks the finished exe with this
        import test_convert
        sys.exit(0 if test_convert.run() else 1)
    root = TkinterDnD.Tk() if TkinterDnD else tk.Tk()
    app = App(root)
    app.add(sys.argv[1:])
    root.mainloop()


if __name__ == "__main__":
    main()
