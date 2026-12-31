"""CustomTkinter interface for fingerprint enrollment and recognition.

Run from the repository root with: python -m gui.app
"""

from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from tkinter import filedialog, messagebox
from typing import Callable

import customtkinter as ctk
from PIL import Image

from database.storage import DATABASE_PATH
from service.fingerprint_service import (
    DECISION_THRESHOLD,
    delete_enrollment,
    enroll_fingerprint,
    identify_fingerprint,
    list_enrollments,
    verify_fingerprint,
)


# Resolve paths from the repository root, independently of the current directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE_DIR = PROJECT_ROOT / "dataset" / "DB1_B"

# Shared color palette used by the interface.
BG = "#0C1422"
CARD = "#152033"
SURFACE = "#1C2A3F"
ACCENT = "#548EFF"
TEXT = "#F0F5FF"
MUTED = "#9AAAC0"
SUCCESS = "#5AD4AA"
DANGER = "#FF818A"


class FingerprintApp(ctk.CTk):
    """Desktop application built on the existing fingerprint service layer."""

    def __init__(self) -> None:
        """Initialize the application window, UI state, and event handlers."""
        super().__init__()

        self.title("Fingerprint Recognition")
        self.geometry("1160x740")
        self.minsize(980, 650)
        self.configure(fg_color=BG)

        # Keep the selected image path and preview object alive for Tkinter.
        self.image_path: Path | None = None
        self.preview_image: ctk.CTkImage | None = None
        # A persistent placeholder prevents deleted Tk images after clearing the preview.
        self.empty_preview = ctk.CTkImage(
            light_image=Image.new("RGBA", (1, 1), (0, 0, 0, 0)),
            size=(1, 1)
        )
        # Store display names separately from SQLite IDs used by the service layer.
        self.enrollments: list[tuple[int, str]] = []
        self.identity_lookup: dict[str, int] = {}
        self.action_buttons: list[ctk.CTkButton] = []
        # Worker threads report their results through a queue to the main UI thread.
        self._busy = False
        self._closed = False
        self._results: Queue = Queue()

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Build the main window before scheduling background UI updates.
        self._build_header()
        self._build_body()
        self._build_footer()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(80, self._poll_results)
        self._refresh_enrollments()

    def _build_header(self) -> None:
        """Build the application title and subtitle."""
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=26, pady=(22, 14))
        header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            header,
            text="FINGERPRINT  /  RECOGNITION",
            font=ctk.CTkFont(size=23, weight="bold"),
            text_color=TEXT,
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            header,
            text="Biometric enrollment, verification and identification",
            font=ctk.CTkFont(size=12),
            text_color=MUTED,
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))

    def _build_body(self) -> None:
        """Build the fingerprint preview and operation tabs."""
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=26)
        body.grid_columnconfigure(0, weight=5)
        body.grid_columnconfigure(1, weight=5)
        body.grid_rowconfigure(0, weight=1)

        # The left panel shows the selected image and the latest operation result.
        preview_card = ctk.CTkFrame(body, fg_color=CARD, corner_radius=16)
        preview_card.grid(row=0, column=0, sticky="nsew", padx=(0, 9))
        preview_card.grid_columnconfigure(0, weight=1)
        preview_card.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            preview_card,
            text="FINGERPRINT PREVIEW",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=MUTED,
        ).grid(row=0, column=0, sticky="w", padx=24, pady=(23, 12))

        image_frame = ctk.CTkFrame(preview_card, fg_color=SURFACE, corner_radius=12)
        image_frame.grid(row=1, column=0, sticky="nsew", padx=24)
        image_frame.grid_columnconfigure(0, weight=1)
        image_frame.grid_rowconfigure(0, weight=1)

        self.image_label = ctk.CTkLabel(
            image_frame,
            text="No image selected\n\nChoose a fingerprint to begin",
            text_color=MUTED,
            font=ctk.CTkFont(size=15),
            image=self.empty_preview,
        )
        self.image_label.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)

        self.file_label = ctk.CTkLabel(
            preview_card,
            text="Supported: TIFF, PNG, JPEG, BMP",
            text_color=MUTED,
            font=ctk.CTkFont(size=12),
            wraplength=410,
        )
        self.file_label.grid(row=2, column=0, pady=(12, 4), padx=20)

        buttons = ctk.CTkFrame(preview_card, fg_color="transparent")
        buttons.grid(row=3, column=0, sticky="ew", padx=24, pady=(6, 18))
        buttons.grid_columnconfigure(0, weight=1)
        buttons.grid_columnconfigure(1, weight=1)

        select_button = ctk.CTkButton(
            buttons,
            text="Select image",
            command=self._select_image,
            fg_color=ACCENT,
            hover_color="#4074DE",
            height=38,
        )
        select_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self._register_button(select_button)

        clear_button = ctk.CTkButton(
            buttons,
            text="Clear image",
            command=self._clear_image,
            fg_color=SURFACE,
            hover_color="#283C58",
            height=38,
        )
        clear_button.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        self._register_button(clear_button)

        result_card = ctk.CTkFrame(preview_card, fg_color=SURFACE, corner_radius=12)
        result_card.grid(row=4, column=0, sticky="ew", padx=24, pady=(0, 24))
        result_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            result_card,
            text="LATEST RESULT",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=MUTED,
        ).grid(row=0, column=0, sticky="w", padx=18, pady=(14, 4))

        self.result_title = ctk.CTkLabel(
            result_card,
            text="Ready",
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=TEXT,
        )
        self.result_title.grid(row=1, column=0, sticky="w", padx=18)

        self.result_detail = ctk.CTkLabel(
            result_card,
            text="Select a fingerprint and choose an action.",
            font=ctk.CTkFont(size=12),
            text_color=MUTED,
            justify="left",
            anchor="w",
            wraplength=420,
        )
        self.result_detail.grid(row=2, column=0, sticky="ew", padx=18, pady=(3, 16))

        # The right panel groups the enrollment, recognition, and management actions.
        operations_card = ctk.CTkFrame(body, fg_color=CARD, corner_radius=16)
        operations_card.grid(row=0, column=1, sticky="nsew", padx=(9, 0))
        operations_card.grid_columnconfigure(0, weight=1)
        operations_card.grid_rowconfigure(1, weight=1)

        head = ctk.CTkFrame(operations_card, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=20, pady=(22, 8))
        head.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            head,
            text="OPERATIONS",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=MUTED,
        ).grid(row=0, column=0, sticky="w")

        self.enrollment_count_label = ctk.CTkLabel(
            head,
            text="0 enrolled",
            font=ctk.CTkFont(size=12),
            text_color=SUCCESS,
        )
        self.enrollment_count_label.grid(row=0, column=1, sticky="e")

        self.tabs = ctk.CTkTabview(operations_card, fg_color="transparent")
        self.tabs.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 14))
        for tab in ("Enroll", "Verify", "Identify", "Manage"):
            self.tabs.add(tab)
        self.tabs.set("Enroll")

        self._build_enroll_tab()
        self._build_verify_tab()
        self._build_identify_tab()
        self._build_manage_tab()

    def _section_text(self, parent, title: str, subtitle: str) -> None:
        """Add a consistent heading and description to an operation tab."""
        ctk.CTkLabel(
            parent,
            text=title,
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=TEXT,
        ).pack(anchor="w", padx=14, pady=(25, 7))
        ctk.CTkLabel(
            parent,
            text=subtitle,
            font=ctk.CTkFont(size=13),
            text_color=MUTED,
            wraplength=380,
            justify="left",
        ).pack(anchor="w", padx=14, pady=(0, 24))

    def _build_enroll_tab(self) -> None:
        """Build the controls for enrolling a new fingerprint template."""
        tab = self.tabs.tab("Enroll")
        self._section_text(
            tab,
            "Enroll a fingerprint",
            "Save a person's name and extracted minutiae in the local SQLite database.",
        )
        ctk.CTkLabel(tab, text="Person name", text_color=TEXT).pack(
            anchor="w", padx=14, pady=(0, 7)
        )
        self.name_entry = ctk.CTkEntry(
            tab,
            placeholder_text="Enter the person's name",
            height=42,
        )
        self.name_entry.pack(fill="x", padx=14, pady=(0, 16))

        button = ctk.CTkButton(
            tab,
            text="Enroll selected fingerprint",
            height=44,
            fg_color=ACCENT,
            hover_color="#4074DE",
            command=self._enroll,
        )
        button.pack(fill="x", padx=14)
        self._register_button(button)
        ctk.CTkLabel(
            tab,
            text="Only the biometric template is stored; the source image is not saved in SQLite.",
            text_color=MUTED,
            wraplength=380,
            justify="left",
        ).pack(anchor="w", padx=14, pady=(25, 0))

    def _build_verify_tab(self) -> None:
        """Build the one-to-one fingerprint verification controls."""
        tab = self.tabs.tab("Verify")
        self._section_text(
            tab,
            "Verify an identity (1:1)",
            "Select an enrolled identity and compare it with the currently selected fingerprint image.",
        )
        ctk.CTkLabel(tab, text="Enrolled identity", text_color=TEXT).pack(
            anchor="w", padx=14, pady=(0, 7)
        )
        self.identity_menu = ctk.CTkOptionMenu(
            tab,
            values=["No enrolled identities"],
            height=42,
            fg_color=SURFACE,
            button_color="#304866",
            button_hover_color="#3E608A",
            state="disabled",
        )
        self.identity_menu.pack(fill="x", padx=14, pady=(0, 16))

        button = ctk.CTkButton(
            tab,
            text="Verify selected fingerprint",
            height=44,
            fg_color=ACCENT,
            hover_color="#4074DE",
            command=self._verify,
        )
        button.pack(fill="x", padx=14)
        self._register_button(button)
        ctk.CTkLabel(
            tab,
            text=f"Decision threshold: {DECISION_THRESHOLD:.6f}",
            text_color=MUTED,
        ).pack(anchor="w", padx=14, pady=(25, 0))

    def _build_identify_tab(self) -> None:
        """Build the one-to-many fingerprint identification controls."""
        tab = self.tabs.tab("Identify")
        self._section_text(
            tab,
            "Identify a fingerprint (1:N)",
            "Compare the selected image against all enrolled templates and return the best accepted identity.",
        )
        button = ctk.CTkButton(
            tab,
            text="Identify selected fingerprint",
            height=44,
            fg_color=ACCENT,
            hover_color="#4074DE",
            command=self._identify,
        )
        button.pack(fill="x", padx=14)
        self._register_button(button)
        ctk.CTkLabel(
            tab,
            text="Identification may take several seconds when multiple fingerprints are enrolled. The window remains responsive.",
            text_color=MUTED,
            wraplength=380,
            justify="left",
        ).pack(anchor="w", padx=14, pady=(25, 0))

    def _build_manage_tab(self) -> None:
        """Build the list of stored identities and their delete actions."""
        tab = self.tabs.tab("Manage")
        self._section_text(
            tab,
            "Manage enrollments",
            "View stored identities or permanently remove a fingerprint template.",
        )
        refresh_button = ctk.CTkButton(
            tab,
            text="Refresh list",
            height=36,
            fg_color=SURFACE,
            hover_color="#283C58",
            command=self._refresh_enrollments,
        )
        refresh_button.pack(fill="x", padx=14, pady=(0, 12))
        self._register_button(refresh_button)

        self.enrollment_list = ctk.CTkScrollableFrame(
            tab,
            fg_color=SURFACE,
            corner_radius=12,
        )
        self.enrollment_list.pack(fill="both", expand=True, padx=14, pady=(0, 12))

    def _build_footer(self) -> None:
        """Build the status indicator and local database label."""
        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=2, column=0, sticky="ew", padx=26, pady=(13, 17))
        footer.grid_columnconfigure(0, weight=1)

        self.status_label = ctk.CTkLabel(
            footer,
            text="Initializing local database...",
            text_color=MUTED,
            font=ctk.CTkFont(size=12),
        )
        self.status_label.grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            footer,
            text=f"SQLite  ·  {DATABASE_PATH.name}",
            text_color=MUTED,
            font=ctk.CTkFont(size=11),
        ).grid(row=0, column=1, sticky="e")

    def _register_button(self, button: ctk.CTkButton) -> None:
        """Track action buttons so they can be disabled during long tasks."""
        self.action_buttons.append(button)

    def _set_busy(self, busy: bool, label: str | None = None) -> None:
        """Disable conflicting actions while a background task is running."""
        self._busy = busy
        state = "disabled" if busy else "normal"
        for button in self.action_buttons:
            if button.winfo_exists():
                button.configure(state=state)
        if busy:
            self.identity_menu.configure(state="disabled")
        else:
            self.identity_menu.configure(
                state="normal" if self.identity_lookup else "disabled"
            )
        if label is not None:
            self.status_label.configure(text=label)

    def _start_task(
        self,
        label: str,
        action: Callable,
        on_success: Callable,
    ) -> None:
        """Execute a database or recognition task without blocking Tkinter."""
        if self._busy or self._closed:
            return

        self._set_busy(True, label)

        def worker() -> None:
            # Never manipulate Tkinter widgets from the background thread.
            try:
                result = action()
            except Exception as error:
                self._results.put((False, str(error), on_success))
            else:
                self._results.put((True, result, on_success))

        Thread(target=worker, daemon=True).start()

    def _poll_results(self) -> None:
        """Transfer background results to the Tkinter main thread."""
        if self._closed:
            return
        try:
            while True:
                # Handle task completion and widget updates on Tkinter's main thread.
                succeeded, payload, callback = self._results.get_nowait()
                self._set_busy(False, "Ready")
                if succeeded:
                    try:
                        callback(payload)
                    except Exception as error:
                        self._show_error(str(error))
                else:
                    self._show_error(payload)
        except Empty:
            pass
        # Poll periodically instead of blocking the event loop.
        self.after(80, self._poll_results)

    def _show_result(self, title: str, detail: str, color: str = TEXT) -> None:
        """Update the result card and status line."""
        self.result_title.configure(text=title, text_color=color)
        self.result_detail.configure(text=detail)
        self.status_label.configure(text=title)

    def _show_error(self, message: str) -> None:
        """Display a failure both in the result card and in a dialog."""
        self._show_result("Operation failed", message, DANGER)
        messagebox.showerror("Fingerprint Recognition", message, parent=self)

    def _require_image(self) -> Path | None:
        """Return the selected image path or warn the user if none is set."""
        if self.image_path is None:
            messagebox.showwarning(
                "No fingerprint selected",
                "Please select a fingerprint image first.",
                parent=self,
            )
        return self.image_path

    def _select_image(self) -> None:
        """Open an image and display an aspect-ratio-preserving preview."""
        start_dir = DEFAULT_IMAGE_DIR if DEFAULT_IMAGE_DIR.is_dir() else PROJECT_ROOT
        filename = filedialog.askopenfilename(
            parent=self,
            title="Select fingerprint image",
            initialdir=str(start_dir),
            filetypes=[
                ("Image files", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp"),
                ("All files", "*.*"),
            ],
        )
        if not filename:
            return
        try:
            with Image.open(filename) as source:
                image = source.convert("RGB")
            # Fit the image inside the preview area without stretching it.
            scale = min(420 / image.width, 360 / image.height, 1.25)
            display_size = (
                max(1, round(image.width * scale)),
                max(1, round(image.height * scale)),
            )
            preview = ctk.CTkImage(
                light_image=image,
                dark_image=image,
                size=display_size,
            )
        except (OSError, ValueError) as error:
            self._show_error(f"Could not open image: {error}")
            return

        # Replace the widget image before changing the retained reference.
        self.image_label.configure(image=preview, text="")
        self.preview_image = preview
        self.image_path = Path(filename)
        self.file_label.configure(
            text=f"{self.image_path.name}  ·  {image.width} × {image.height} px"
        )
        self.status_label.configure(text="Image selected")

    def _clear_image(self) -> None:
        """Clear the selected fingerprint image."""

        # Restore the persistent placeholder before releasing the old preview.
        self.image_label.configure(
            image=self.empty_preview,
            text="No image selected\n\nChoose a fingerprint to begin"
        )

        self.preview_image = None
        self.image_path = None

        self.file_label.configure(
            text="Supported: TIFF, PNG, JPEG, BMP"
        )
        self.status_label.configure(text="Image cleared")

    def _enroll(self) -> None:
        """Validate the input and enroll a fingerprint via the service layer."""
        path = self._require_image()
        if path is None:
            return
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showwarning(
                "Missing name", "Enter a person's name.", parent=self
            )
            return

        def completed(fingerprint_id: int) -> None:
            self._show_result(
                "Enrollment successful",
                f"Name: {name}\nDatabase ID: {fingerprint_id}",
                SUCCESS,
            )
            self.name_entry.delete(0, "end")
            self._refresh_enrollments()

        self._start_task(
            "Generating and saving fingerprint template...",
            lambda: enroll_fingerprint(path, name),
            completed,
        )

    def _verify(self) -> None:
        """Verify the selected image against one enrolled database identity."""
        path = self._require_image()
        if path is None:
            return
        selection = self.identity_menu.get()
        # The dropdown displays names, but verification uses the internal ID.
        fingerprint_id = self.identity_lookup.get(selection)
        if fingerprint_id is None:
            messagebox.showwarning(
                "Missing identity", "Enroll and select an identity first.", parent=self
            )
            return

        def completed(result: tuple[bool, float]) -> None:
            accepted, score = result
            self._show_result(
                "Identity verified" if accepted else "Verification rejected",
                f"Claimed identity: {selection}\nSimilarity score: {score:.4f}\n"
                f"Threshold: {DECISION_THRESHOLD:.6f}",
                SUCCESS if accepted else DANGER,
            )

        self._start_task(
            "Comparing fingerprint with the selected identity...",
            lambda: verify_fingerprint(path, fingerprint_id),
            completed,
        )

    def _identify(self) -> None:
        """Identify the input by searching all stored fingerprint templates."""
        path = self._require_image()
        if path is None:
            return
        if not self.enrollments:
            messagebox.showwarning(
                "Empty database", "Enroll at least one fingerprint first.", parent=self
            )
            return

        def completed(result: tuple[int | None, str | None, float]) -> None:
            fingerprint_id, name, score = result
            if fingerprint_id is None:
                self._show_result(
                    "No matching identity",
                    f"Best similarity score: {score:.4f}\n"
                    f"Threshold: {DECISION_THRESHOLD:.6f}",
                    DANGER,
                )
            else:
                self._show_result(
                    "Identity found",
                    f"Name: {name}\nDatabase ID: {fingerprint_id}\n"
                    f"Similarity score: {score:.4f}",
                    SUCCESS,
                )

        self._start_task(
            f"Searching {len(self.enrollments)} enrolled fingerprints...",
            lambda: identify_fingerprint(path),
            completed,
        )

    def _refresh_enrollments(self) -> None:
        """Reload enrolled identities without blocking the interface."""
        self._start_task(
            "Loading enrolled fingerprints...",
            list_enrollments,
            self._render_enrollments,
        )

    def _render_enrollments(self, records: list[tuple[int, str]]) -> None:
        """Update the identity dropdown and management list from SQLite rows."""
        old_id = self.identity_lookup.get(self.identity_menu.get())
        self.enrollments = records
        self.identity_lookup = {}

        # Show names only; disambiguate duplicate labels while preserving IDs.
        for fingerprint_id, name in records:
            label = name
            counter = 2

            while label in self.identity_lookup:
                label = f"{name} ({counter})"
                counter += 1

            self.identity_lookup[label] = fingerprint_id
        labels = list(self.identity_lookup)
        self.enrollment_count_label.configure(
            text=f"{len(records)} enrolled"
        )

        if labels:
            selected = next(
                (label for label, item_id in self.identity_lookup.items()
                 if item_id == old_id),
                labels[0],
            )
            self.identity_menu.configure(values=labels, state="normal")
            self.identity_menu.set(selected)
        else:
            self.identity_menu.configure(
                values=["No enrolled identities"], state="disabled"
            )
            self.identity_menu.set("No enrolled identities")

        # Rebuild the list so it always reflects the current database state.
        for widget in self.enrollment_list.winfo_children():
            widget.destroy()
        self.action_buttons = [
            button for button in self.action_buttons if button.winfo_exists()
        ]

        if not records:
            ctk.CTkLabel(
                self.enrollment_list,
                text="No fingerprints enrolled yet.",
                text_color=MUTED,
            ).pack(padx=12, pady=24)
            return

        for fingerprint_id, name in records:
            item = ctk.CTkFrame(
                self.enrollment_list,
                fg_color=CARD,
                corner_radius=8,
            )
            item.pack(fill="x", padx=7, pady=5)
            ctk.CTkLabel(
                item,
                text=f"#{fingerprint_id}   {name}",
                text_color=TEXT,
                anchor="w",
            ).pack(side="left", fill="x", expand=True, padx=11, pady=9)
            delete_button = ctk.CTkButton(
                item,
                text="Delete",
                width=74,
                height=30,
                fg_color="#803745",
                hover_color="#A54151",
                # Capture current values to avoid late-binding loop variables.
                command=lambda item_id=fingerprint_id, item_name=name:
                    self._delete(item_id, item_name),
            )
            delete_button.pack(side="right", padx=9, pady=8)
            self._register_button(delete_button)

    def _delete(self, fingerprint_id: int, name: str) -> None:
        """Confirm and delete a stored fingerprint template by database ID."""
        if not messagebox.askyesno(
            "Delete fingerprint",
            f"Permanently delete {name} (ID {fingerprint_id})?\n\n"
            "The saved biometric template will be removed.",
            parent=self,
        ):
            return

        def completed(deleted: bool) -> None:
            if deleted:
                self._show_result(
                    "Enrollment deleted",
                    f"Removed: {name}\nDatabase ID: {fingerprint_id}",
                    SUCCESS,
                )
            else:
                self._show_result(
                    "Not found",
                    f"No enrollment exists with ID {fingerprint_id}.",
                    DANGER,
                )
            self._refresh_enrollments()

        self._start_task(
            "Removing enrollment from SQLite...",
            lambda: delete_enrollment(fingerprint_id),
            completed,
        )

    def _on_close(self) -> None:
        """Prevent closing the window during an active database operation."""
        if self._busy:
            messagebox.showinfo(
                "Operation in progress",
                "Finish the current operation before closing the application.",
                parent=self,
            )
            return
        self._closed = True
        self.destroy()


def main() -> None:
    """Configure the theme and start the desktop application's event loop."""
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    app = FingerprintApp()
    app.mainloop()


if __name__ == "__main__":
    main()
