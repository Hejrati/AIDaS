"""Path validation, controls and worker handling shared by both compiler views."""

from __future__ import annotations

import os
from pathlib import Path
import threading
from tkinter import filedialog, messagebox

from aidas.utils.filesystem import existing_directory, normalize_path_input


class CompilerPresentationMixin:
    """Share compiler interactions while each view owns its layout and lifecycle."""

    MAX_COMPILE_EVENTS_PER_POLL = 200

    @staticmethod
    def _expanded_path(value: str | os.PathLike) -> Path:
        """Use one canonical spelling for inputs, defaults, and workbook paths."""
        return Path(normalize_path_input(value)).resolve()

    @staticmethod
    def _existing_directory(value: str | os.PathLike | None) -> Path | None:
        return existing_directory(value)

    def _accept_compiler_folder(self, path: Path, default_filename: str) -> None:
        """Follow a changed input folder only while the workbook path is the default."""
        self._accepted_input_folder = str(path)
        self.input_var.set(str(path))
        current_output = self.output_var.get().strip()
        previous_default = getattr(self, "_default_output_path", None)
        custom_output = bool(
            current_output and previous_default is not None
            and self._expanded_path(current_output) != self._expanded_path(previous_default)
        )
        if not self._output_user_selected and not custom_output:
            self._default_output_path = str(path / default_filename)
            self.output_var.set(self._default_output_path)

    def _browse_input(self) -> None:
        initial_dir = (
            self._existing_directory(self.input_var.get())
            or self._existing_directory(self._accepted_input_folder)
            or Path.home()
        )
        selected = filedialog.askdirectory(
            title="Select a folder containing group and subject results",
            initialdir=str(initial_dir),
            parent=self,
        )
        if selected:
            self.set_input_folder(selected)

    def _output_dialog_defaults(self, default_filename: str) -> tuple[str, str]:
        """Preserve the selected workbook name and start in a usable directory."""
        value = normalize_path_input(self.output_var.get())
        path = self._expanded_path(value) if value else None
        directory = self._existing_directory(path.parent) if path is not None else None
        if directory is None:
            directory = self._existing_directory(self.input_var.get()) or Path.home()
        return str(directory), path.name if path is not None and path.name else default_filename

    def _validate_compiler_paths(
        self, *, output_name: str, short_name: str,
    ) -> tuple[Path, Path] | None:
        """Commit canonical input and output paths only after both are valid."""
        root_folder = self._existing_directory(self.input_var.get())
        if root_folder is None:
            messagebox.showerror(
                "Missing folder",
                "Choose an existing folder containing group and subject results.",
                parent=self,
            )
            return None
        output_text = normalize_path_input(self.output_var.get())
        if not output_text:
            messagebox.showerror(
                "Missing output",
                f"Choose where to save the {output_name}.",
                parent=self,
            )
            return None
        output_path = self._expanded_path(output_text)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".xlsx")
        elif output_path.suffix.lower() != ".xlsx":
            messagebox.showerror(
                "Invalid output",
                f"The {short_name} must use the .xlsx file extension.",
                parent=self,
            )
            return None
        if not output_path.parent.is_dir():
            messagebox.showerror(
                "Invalid output folder",
                f"Choose an existing folder for the {short_name}.",
                parent=self,
            )
            return None
        self._accepted_input_folder = str(root_folder)
        self.input_var.set(str(root_folder))
        self.output_var.set(str(output_path))
        return root_folder, output_path

    def _set_running(self, running: bool) -> None:
        self._running = bool(running)
        state = "disabled" if running else "normal"
        for control in (
            self.input_entry,
            self.input_browse_button,
            self.include_fovea_checkbox,
            self.output_entry,
            self.output_browse_button,
        ):
            control.configure(state=state)

    def _open_input_folder(self) -> None:
        if self._running or self.set_input_folder(self.input_var.get()):
            return
        self.input_var.set(self._accepted_input_folder)
        messagebox.showerror(
            "Invalid folder",
            "Enter an existing folder path.",
            parent=self,
        )

    def _compiler_function(self):
        # Step 5 keeps the workbook dependency lazy until compilation starts.
        from aidas.services.step4_compiler import compile_step4_results

        return compile_step4_results

    def _start_compiler(self, root_folder, output_path, include_fovea, *, thread_name):
        self._clear_log()
        self._set_running(True)
        self._worker = None
        try:
            self._worker = threading.Thread(
                target=self._compile_worker,
                args=(root_folder, output_path, include_fovea),
                name=thread_name,
                daemon=True,
            )
            self._worker.start()
        except Exception as exc:
            # A failed start produces no terminal queue event. Restore the
            # controls immediately instead of leaving the view waiting for it.
            self._worker = None
            self._compilation_failed(exc)

    def _compile_worker(
        self,
        root_folder: Path,
        output_path: Path,
        include_fovea: bool,
    ) -> None:
        def emit(message: object) -> None:
            self._events.put(("log", str(message)))

        def report_progress(completed: int, total: int, message: str) -> None:
            self._events.put(("progress", (completed, total, message)))

        try:
            result = self._compiler_function()(
                root_folder,
                output_path,
                include_fovea=include_fovea,
                log_callback=emit,
                progress_callback=report_progress,
            )
        except Exception as exc:
            self._events.put(("error", exc))
            return
        self._events.put(("success", result))

    def _drain_compile_events(self) -> None:
        # Consume a bounded snapshot so a busy worker cannot monopolize Tk.
        # Keep log/progress/completion boundaries in order, but insert adjacent
        # log lines together to avoid a state toggle and scroll for every line.
        messages = []
        pending = min(self._events.qsize(), self.MAX_COMPILE_EVENTS_PER_POLL)
        for _ in range(pending):
            kind, payload = self._events.get_nowait()
            if kind == "log":
                messages.append(str(payload))
                continue
            if messages:
                self._append_log("\n".join(messages))
                messages.clear()
            if kind == "progress":
                self._update_progress(payload)
            elif kind == "success":
                self._compilation_succeeded(payload)
            elif kind == "error":
                self._compilation_failed(payload)
        if messages:
            self._append_log("\n".join(messages))

    def _update_progress(self, payload: object) -> None:
        try:
            completed_value, total_value, message_value = payload
            total = max(1, int(total_value))
            completed = min(total, max(0, int(completed_value)))
        except (TypeError, ValueError):
            return
        self.progress.configure(maximum=total, value=completed)
        percentage = round((completed / total) * 100)
        message = str(message_value).strip() or self.COMPILER_PROGRESS_MESSAGE
        self.status_var.set(f"{message} ({percentage}%)")

    def _clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _append_log(self, message: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"{message}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")
