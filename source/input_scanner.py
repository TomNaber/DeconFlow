"""Interruptible folder discovery, isolated from the editor and batch workers."""
import multiprocessing
import threading

from source.scene_io import discover


def scan_folders(connection):
    # Reuse the reader runtime across completed scans. A blocked native reader
    # can be interrupted by discarding this read-only process and its pipe.
    with connection:
        while True:
            try:
                folder = connection.recv()
            except EOFError:
                return
            messages = []
            try:
                folder = folder.resolve()
                scenes = discover(folder, messages.append, recursive=True) if folder.is_dir() else []
            except Exception as error:
                messages.append(str(error))
                scenes = []
            connection.send((folder, scenes, list(map(str, messages))))


class FolderScanner:
    def __init__(self, events):
        self.events = events
        self.process = None
        self.connection = None

    def close(self):
        if self.process is not None:
            if self.process.is_alive():
                self.process.kill()
            self.process.join(timeout=0.1)
            self.connection.close()
            self.connection = self.process = None

    def start(self, folder, generation):
        if not folder:
            self.events.put(("scan", generation, folder, [], []))
            return
        try:
            if self.process is None or not self.process.is_alive():
                self.close()
                context = multiprocessing.get_context("spawn")
                parent, child = context.Pipe()
                process = context.Process(target=scan_folders, args=(child,), daemon=True)
                try:
                    process.start()
                except Exception:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.process, self.connection = process, parent
            connection = self.connection
            connection.send(folder)
        except Exception as error:
            self.close()
            self.events.put(("scan", generation, folder, [], [str(error)]))
            return

        def receive():
            try:
                result = connection.recv()
            except (OSError, EOFError) as error:
                result = (folder, [], [str(error) or "Image scanner stopped unexpectedly."])
            self.events.put(("scan", generation, *result))

        threading.Thread(target=receive, daemon=True).start()
