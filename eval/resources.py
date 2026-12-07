"""Sample device-wide memory, including vLLM worker processes."""
import threading
import os
import psutil


class ResourceMonitor:
    def __init__(self):
        self.stop_event=threading.Event();self.peak_vram=None;self.peak_rss=0
        try:
            if os.environ.get('CUDA_VISIBLE_DEVICES')=='':raise RuntimeError('CPU-only process')
            import pynvml
            pynvml.nvmlInit();self.nvml=pynvml
            self.handle=pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.nvml=None
        self.thread=threading.Thread(target=self.sample,daemon=True)

    def sample(self):
        while not self.stop_event.is_set():
            if self.nvml:
                used=self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used
                self.peak_vram=max(self.peak_vram or 0,used)
            try:
                process=psutil.Process()
                rss=sum(p.memory_info().rss for p in [process]+process.children(recursive=True) if p.is_running())
                self.peak_rss=max(self.peak_rss,rss)
            except psutil.Error: pass
            self.stop_event.wait(.1)

    def start(self):self.thread.start()
    def close(self):self.stop_event.set();self.thread.join()
