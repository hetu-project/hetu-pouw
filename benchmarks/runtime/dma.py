"""Pinned host buffers. Copies can overlap the next batch of model execution."""
import torch
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from queue import Queue
import numpy as np
class DMA:
    def __init__(self):
        self.blocks=Queue()
        self.stream=torch.cuda.Stream()
        self.executor=ThreadPoolExecutor(2)
        for _ in range(2):
            self.blocks.put(torch.empty(64*32*64*4096,dtype=torch.uint16,pin_memory=True))
        self.tail=torch.empty(35*32*512*4096,dtype=torch.uint16,pin_memory=True)
    def send(self,x,fn):
        block=self.blocks.get()
        y=x.contiguous().view(torch.uint16)
        h=block[:y.numel()].view(y.shape)
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            h.copy_(y,non_blocking=True)
            y.record_stream(self.stream)
            event=self.stream.record_event()
        def complete():
            try:
                event.synchronize()
                return fn(h.numpy())
            finally:self.blocks.put(block)
        return self.executor.submit(complete)
    def layers(self,x,fn):
        y=x.contiguous().view(torch.uint16)
        h=self.tail.view(y.shape)
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            h.copy_(y,non_blocking=True)
            y.record_stream(self.stream)
            event=self.stream.record_event()
        def complete():
            event.synchronize()
            return fn(h.numpy())
        return self.executor.submit(complete)
