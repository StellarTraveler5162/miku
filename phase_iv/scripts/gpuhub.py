"""gpuhub: make a training loop survive interruptions on the gpuhub GPU platform.

A job can be stopped at any time with a few minutes' notice (SIGTERM, then SIGKILL) and is
then started again from the beginning of its command. This module saves what is in memory
(model, optimizer, scheduler, scaler, your extra state, the step and all RNG states)
periodically and on SIGTERM, and restores it on start, so the loop continues where it was.

    import gpuhub
    state = gpuhub.resume(model=model, optimizer=opt, scheduler=sched, scaler=scaler,
                          extra={"epoch": 0})       # restores everything if a checkpoint exists
    for step in state.steps(total_steps):           # starts at the restored step
        loss = train_step(...)
        gpuhub.progress(step, loss=loss)            # progress.jsonl for the platform

- Saves every `every_min` minutes (default 10), at the end, and on SIGTERM at the next step
  boundary (or after 60 s if a step takes longer, at most half of $GPUHUB_GRACE_SECONDS, the
  platform's time from SIGTERM to SIGKILL), then exits with 143. With your own loop, call
  state.boundary() after each step instead of iterating over state.steps().
- Checkpoints go to $GPUHUB_CHECKPOINT_DIR (./checkpoints when it is not set, so the same code
  runs on your laptop): two fixed files, gpuhub-a and gpuhub-b, written in turn, each
  atomically (temporary file + os.replace), and a pointer file gpuhub-latest.json naming the
  newest. The directory never grows (results synced back to storage are never deleted there).
- Anything with state_dict()/load_state_dict() can be registered by keyword, e.g. a sampler:
  gpuhub.resume(model=m, sampler=my_sampler). `extra` is a dict saved as it is (keep it
  picklable); after resume() it holds the restored values (state.extra is the same dict).
- Distributed (torchrun, one node): every rank restores; only rank 0 saves and reports
  progress. On SIGTERM the other ranks wait (up to `rank_wait` s, default 120) until rank 0's
  save is in the pointer file before they exit, because torchrun stops all workers once one
  exits. This needs the ranks to share the checkpoint directory (same node) and to step in
  lockstep (DDP). Pass the unwrapped model (ddp_model.module). For FSDP/DeepSpeed use the
  framework's own checkpointing and call only gpuhub.progress().
- It never prints from the signal handler, and a closed stdout/stderr (a dead `tee`) does not
  stop the save: if your own print fails after SIGTERM, the helper still saves and exits 143.
- HF Trainer: keep its own checkpointing (save_steps, resume_from_checkpoint) and add
  callbacks=[gpuhub.HFProgressCallback()].
- Jobs whose results are their state (each image or shard written = one step) need no
  checkpoint of memory: on start they skip what exists, and after writing step N they call
  gpuhub.saved(N), which tells the platform what is saved (as a checkpoint save does).

Standard library only; torch and numpy are used when they are installed. 给人看：gpuhub 平台的断点续训小工具。
"""

import glob
import json
import math
import os
import pickle
import random
import signal
import sys
import threading
import time

__all__ = ["resume", "progress", "saved", "State", "checkpoint_dir", "HFProgressCallback"]
__version__ = "1.3"

PROGRESS_EVERY_S = 10.0  # at most one progress line per this many seconds (first and save lines always)
TERM_TIMEOUT_S = 60.0  # after SIGTERM, save within this long even if the step does not end
RANK_WAIT_S = 120.0  # how long ranks > 0 wait for rank 0's save after SIGTERM
_PREFIX = "gpuhub-step"  # pre-1.1 checkpoint names, still read
_SLOTS = ("gpuhub-a", "gpuhub-b")
_POINTER = "gpuhub-latest.json"

try:  # optional
    import torch  # type: ignore
except ImportError:  # pragma: no cover - depends on the environment
    torch = None
try:  # optional
    import numpy  # type: ignore
except ImportError:  # pragma: no cover
    numpy = None


def checkpoint_dir():
    """$GPUHUB_CHECKPOINT_DIR, or ./checkpoints outside the platform."""
    return os.environ.get("GPUHUB_CHECKPOINT_DIR") or os.path.join(os.getcwd(), "checkpoints")


def _rank():
    try:
        return int(os.environ.get("RANK", "0"))
    except ValueError:
        return 0


def _ext():
    return ".pt" if torch is not None else ".pkl"


def _dump(payload, f):
    if torch is not None:
        torch.save(payload, f)
    else:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def _load(path):
    with open(path, "rb") as f:
        if torch is not None and path.endswith(".pt"):
            try:
                return torch.load(f, map_location="cpu", weights_only=False)
            except TypeError:  # torch < 1.13 has no weights_only
                f.seek(0)
                return torch.load(f, map_location="cpu")
        return pickle.load(f)


def _rng_state():
    rng = {"python": random.getstate()}
    if numpy is not None:
        rng["numpy"] = numpy.random.get_state()
    if torch is not None:
        rng["torch"] = torch.get_rng_state()
        try:
            if torch.cuda.is_available():
                rng["cuda"] = torch.cuda.get_rng_state_all()
        except Exception:  # no usable CUDA: nothing to save
            pass
    return rng


def _set_rng_state(rng):
    if "python" in rng:
        random.setstate(rng["python"])
    if numpy is not None and "numpy" in rng:
        numpy.random.set_state(rng["numpy"])
    if torch is not None and "torch" in rng:
        torch.set_rng_state(rng["torch"])
        try:
            if "cuda" in rng and torch.cuda.is_available() and len(rng["cuda"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(rng["cuda"])
        except Exception:
            pass


def _say(msg):
    """Print to stderr, never failing (a dead tee must not unwind the loop)."""
    try:
        print("gpuhub: " + msg, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def _exit_143():
    """Exit 143 even when stdout/stderr are broken (Python would otherwise exit 120)."""
    for name in ("stdout", "stderr"):
        f = getattr(sys, name, None)
        try:
            if f is not None:
                f.flush()
        except (OSError, ValueError):
            try:
                setattr(sys, name, open(os.devnull, "w"))
            except OSError:
                pass
    raise SystemExit(143)


def _replace_atomic(directory, name, write):
    """Write directory/name through a fixed temporary name, fsync, os.replace, fsync dir."""
    final = os.path.join(directory, name)
    tmp = os.path.join(directory, "." + name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)  # a file is complete or absent, never half-written
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    try:
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _read_pointer(directory):
    try:
        with open(os.path.join(directory, _POINTER), encoding="utf-8") as f:
            p = json.load(f)
        if p.get("file") in [s + e for s in _SLOTS for e in (".pt", ".pkl")]:
            return p
    except (OSError, ValueError, AttributeError):
        pass
    return None


def _candidates(directory):
    """Checkpoint files to try, best first: the pointer's slot, the other slot, old names."""
    out = []
    p = _read_pointer(directory)
    if p is not None:
        out.append(os.path.join(directory, p["file"]))
    slots = [os.path.join(directory, s + e) for s in _SLOTS for e in (".pt", ".pkl")]
    out += sorted((f for f in slots if os.path.exists(f) and f not in out), key=os.path.getmtime, reverse=True)
    return out + _checkpoints(directory)


def _checkpoints(directory):
    """Pre-1.1 checkpoint files (gpuhub-stepNNN), newest (highest step) first."""
    found = []
    for p in glob.glob(os.path.join(directory, _PREFIX + "*")):
        name = os.path.basename(p)
        stem, ext = os.path.splitext(name)
        if ext not in (".pt", ".pkl") or not stem[len(_PREFIX):].isdigit():
            continue  # temporary files and anything else
        found.append((int(stem[len(_PREFIX):]), p))
    return [p for _, p in sorted(found, reverse=True)]


_progress_file = None
_last_progress = 0.0
_last_saved = 0.0
_saved_step = None
_SAVED = "gpuhub-saved.json"  # saved()'s record in the checkpoint dir
_lock = threading.Lock()


def _write_progress(record):
    global _progress_file
    if _rank() != 0:
        return
    try:
        if _progress_file is None:
            os.makedirs(checkpoint_dir(), exist_ok=True)
            _progress_file = open(os.path.join(checkpoint_dir(), "progress.jsonl"), "a", encoding="utf-8")
        _progress_file.write(json.dumps(record, allow_nan=False) + "\n")
        _progress_file.flush()
    except (OSError, ValueError):  # progress is best effort
        pass


def _number(x):
    if x is None:
        return None
    try:
        v = float(x.item() if hasattr(x, "item") else x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def progress(step, loss=None, **metrics):
    """Report training progress (rate-limited) to $GPUHUB_CHECKPOINT_DIR/progress.jsonl.

    The platform uses it to check that a restarted job continues from its last save: the first
    step a restarted run reports must be >= the step saved before the interruption. Call it once
    at startup with the step the run resumes at (state.step after resume(), the number of
    finished outputs; 0 only on a fresh start), before writing anything else into the checkpoint
    dir, so the platform judges the drill on saved steps only. Never report a step below the
    restored one. Extra keyword metrics (numbers) are recorded too.
    """
    global _last_progress
    now = time.time()
    with _lock:
        if _last_progress and now - _last_progress < PROGRESS_EVERY_S:
            return
        _last_progress = now
        record = {"time": round(now, 3), "step": int(step), "loss": _number(loss), "saved_step": _saved_step}
        for k, v in metrics.items():
            record[k] = _number(v)
        _write_progress(record)


def saved(step):
    """Record that the work up to `step` is saved, for jobs that write results incrementally
    instead of checkpoints (each image or shard written = one step).

    It does what a checkpoint save does for the platform: progress.jsonl gets a line with
    saved_step, which the restart check compares against (a restarted job must report a step
    >= it) and which the drill waits for (a job that reports progress is judged only on new
    saved steps, not on other files in $GPUHUB_CHECKPOINT_DIR), and gpuhub-saved.json there is
    replaced. Rate-limited like progress(); the first call always writes. Call it only after the
    files of `step` are complete.
    """
    global _saved_step, _last_saved
    step = int(step)
    now = time.time()
    with _lock:
        _saved_step = step  # later progress() lines carry it too
        if _last_saved and now - _last_saved < PROGRESS_EVERY_S:
            return
        _last_saved = now
    if _rank() != 0:
        return
    record = json.dumps({"step": step, "time": round(now, 3)}).encode()
    try:
        os.makedirs(checkpoint_dir(), exist_ok=True)
        _replace_atomic(checkpoint_dir(), _SAVED, lambda f: f.write(record))
    except OSError:  # best effort, like progress
        pass
    _write_progress({"time": round(now, 3), "step": step, "loss": None, "saved_step": step})


class State:
    """What resume() restored: .step (completed steps), .extra (dict), .steps(total)."""

    def __init__(self, objects, extra, every_min, keep, term_timeout, rank_wait):
        self.objects = objects
        self.extra = extra
        self.step = 0
        self.resumed = False
        self.every_s = float(every_min) * 60.0
        self.keep = keep  # unused since 1.1: always two slots
        self.term_timeout = float(term_timeout)
        self.rank_wait = float(rank_wait)
        self.directory = checkpoint_dir()
        self._last_save = time.time()
        self._term = threading.Event()
        self._saving = threading.Lock()
        self._timer = None

    # ------------------------------------------------------------------ saving

    def save(self):
        """Save now (rank 0 only); also called periodically, on SIGTERM and at the end."""
        global _saved_step
        if _rank() != 0:
            return
        with self._saving:
            payload = {
                "gpuhub": __version__,
                "step": self.step,
                "extra": self.extra,
                "states": {name: obj.state_dict() for name, obj in self.objects.items()},
                "rng": _rng_state(),
            }
            os.makedirs(self.directory, exist_ok=True)
            p = _read_pointer(self.directory)
            slot = _SLOTS[1] if p is not None and p["file"].startswith(_SLOTS[0]) else _SLOTS[0]
            name = slot + _ext()
            _replace_atomic(self.directory, name, lambda f: _dump(payload, f))
            pointer = json.dumps({"file": name, "step": self.step, "time": round(time.time(), 3)}).encode()
            _replace_atomic(self.directory, _POINTER, lambda f: f.write(pointer))
            for old in _checkpoints(self.directory):  # pre-1.1 files: superseded now
                try:
                    os.remove(old)
                except OSError:
                    pass
            self._last_save = time.time()
            _saved_step = self.step
            _write_progress({"time": round(time.time(), 3), "step": self.step, "loss": None, "saved_step": self.step})

    def _load(self):
        global _saved_step
        for path in _candidates(self.directory):
            try:
                payload = _load(path)
            except Exception as e:  # unreadable: try the next one
                _say("skipping unreadable checkpoint %s: %s" % (path, e))
                continue
            for name, obj in self.objects.items():
                if name in payload.get("states", {}):
                    obj.load_state_dict(payload["states"][name])
            saved_extra = payload.get("extra")
            if isinstance(self.extra, dict) and isinstance(saved_extra, dict):
                self.extra.clear()
                self.extra.update(saved_extra)
            elif saved_extra is not None:
                self.extra = saved_extra
            _set_rng_state(payload.get("rng", {}))
            self.step = int(payload.get("step", 0))
            self.resumed = True
            _saved_step = self.step
            _say("resumed from %s (step %d)" % (path, self.step))
            break
        if _rank() == 0:
            for leftover in glob.glob(os.path.join(self.directory, ".*.tmp")) + glob.glob(
                    os.path.join(self.directory, ".tmp-*")):
                try:  # a save that was killed half-way
                    os.remove(leftover)
                except OSError:
                    pass

    # ------------------------------------------------------------------ SIGTERM

    def _on_sigterm(self, signum, frame):
        # Only set a flag and arm a timer: printing here could raise (closed stdout) or
        # deadlock (the interrupted code may hold the stream's lock).
        if self._term.is_set():
            return
        self._term.set()
        self._timer = threading.Timer(self.term_timeout, self._late_save)
        self._timer.daemon = True
        self._timer.start()

    def _late_save(self):
        # The step did not end in time: save what there is (the step in progress may be
        # partly applied) rather than lose everything since the last save.
        try:
            _say("step still running %.0f s after SIGTERM; saving now" % self.term_timeout)
            self.save()
            self._wait_for_rank0()
        finally:
            try:
                sys.stderr.flush()
            except (OSError, ValueError):
                pass
            os._exit(143)

    def _wait_for_rank0(self):
        """Ranks > 0: wait until rank 0's save of this step is in the pointer file."""
        if _rank() == 0:
            return
        deadline = time.time() + self.rank_wait
        while time.time() < deadline:
            p = _read_pointer(self.directory)
            if p is not None and int(p.get("step", -1)) >= self.step:
                return
            time.sleep(0.2)
        _say("rank %d: no save from rank 0 within %.0f s; exiting anyway" % (_rank(), self.rank_wait))

    def _stop(self, hard=False):
        """SIGTERM was received and the step boundary reached: save and exit 143."""
        if self._timer is not None:
            self._timer.cancel()
        _say("SIGTERM: saving at step %d and exiting" % self.step)
        self.save()
        self._wait_for_rank0()
        if hard:  # inside a generator finalizer a SystemExit would be ignored
            try:
                sys.stderr.flush()
            except (OSError, ValueError):
                pass
            os._exit(143)
        _exit_143()

    # ------------------------------------------------------------------ the loop

    def boundary(self):
        """Call after each completed step if you don't iterate over steps()."""
        self.step += 1
        if self._term.is_set():
            self._stop()
        if time.time() - self._last_save >= self.every_s:
            self.save()

    def steps(self, total):
        """Yield step numbers from the restored step up to total-1; save as configured."""
        try:
            while self.step < total:
                yield self.step
                self.boundary()
        except GeneratorExit:
            # The loop body raised (e.g. a print into a dead tee after SIGTERM): the step in
            # progress did not finish, but everything before it did. Save that and exit 143.
            if self._term.is_set():
                self._stop(hard=True)
            raise
        self.save()


def _grace_term_timeout():
    """TERM_TIMEOUT_S, or half of $GPUHUB_GRACE_SECONDS (the time until SIGKILL) when shorter,
    so the save still has time to finish. A value that is not a positive number (0, negative,
    nan, garbage) is ignored: waiting 0 s would save mid-step for nothing."""
    try:
        grace = float(os.environ["GPUHUB_GRACE_SECONDS"])
    except (KeyError, ValueError):
        return TERM_TIMEOUT_S
    if not grace > 0:
        return TERM_TIMEOUT_S
    return min(TERM_TIMEOUT_S, grace / 2)


def resume(model=None, optimizer=None, scheduler=None, scaler=None, extra=None, every_min=10, keep=2,
           term_timeout=None, rank_wait=RANK_WAIT_S, **objects):
    """Register what to save, restore the newest checkpoint if any, install the SIGTERM handler."""
    if term_timeout is None:
        term_timeout = _grace_term_timeout()
    named = {"model": model, "optimizer": optimizer, "scheduler": scheduler, "scaler": scaler}
    named.update(objects)
    registered = {k: v for k, v in named.items() if v is not None}
    for k, v in registered.items():
        if not (hasattr(v, "state_dict") and hasattr(v, "load_state_dict")):
            raise TypeError("gpuhub.resume: %s has no state_dict()/load_state_dict()" % k)
    state = State(registered, extra if extra is not None else {}, every_min, keep, term_timeout, rank_wait)
    state._load()
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, state._on_sigterm)
    return state


try:  # only when transformers is installed
    from transformers import TrainerCallback  # type: ignore
except Exception:  # pragma: no cover - depends on the environment
    TrainerCallback = None

if TrainerCallback is not None:

    class HFProgressCallback(TrainerCallback):
        """Reports HF Trainer progress to the platform; keep Trainer's own checkpointing."""

        def on_save(self, args, state, control, **kwargs):
            global _saved_step
            _saved_step = int(state.global_step)
            _write_progress({"time": round(time.time(), 3), "step": _saved_step, "loss": None,
                             "saved_step": _saved_step})

        def on_log(self, args, state, control, logs=None, **kwargs):
            progress(state.global_step, loss=(logs or {}).get("loss"))

else:
    HFProgressCallback = None
