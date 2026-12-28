"""Loopback service admission shared by both listeners of one worker."""
from core.scheduler import take_ready


def admit(controller, job, error, *, clock=None):
    """Caller holds the condition shared by both listeners."""
    if controller.draining or controller.status != "ready" or controller.stop.is_set():
        raise error(503, "not_ready")
    if job.id in controller.active:
        controller.stats["duplicate_active_id"] += 1
        raise error(409, "duplicate_active_id")
    if getattr(job, "response", None) is not None:
        raise RuntimeError("cannot reuse a completed job")
    if clock is not None and clock() >= job.deadline:
        controller.stats["expired_before_admission"] += 1
        raise error(504, "deadline_exceeded")
    if len(controller.queue) >= controller.cfg.queue_size:
        controller.stats["queue_full"] += 1
        raise error(429, "queue_full")
    controller.active[job.id] = job
    controller.queue.append(job)
    controller.stats["admitted"] += 1
    controller.gate.notify()


def take_batch(controller, clock):
    return take_ready(controller.queue, controller.gate, controller.stop,
                      controller.dequeue_limit776(), controller.cfg.wait_ms / 1000, clock,
                      lambda job: controller.finish(job, 504, error="deadline_exceeded"),
                      draining=lambda: controller.draining)
