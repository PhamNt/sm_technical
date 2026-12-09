"""NEW_TASK commands use the Engine's release queue for both live and scheduled input."""
from datetime import timedelta
from typing import Literal
import uuid

from pydantic import AwareDatetime, Field

from backend.app.dashboard_models import ContractModel
from simulation.domain import Task, utc_time
from simulation.engine import SimulationEngine, SimulationExecutionError


class NewTaskCommand(ContractModel):
    type: Literal["NEW_TASK"] = "NEW_TASK"
    shop_id: str = Field(min_length=1, max_length=80)
    quantity: int = Field(strict=True, ge=1, le=10)
    ready_delay_seconds: int = Field(strict=True, ge=0, le=32400)
    deadline_offset_seconds: int = Field(strict=True, ge=1, le=32400)
    scheduled_at: AwareDatetime | None = None
    task_id: str | None = Field(default=None, min_length=1, max_length=80, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
    expected_revision: int = Field(strict=True, ge=0)
    request_id: str = Field(min_length=1, max_length=80)


class TaskEvent(ContractModel):
    event_id: str
    type: Literal["NEW_TASK"] = "NEW_TASK"
    source: Literal["scenario", "sandbox"]
    sequence: int
    task_id: str
    shop_id: str
    quantity: int
    accepted_at: AwareDatetime
    scheduled_at: AwareDatetime
    ready_time: AwareDatetime
    deadline: AwareDatetime
    status: Literal["scheduled", "applied"] = "scheduled"
    applied_at: AwareDatetime | None = None


def prepare_task(engine, command):
    """Pure semantic validation. No queue, log, clock, reservation or RNG changes."""
    if command.shop_id not in engine.shops:
        raise ValueError("Choose an existing shop; the depot cannot receive pickup tasks")
    if command.quantity > min(10, max(s.capacity for s in engine._shippers.values())):
        raise ValueError("Whole task quantity exceeds available shipper capacity")
    release = engine.now if command.scheduled_at is None else utc_time(command.scheduled_at)
    horizon = engine._scenario.horizon
    if not engine.now <= release < horizon:
        raise ValueError("Release must be at or after the current simulation clock and before horizon")
    ready = release + timedelta(seconds=command.ready_delay_seconds)
    deadline = release + timedelta(seconds=command.deadline_offset_seconds)
    if not release <= ready <= deadline <= horizon:
        raise ValueError("Require release <= ready_time <= deadline <= horizon")
    # Task validates the same lifecycle/time rules as the protected Engine.
    # An explicit placeholder lets all validation finish before allocating IDs.
    return Task(command.task_id or "new-task", command.shop_id, command.quantity, release, ready, deadline)


class TaskEventEngine(SimulationEngine):
    """Extension only: the protected event priorities and execution handlers stay intact."""
    def __init__(self, *args, **kwargs):
        self.task_events = {}
        self._dynamic_events = {}
        self._command_sequence = 0
        super().__init__(*args, **kwargs)

    def schedule_task(self, task, source):
        self._command_sequence += 1
        event = TaskEvent(event_id=str(uuid.uuid4()), source=source, sequence=self._command_sequence,
                          task_id=task.task_id, shop_id=task.shop_id, quantity=task.quantity, accepted_at=self.now,
                          scheduled_at=task.release_time, ready_time=task.ready_time, deadline=task.deadline)
        self.task_events[event.event_id] = event
        self._dynamic_events[task.task_id] = event.event_id
        self._tasks[task.task_id] = task  # UNRELEASED tasks are excluded by PlanningAPI.state().
        self._push((task.release_time-self._scenario.start_time).total_seconds(), "TASK_RELEASED", task.task_id)
        self._log("NEW_TASK_SCHEDULED", event_id=event.event_id, task_id=task.task_id,
                  scheduled_at=task.release_time.isoformat(), source=source, command_sequence=event.sequence)
        return event

    def _dispatch(self, kind, payload):
        event_id = self._dynamic_events.get(payload) if kind == "TASK_RELEASED" else None
        if event_id:
            event = self.task_events[event_id]
            if event.status != "scheduled" or self._tasks[payload].status != "UNRELEASED":
                raise SimulationExecutionError("A NEW_TASK release may only apply once")
            # NEW_TASK and original task releases have priority 0; the inherited
            # heap sequence breaks ties in accepted order, before travel/service.
            super()._dispatch(kind, payload)
            event.status, event.applied_at = "applied", self.now
            self._log("NEW_TASK_APPLIED", event_id=event_id, task_id=payload,
                      shop_id=event.shop_id, quantity=event.quantity, command_sequence=event.sequence)
        else:
            super()._dispatch(kind, payload)
