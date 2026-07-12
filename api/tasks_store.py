import threading
from typing import Dict, Any, Optional

class TasksStore:
    """Thread-safe in-memory key-value store for tracking background task status."""
    def __init__(self):
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        
    def create_task(self, task_id: str) -> None:
        """Initializes a new task entry in the store."""
        with self._lock:
            self._tasks[task_id] = {
                "task_id": task_id,
                "status": "pending",
                "result": None,
                "error": None
            }
            
    def update_task(
        self,
        task_id: str,
        status: str,
        result: Optional[Any] = None,
        error: Optional[str] = None
    ) -> None:
        """Updates the status, result, or error of an existing task."""
        with self._lock:
            if task_id in self._tasks:
                self._tasks[task_id]["status"] = status
                if result is not None:
                    self._tasks[task_id]["result"] = result
                if error is not None:
                    self._tasks[task_id]["error"] = error
                    
    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a task entry by ID."""
        with self._lock:
            # Return copy to prevent mutability issues outside lock
            task = self._tasks.get(task_id)
            return dict(task) if task is not None else None

# Singleton global instance
tasks_store = TasksStore()
