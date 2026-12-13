"""Celery application instance and queue configuration with graceful fallback."""
from multi_agent_rag.services.agent_01_document_ingestion.app.config import settings
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger

try:
    from celery import Celery

    celery_app = Celery(
        "document_ingestion_worker",
        broker=settings.CELERY_BROKER_URL,
        backend=settings.CELERY_RESULT_BACKEND,
    )

    celery_app.conf.update(
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        timezone="UTC",
        enable_utc=True,
        task_default_queue=settings.CELERY_TASK_DEFAULT_QUEUE,
        task_track_started=True,
        worker_prefetch_multiplier=1,
        worker_max_tasks_per_child=100,
        task_routes={
            "multi_agent_rag.services.agent_01_document_ingestion.app.tasks.ocr_tasks.*": {"queue": "ocr_heavy"},
            "multi_agent_rag.services.agent_01_document_ingestion.app.tasks.*": {"queue": "document_ingestion"},
        },
    )

    # Autodiscover tasks
    celery_app.autodiscover_tasks([
        "multi_agent_rag.services.agent_01_document_ingestion.app.tasks.upload_tasks",
        "multi_agent_rag.services.agent_01_document_ingestion.app.tasks.analysis_tasks",
        "multi_agent_rag.services.agent_01_document_ingestion.app.tasks.extraction_tasks",
        "multi_agent_rag.services.agent_01_document_ingestion.app.tasks.page_batch_tasks",
        "multi_agent_rag.services.agent_01_document_ingestion.app.tasks.ocr_tasks",
        "multi_agent_rag.services.agent_01_document_ingestion.app.tasks.table_tasks",
        "multi_agent_rag.services.agent_01_document_ingestion.app.tasks.image_tasks",
        "multi_agent_rag.services.agent_01_document_ingestion.app.tasks.finalization_tasks",
    ])

except ImportError:
    logger.warning("Celery is not installed in current Python environment. Using synchronous in-process task runner fallback.")

    class DummyTask:
        def __init__(self, fn, bind=False):
            self.fn = fn
            self.bind = bind

        def delay(self, *args, **kwargs):
            if self.bind:
                return self.fn(self, *args, **kwargs)
            return self.fn(*args, **kwargs)

        def apply_async(self, args=None, kwargs=None, **opts):
            args = args or ()
            kwargs = kwargs or {}
            if self.bind:
                return self.fn(self, *args, **kwargs)
            return self.fn(*args, **kwargs)

        def __call__(self, *args, **kwargs):
            if self.bind:
                return self.fn(self, *args, **kwargs)
            return self.fn(*args, **kwargs)

        def retry(self, exc=None):
            if exc:
                raise exc

    class DummyCeleryConf(dict):
        def update(self, *args, **kwargs):
            super().update(*args, **kwargs)

    class DummyCelery:
        def __init__(self, *args, **kwargs):
            self.conf = DummyCeleryConf()

        def task(self, *dargs, **dkwargs):
            bind = dkwargs.get("bind", False)
            def decorator(fn):
                task_obj = DummyTask(fn, bind=bind)
                return task_obj
            if len(dargs) == 1 and callable(dargs[0]):
                return DummyTask(dargs[0], bind=bind)
            return decorator

        def autodiscover_tasks(self, *args, **kwargs):
            pass

    celery_app = DummyCelery("document_ingestion_worker")
