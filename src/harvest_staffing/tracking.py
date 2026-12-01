"""W&B mirroring with authoritative local records and no credential logging."""

from pathlib import Path
import json


class Tracker:
    def __init__(self, config, directory, name, group, mode="offline", entity=None):
        self.run = None
        self.error = None
        self.directory = Path(directory)
        if mode == "disabled":
            return
        try:
            import wandb

            self.run = wandb.init(
                project="harvest-staffing-analysis",
                entity=entity,
                name=name,
                group=group,
                job_type=config.get("stage", "evaluation"),
                mode=mode,
                config=config,
                dir=str(self.directory),
                settings=wandb.Settings(quiet=True, init_timeout=60),
            )
        except Exception as exc:
            self.error = type(exc).__name__
            (self.directory / "tracking_status.json").write_text(
                json.dumps({"status": "init_failed", "exception_type": self.error})
            )

    def log(self, values):
        if self.run:
            try:
                self.run.log(values)
            except Exception as exc:
                self.error = type(exc).__name__

    def finish(self, summary, artifact_paths):
        status = {
            "mode": "local_only" if self.run is None else self.run.settings.mode,
            "run_id": None if self.run is None else self.run.id,
            "exception_type": self.error,
        }
        if self.run:
            try:
                import wandb

                for key, value in summary.items():
                    if isinstance(value, (float, int, str, bool)):
                        self.run.summary[key] = value
                artifact = wandb.Artifact(
                    self.run.id + "-results", type="evaluation-results"
                )
                for path in artifact_paths:
                    if Path(path).is_file():
                        artifact.add_file(str(path))
                self.run.log_artifact(artifact)
                self.run.finish()
            except Exception as exc:
                status["exception_type"] = type(exc).__name__
        (self.directory / "tracking_status.json").write_text(
            json.dumps(status, indent=2) + "\n"
        )
